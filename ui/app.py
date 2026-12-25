"""Streamlit web UI for IncidentGraph (FR-10, FR-11).

Supports two modes:
1. Live API mode — calls the FastAPI server (`POST /incidents`, `GET /incidents/{id}`, etc.)
2. Local Replay mode — reads previously saved reports/traces without calling any LLM.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import requests
import streamlit as st

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
API_RUNS_DIR = RESULTS_DIR / "api_runs"


def format_status_badge(status: str) -> str:
    mapping = {
        "diagnosed": "DIAGNOSED",
        "insufficient_evidence": "INSUFFICIENT EVIDENCE",
        "healthy": "HEALTHY",
    }
    return mapping.get(status, status.upper())


def load_local_saved_runs(runs_dir: Path = API_RUNS_DIR) -> List[Dict[str, Any]]:
    if not runs_dir.exists():
        return []
    runs: List[Dict[str, Any]] = []
    for path in sorted(runs_dir.glob("*.json")):
        try:
            runs.append(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            continue
    return runs


def render_report(
    report: Dict[str, Any],
    evidence_map: Dict[str, str],
    approval: Dict[str, Any],
    steps_data: Optional[Dict[str, Any]] = None,
    api_url: Optional[str] = None,
) -> None:
    st.subheader(f"Incident `{report['incident_id']}` — {format_status_badge(report['status'])}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Status", report["status"])
    c2.metric("Duration (s)", f"{report.get('duration_s', 0.0):.2f}")
    c3.metric("Cost (USD)", f"${report.get('cost_usd', 0.0):.4f}")
    c4.metric("Approval", approval.get("decision", "pending").upper())

    st.markdown("### Ranked Root Causes & Cited Evidence")
    causes = report.get("causes", [])
    if not causes:
        if report["status"] == "healthy":
            st.success("System appears healthy based on collected telemetry.")
        else:
            st.warning("Insufficient verified evidence to diagnose a root cause.")
    else:
        for cause in causes:
            with st.expander(
                f"#{cause['rank']} — `{cause['service']}` "
                f"(fault: `{cause.get('fault_type', 'unknown')}`, "
                f"confidence: {cause.get('confidence', 0.0):.2f})",
                expanded=(cause["rank"] == 1),
            ):
                claims = cause.get("claims", [])
                if not claims:
                    st.info("No claims attached.")
                for idx, claim in enumerate(claims, start=1):
                    ids = claim.get("evidence_ids", [])
                    st.markdown(f"**Claim {idx}:** {claim.get('text', '')}")
                    st.caption(f"Evidence IDs: {', '.join(f'`{eid}`' for eid in ids)}")
                    for eid in ids:
                        raw = evidence_map.get(eid)
                        if raw:
                            st.code(raw, language="text")
                        else:
                            st.error(f"Evidence ID `{eid}` not found in raw evidence pool!")

    st.markdown("### Suggested Action & Human Approval (FR-11)")
    st.info(f"**Suggested Action:** {report.get('suggested_action', 'Manual investigation required.')}")
    st.caption("Safety rule: Approving only records your decision. **Nothing runs automatically.**")

    if api_url:
        with st.form(key=f"approval_{report['incident_id']}"):
            reviewer = st.text_input("Reviewer", value="on-call-engineer")
            note = st.text_input("Note (optional)", value="")
            col_a, col_r = st.columns(2)
            approve_clicked = col_a.form_submit_button("Approve Action")
            reject_clicked = col_r.form_submit_button("Reject Action")

            if approve_clicked or reject_clicked:
                decision = "approved" if approve_clicked else "rejected"
                try:
                    resp = requests.post(
                        f"{api_url.rstrip('/')}/incidents/{report['incident_id']}/approval",
                        json={"decision": decision, "reviewer": reviewer, "note": note},
                        timeout=10,
                    )
                    resp.raise_for_status()
                    res = resp.json()
                    st.success(res.get("execution_status", f"Marked {decision}."))
                except Exception as exc:
                    st.error(f"Failed to submit approval: {exc}")
    else:
        st.write(f"Current approval status: `{approval.get('decision', 'pending')}` (read-only replay mode)")

    st.markdown("### Agent Execution Path (FR-08 Replay)")
    if steps_data and steps_data.get("steps"):
        rows = [
            {
                "Step": s.get("step_index"),
                "Agent": s.get("step_name"),
                "Status": s.get("status"),
                "Duration (s)": s.get("duration_s"),
                "Tokens": s.get("tokens"),
                "Cost (USD)": s.get("cost_usd"),
            }
            for s in steps_data["steps"]
        ]
        st.dataframe(rows, use_container_width=True)
        for s in steps_data["steps"]:
            with st.expander(f"Step {s.get('step_index')}: {s.get('step_name')} ({s.get('duration_s')}s)"):
                st.json({"input": s.get("input"), "output": s.get("output"), "error": s.get("error")})
    else:
        st.info("No step trace recorded for this run.")


def main() -> None:
    st.set_page_config(page_title="IncidentGraph RCA", layout="wide")
    st.title("IncidentGraph — Multi-Agent GraphRAG RCA")
    st.caption("Evidence-backed root-cause analysis. Human approval required; nothing runs automatically.")

    mode = st.sidebar.radio("Mode", ["Live API", "Local Replay (no API credits)"])

    if mode == "Live API":
        api_url = st.sidebar.text_input("FastAPI URL", value="http://localhost:8000")
        try:
            cases_resp = requests.get(f"{api_url.rstrip('/')}/cases", timeout=5)
            cases_resp.raise_for_status()
            cases = cases_resp.json().get("cases", [])
        except Exception as exc:
            st.error(f"Cannot reach FastAPI backend at `{api_url}`: {exc}")
            st.code("uvicorn api.main:app --reload --port 8000", language="bash")
            return

        if not cases:
            st.warning("No cases found in `data/processed/`.")
            return

        case_ids = [c["incident_id"] for c in cases]
        selected_id = st.sidebar.selectbox("Select Incident Case", case_ids)

        if st.sidebar.button("Investigate", type="primary"):
            with st.spinner(f"Investigating {selected_id}..."):
                try:
                    post_resp = requests.post(
                        f"{api_url.rstrip('/')}/incidents",
                        json={"incident_id": selected_id},
                        timeout=500,
                    )
                    post_resp.raise_for_status()
                    st.session_state["last_incident_id"] = selected_id
                    st.success(f"Completed investigation for {selected_id}.")
                except Exception as exc:
                    st.error(f"Investigation failed: {exc}")
                    return

        active_id = st.session_state.get("last_incident_id", selected_id)
        try:
            inc_resp = requests.get(f"{api_url.rstrip('/')}/incidents/{active_id}", timeout=5)
            if inc_resp.status_code == 200:
                data = inc_resp.json()
                steps_resp = requests.get(f"{api_url.rstrip('/')}/incidents/{active_id}/steps", timeout=5)
                steps_data = steps_resp.json() if steps_resp.status_code == 200 else None
                render_report(
                    report=data["report"],
                    evidence_map=data.get("evidence_map", {}),
                    approval=data.get("approval", {}),
                    steps_data=steps_data,
                    api_url=api_url,
                )
            else:
                st.info(f"Select `{selected_id}` and click **Investigate** to start.")
        except Exception as exc:
            st.error(f"Error loading report: {exc}")
    else:
        saved_runs = load_local_saved_runs()
        if not saved_runs:
            st.info("No saved runs found in `results/api_runs/` yet. Run one investigation in Live API mode first.")
            return
        ids = [r["incident_id"] for r in saved_runs]
        choice = st.sidebar.selectbox("Saved Run", ids)
        record = next(r for r in saved_runs if r["incident_id"] == choice)
        steps_data = None
        tp = record.get("trace_path")
        if tp and Path(tp).exists():
            lines = [json.loads(l) for l in Path(tp).read_text(encoding="utf-8").splitlines() if l.strip()]
            steps_data = {"steps": [x for x in lines if x.get("type") == "step"]}
        render_report(
            report=record["report"],
            evidence_map=record.get("evidence_map", {}),
            approval=record.get("approval", {}),
            steps_data=steps_data,
            api_url=None,
        )


if __name__ == "__main__":
    main()
