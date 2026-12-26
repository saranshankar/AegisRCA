"""Streamlit web UI for AegisRCA / IncidentGraph (FR-10, FR-11).

Cloud-ready design:
- Defaults to **Recorded Demo & Benchmarks** reading committed real RCAEval RE2-TT runs
  (`results/rcaeval_live_raw_runs/*.jsonl`) and LoRA verifier results so any visitor
  can explore real diagnoses on Streamlit Community Cloud with ZERO API cost.
- Also supports **Live API** mode when connected to a running local FastAPI backend.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd
import requests
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rag.evidence import collect_valid_evidence_map  # noqa: E402

RESULTS_DIR = ROOT_DIR / "results"
API_RUNS_DIR = RESULTS_DIR / "api_runs"
LIVE_RAW_DIR = RESULTS_DIR / "rcaeval_live_raw_runs"
LIVE_CSV = RESULTS_DIR / "rcaeval_live_comparison.csv"
FIGURES_DIR = RESULTS_DIR / "figures"
BENCH_CASES_PATH = ROOT_DIR / "data" / "processed" / "rcaeval_bench_cases.jsonl"
VERIFIER_JSON = ROOT_DIR / "ml" / "results" / "verifier_comparison_max1024.json"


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


def load_bench_evidence_maps() -> Dict[str, Dict[str, str]]:
    if not BENCH_CASES_PATH.exists():
        return {}
    ev_maps: Dict[str, Dict[str, str]] = {}
    for line in BENCH_CASES_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        case = json.loads(line)
        ev_maps[case["incident_id"]] = collect_valid_evidence_map(case)
    return ev_maps


def load_recorded_benchmark_runs() -> Dict[str, List[Dict[str, Any]]]:
    runs_by_system: Dict[str, List[Dict[str, Any]]] = {}
    if not LIVE_RAW_DIR.exists():
        return runs_by_system
    for path in sorted(LIVE_RAW_DIR.glob("*.jsonl")):
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        runs_by_system[path.stem] = rows
    return runs_by_system


def render_report(
    report: Dict[str, Any],
    evidence_map: Dict[str, str],
    approval: Dict[str, Any],
    steps_data: Optional[Dict[str, Any]] = None,
    api_url: Optional[str] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> None:
    st.subheader(f"Incident `{report['incident_id']}` — {format_status_badge(report['status'])}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Status", report["status"])
    c2.metric("Duration (s)", f"{report.get('duration_s', 0.0):.2f}")
    c3.metric("Cost (USD)", f"${report.get('cost_usd', 0.0):.4f}")
    c4.metric("Approval", approval.get("decision", "pending").upper())

    if extra_meta and extra_meta.get("scored"):
        sc = extra_meta["scored"]
        m1, m2, m3, m4 = st.columns(4)
        pred_svc = str(sc.get("pred_service", "unknown"))
        true_svc = str(sc.get("true_service", "unknown"))
        m1.metric("Predicted Service", pred_svc)
        m2.metric("Ground Truth", true_svc)
        m3.metric("Top-1 / Top-3", f"{sc.get('top1_hit', 0)} / {sc.get('top3_hit', 0)}")
        m4.metric("Evidence Faithfulness", f"{sc.get('faithfulness', 0.0) * 100:.0f}%")

    if extra_meta and extra_meta.get("verification_feedback"):
        st.caption(
            f"**Verifier:** {extra_meta['verification_feedback']} "
            f"(retries used: `{extra_meta.get('retries_used', 0)}`)"
        )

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

    if steps_data and steps_data.get("steps"):
        st.markdown("### Agent Execution Path (FR-08 Replay)")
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


def render_benchmarks_tab() -> None:
    st.markdown("### 1. Live 4-System Root-Cause Benchmark (RCAEval RE2-TT — Unseen System)")
    st.caption(
        "`qwen2.5:3b-instruct` + `nomic-embed-text` on 14 diverse unseen *Train Ticket* cases "
        "(12 faults across 6 types & 4 services + 2 pre-fault healthy baselines)."
    )
    if LIVE_CSV.exists():
        df = pd.read_csv(LIVE_CSV)
        st.dataframe(df, use_container_width=True)
        c1, c2 = st.columns(2)
        acc_img = FIGURES_DIR / "accuracy_comparison.png"
        lat_img = FIGURES_DIR / "latency_comparison.png"
        if acc_img.exists():
            c1.image(str(acc_img), caption="Accuracy & Groundedness Comparison", use_container_width=True)
        if lat_img.exists():
            c2.image(str(lat_img), caption="Latency Comparison", use_container_width=True)
    else:
        st.info("No benchmark CSV found at `results/rcaeval_live_comparison.csv`.")

    st.markdown("### 2. Fine-Tuned Qwen2.5-0.5B-Instruct LoRA Evidence Verifier")
    if VERIFIER_JSON.exists():
        vdata = json.loads(VERIFIER_JSON.read_text(encoding="utf-8"))
        base = vdata["base"]
        ft = vdata["finetuned"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Base Accuracy", f"{base['accuracy_pct']:.2f}%")
        m2.metric("Fine-Tuned Accuracy", f"{ft['accuracy_pct']:.2f}%", f"+{vdata['accuracy_delta_pct']:.2f} pts")
        m3.metric("Fine-Tuned Macro-F1", f"{ft['macro_f1_pct']:.2f}%")
        m4.metric("False-Pass Rate", f"{ft['false_pass_rate_pct']:.2f}%", f"{vdata['false_pass_delta_pct']:.2f} pts", delta_color="inverse")

        st.markdown("**Per-Class Metrics on 426 Unseen *Train Ticket* Pairs (zero truncation, `max_len=1024`)**")
        pc_rows = [{"Class": k, **v} for k, v in ft["per_class"].items()]
        st.dataframe(pc_rows, use_container_width=True)
        st.caption(
            "Honest caveat: pairs are template-constructed from real RCAEval RE2 telemetry (CC BY 4.0) "
            "— not free-form human-written production postmortems."
        )
    else:
        st.info("Verifier comparison JSON not found.")


def main() -> None:
    st.set_page_config(page_title="AegisRCA — Multi-Agent GraphRAG RCA", layout="wide")
    st.title("AegisRCA — Multi-Agent GraphRAG Root-Cause Analysis")
    st.caption(
        "Evidence-grounded root-cause analysis with temporal knowledge graph, hybrid BM25+vector RAG, "
        "LoRA-tuned Qwen evidence verifier, and human-only approval. "
        "[GitHub Repo](https://github.com/saranshankar/AegisRCA)"
    )

    tab_replay, tab_bench, tab_live = st.tabs(
        ["Recorded Replay (No API Cost)", "Benchmarks & LoRA Verifier", "Live API Mode"]
    )

    with tab_replay:
        recorded = load_recorded_benchmark_runs()
        ev_maps = load_bench_evidence_maps()
        if recorded:
            sys_names = sorted(recorded.keys())
            default_idx = sys_names.index("multi_agent") if "multi_agent" in sys_names else 0
            c_sys, c_case = st.columns(2)
            chosen_sys = c_sys.selectbox("System", sys_names, index=default_idx)
            records = recorded[chosen_sys]
            case_ids = [r["scored"]["incident_id"] for r in records]
            chosen_id = c_case.selectbox("Recorded Unseen Train Ticket Case", case_ids)
            rec = next(r for r in records if r["scored"]["incident_id"] == chosen_id)

            report = rec.get("prd_report") or {
                "incident_id": chosen_id,
                "status": rec.get("status", "diagnosed"),
                "causes": rec.get("causes")
                or (
                    [
                        {
                            "rank": 1,
                            "service": rec.get("root_cause_service", "unknown"),
                            "fault_type": rec.get("fault_type", "unknown"),
                            "confidence": rec.get("confidence", 0.5),
                            "claims": rec.get("claims", []),
                        }
                    ]
                    if rec.get("root_cause_service") not in (None, "unknown")
                    else []
                ),
                "suggested_action": rec.get("suggested_action", "Manual investigation required."),
                "cost_usd": float(rec.get("cost_usd", 0.0)),
                "duration_s": float(rec.get("latency_sec", 0.0)),
            }
            approval = {
                "decision": "blocked" if "BLOCKED" in str(rec.get("execution_status", "")) else "pending"
            }
            render_report(
                report=report,
                evidence_map=ev_maps.get(chosen_id, {}),
                approval=approval,
                steps_data=None,
                api_url=None,
                extra_meta=rec,
            )
        else:
            saved_runs = load_local_saved_runs()
            if not saved_runs:
                st.info("No recorded runs found.")
            else:
                ids = [r["incident_id"] for r in saved_runs]
                choice = st.selectbox("Saved Run", ids)
                record = next(r for r in saved_runs if r["incident_id"] == choice)
                render_report(
                    report=record["report"],
                    evidence_map=record.get("evidence_map", {}),
                    approval=record.get("approval", {}),
                    steps_data=None,
                    api_url=None,
                )

    with tab_bench:
        render_benchmarks_tab()

    with tab_live:
        st.caption("Connect to a local FastAPI + Ollama server (`uvicorn api.main:app --reload --port 8000`).")
        api_url = st.text_input("FastAPI URL", value="http://localhost:8000")
        try:
            cases_resp = requests.get(f"{api_url.rstrip('/')}/cases", timeout=3)
            cases_resp.raise_for_status()
            cases = cases_resp.json().get("cases", [])
        except Exception:
            st.info(
                "**Live API Mode is for local runs only.** This hosted cloud demo runs in read-only "
                "**Recorded Replay** mode so visitors never trigger compute or API charges.\n\n"
                "To investigate incidents live on your own machine, start Ollama and the FastAPI backend:"
            )
            st.code("ollama pull qwen2.5:3b-instruct\nollama pull nomic-embed-text\nuvicorn api.main:app --reload --port 8000", language="bash")
            return

        if not cases:
            st.warning("No cases found.")
            return
        selected_id = st.selectbox("Select Incident Case", [c["incident_id"] for c in cases])
        if st.button("Investigate", type="primary"):
            with st.spinner(f"Investigating {selected_id}..."):
                post_resp = requests.post(
                    f"{api_url.rstrip('/')}/incidents",
                    json={"incident_id": selected_id},
                    timeout=500,
                )
                post_resp.raise_for_status()
                st.session_state["last_incident_id"] = selected_id
        active_id = st.session_state.get("last_incident_id", selected_id)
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


if __name__ == "__main__":
    main()
