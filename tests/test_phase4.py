import hashlib
import json
import py_compile
from pathlib import Path
from types import SimpleNamespace
from typing import List
from fastapi.testclient import TestClient

from agents.workflow import run_multi_agent
from api.main import create_app
from api.store import IncidentStore
from core.schemas import IncidentReport
from rag.vector_store import VectorStore
from ui.app import format_status_badge


class OfflineEmbedder:
    def __call__(self, input: List[str]) -> List[List[float]]:
        return [[b / 255.0 for b in hashlib.sha256(t.encode("utf-8")).digest()[:16]] for t in input]

    def embed_query(self, input: List[str]) -> List[List[float]]:
        return self.__call__(input)

    @staticmethod
    def name() -> str:
        return "phase4_offline_embedder"


class FakeLLM:
    def invoke(self, prompt: str):
        return SimpleNamespace(
            content=json.dumps(
                {
                    "status": "diagnosed",
                    "root_cause_service": "paymentservice",
                    "fault_type": "bad_config_deploy",
                    "confidence": 0.85,
                    "top_3_services": ["paymentservice", "checkoutservice", "frontend"],
                    "causes": [
                        {
                            "rank": 1,
                            "service": "paymentservice",
                            "fault_type": "bad_config_deploy",
                            "confidence": 0.85,
                            "claims": [
                                {"text": "Timeout lowered to 50ms", "evidence_ids": ["dep-101", "log-2"]}
                            ],
                        }
                    ],
                    "explanation": "dep-101 caused gateway timeouts.",
                    "claims": [{"text": "Timeout lowered to 50ms", "evidence_ids": ["dep-101", "log-2"]}],
                    "suggested_action": "Rollback paymentservice timeout to 2000ms.",
                }
            )
        )


def _make_client(tmp_path: Path) -> TestClient:
    vs = VectorStore(
        persist_dir=str(tmp_path / "chroma"),
        reset=False,
        embedding_function=OfflineEmbedder(),
    )
    store = IncidentStore(store_dir=tmp_path / "api_runs")
    traces_dir = tmp_path / "traces"
    app = create_app(
        store=store,
        runner=lambda inc: run_multi_agent(
            inc,
            human_approved=None,
            llm=FakeLLM(),
            vector_store=vs,
            traces_dir=traces_dir,
        ),
        traces_dir=traces_dir,
    )
    return TestClient(app)


def test_api_health_and_cases_hide_ground_truth(tmp_path: Path):
    client = _make_client(tmp_path)
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    c = client.get("/cases")
    assert c.status_code == 200
    body = c.json()
    assert body["count"] >= 2
    assert "ground_truth" not in json.dumps(body)


def test_api_full_lifecycle_report_steps_and_human_approval(tmp_path: Path):
    client = _make_client(tmp_path)

    # 1. Submit an alert / known case (FR-05)
    post_resp = client.post("/incidents", json={"incident_id": "INC-001"})
    assert post_resp.status_code == 200
    report_json = post_resp.json()
    validated = IncidentReport.model_validate(report_json)
    assert validated.incident_id == "INC-001"
    assert validated.status == "diagnosed"
    assert validated.causes[0].service == "paymentservice"
    assert validated.causes[0].claims[0].evidence_ids == ["dep-101", "log-2"]

    # 2. Fetch status, report, and evidence map
    get_resp = client.get("/incidents/INC-001")
    assert get_resp.status_code == 200
    detail = get_resp.json()
    assert "dep-101" in detail["evidence_map"]
    assert "log-2" in detail["evidence_map"]
    assert detail["approval"]["decision"] == "pending"
    assert detail["approval"]["auto_executed"] is False

    # 3. Fetch full step-by-step agent history (FR-08)
    steps_resp = client.get("/incidents/INC-001/steps")
    assert steps_resp.status_code == 200
    steps_body = steps_resp.json()
    assert steps_body["metadata"]["type"] == "run_metadata"
    step_names = [s["step_name"] for s in steps_body["steps"]]
    assert "triage" in step_names and "verifier" in step_names and "hypothesis" in step_names
    assert steps_body["summary"]["type"] == "run_summary"

    # 4. Human approval — approve and reject, NEVER auto-execute (FR-11)
    approve_resp = client.post(
        "/incidents/INC-001/approval",
        json={"decision": "approved", "reviewer": "alice", "note": "Looks grounded"},
    )
    assert approve_resp.status_code == 200
    assert approve_resp.json()["decision"] == "approved"
    assert approve_resp.json()["auto_executed"] is False

    reject_resp = client.post(
        "/incidents/INC-001/approval",
        json={"decision": "rejected", "reviewer": "bob", "note": "Check canary first"},
    )
    assert reject_resp.status_code == 200
    assert reject_resp.json()["decision"] == "rejected"
    assert reject_resp.json()["auto_executed"] is False

    # Persisted state matches latest decision
    after = client.get("/incidents/INC-001").json()
    assert after["approval"]["decision"] == "rejected"
    assert after["approval"]["reviewer"] == "bob"

    # Invalid decision & unknown ID handled cleanly
    assert client.post("/incidents/INC-001/approval", json={"decision": "auto_run"}).status_code == 422
    assert client.get("/incidents/DOES-NOT-EXIST").status_code == 404
    assert client.get("/incidents/DOES-NOT-EXIST/steps").status_code == 404


def test_streamlit_ui_compiles_and_formats_badges():
    ui_path = Path(__file__).resolve().parent.parent / "ui" / "app.py"
    py_compile.compile(str(ui_path), doraise=True)
    assert format_status_badge("diagnosed") == "DIAGNOSED"
    assert format_status_badge("insufficient_evidence") == "INSUFFICIENT EVIDENCE"
    assert format_status_badge("healthy") == "HEALTHY"
