import hashlib
import json
from pathlib import Path
from typing import List
import pandas as pd
import pytest

from rag.vector_store import VectorStore
from scripts.build_dataset import load_case_and_label_pairs, stratified_split, write_split_outputs
from scripts.collect_otel import collect_otel_case
from scripts.convert_rcaeval import convert_rcaeval_case, discover_rcaeval_cases
from scripts.fault_injector import run_injection, set_flag_variant
from scripts.index_runbooks import index_runbooks, load_runbooks


class TestEmbedder:
    def __call__(self, input: List[str]) -> List[List[float]]:
        return [[b / 255.0 for b in hashlib.sha256(t.encode("utf-8")).digest()[:16]] for t in input]

    def embed_query(self, input: List[str]) -> List[List[float]]:
        return self.__call__(input)

    @staticmethod
    def name() -> str:
        return "phase2_test_embedder"


def test_collect_otel_records_missing_sources_without_fabricating(tmp_path: Path):
    logs_file = tmp_path / "logs.jsonl"
    logs_file.write_text(
        json.dumps({"t": 1005, "service": "paymentservice", "level": "error", "msg": "timeout"}) + "\n"
        + json.dumps({"t": 2000, "service": "paymentservice", "level": "info", "msg": "outside window"}) + "\n",
        encoding="utf-8",
    )

    case = collect_otel_case(
        incident_id="OTEL-001",
        alert_service="frontend",
        alert_message="500 spike",
        start_ts=1000,
        end_ts=1100,
        logs_path=logs_file,
    )
    assert len(case["logs"]) == 1
    assert case["logs"][0]["id"] == "log-0"
    assert case["metrics"] == []
    assert case["traces"] == []
    assert case["deployments"] == []
    assert case["data_availability"]["logs"]["available"] is True
    assert case["data_availability"]["metrics"]["available"] is False
    assert case["data_availability"]["traces"]["available"] is False
    assert case["data_availability"]["deployments"]["available"] is False
    assert case["provenance"]["source"] == "opentelemetry_demo"


def test_fault_injector_restores_flagd_and_separates_labels(tmp_path: Path):
    flagd = tmp_path / "demo.flagd.json"
    original = {
        "flags": {
            "paymentFailure": {
                "variants": {"off": 0, "100%": 1},
                "defaultVariant": "off",
            }
        }
    }
    flagd.write_text(json.dumps(original, indent=2), encoding="utf-8")

    # Verify flag validation
    with pytest.raises(KeyError):
        set_flag_variant(flagd, "missingFlag", "on")
    with pytest.raises(ValueError):
        set_flag_variant(flagd, "paymentFailure", "invalidVariant")

    cases_dir = tmp_path / "cases"
    labels_dir = tmp_path / "labels"
    result = run_injection(
        incident_id="OTEL-002",
        flagd_path=flagd,
        cases_dir=cases_dir,
        labels_dir=labels_dir,
        duration_s=0,
        flag_name="paymentFailure",
        variant="100%",
        root_cause_service="paymentservice",
        fault_type="request_errors",
        sleep_fn=lambda _: None,
    )

    # Original flagd must be restored
    restored = json.loads(flagd.read_text(encoding="utf-8"))
    assert restored["flags"]["paymentFailure"]["defaultVariant"] == "off"

    # Case JSON must NOT leak flag name, fault type, or ground_truth
    case_text = Path(result["case_path"]).read_text(encoding="utf-8")
    assert "paymentFailure" not in case_text
    assert "request_errors" not in case_text
    assert "ground_truth" not in case_text

    # Label JSON stores ground truth + injection audit separately
    label = json.loads(Path(result["label_path"]).read_text(encoding="utf-8"))
    assert label["ground_truth"]["root_cause_service"] == "paymentservice"
    assert label["injection_audit"]["flagd_restored"] is True


def test_convert_rcaeval_case_honest_availability_and_no_leak(tmp_path: Path):
    case_dir = tmp_path / "RE2-OB" / "checkoutservice_cpu" / "1"
    case_dir.mkdir(parents=True)
    (case_dir / "inject_time.txt").write_text("1700000100", encoding="utf-8")

    pd.DataFrame(
        {
            "time": [1700000010, 1700000030, 1700000050, 1700000070, 1700000120, 1700000140],
            "checkoutservice_cpu": [10.0, 11.0, 10.5, 10.2, 95.0, 98.0],
            "frontend_cpu": [5.0, 5.1, 4.9, 5.0, 5.2, 5.1],
        }
    ).to_csv(case_dir / "metrics.csv", index=False)

    pd.DataFrame(
        {
            "timestamp": [1700000040, 1700000130],
            "container_name": ["checkoutservice", "checkoutservice"],
            "level": ["INFO", "ERROR"],
            "message": ["normal req", "CPU throttle spike"],
        }
    ).to_csv(case_dir / "logs.csv", index=False)

    assert discover_rcaeval_cases(tmp_path) == [case_dir]

    fault_case, fault_label = convert_rcaeval_case(case_dir, opaque_id="RCA-F-0001", healthy=False)
    assert "ground_truth" not in fault_case
    assert "checkoutservice_cpu" not in json.dumps(fault_case["provenance"])
    assert fault_case["data_availability"]["metrics"]["available"] is True
    assert fault_case["data_availability"]["logs"]["available"] is True
    assert fault_case["data_availability"]["traces"]["available"] is False
    assert fault_case["data_availability"]["deployments"]["available"] is False
    assert fault_case["deployments"] == []
    assert fault_label["ground_truth"]["root_cause_service"] == "checkoutservice"
    assert fault_label["ground_truth"]["fault_type"] == "cpu"

    healthy_case, healthy_label = convert_rcaeval_case(case_dir, opaque_id="RCA-H-0001", healthy=True)
    assert healthy_case["provenance"]["source_window"] == "pre_fault_baseline"
    assert healthy_label["ground_truth"]["is_healthy"] is True
    assert all("throttle" not in lg["message"].lower() for lg in healthy_case["logs"])


def test_build_dataset_stratified_23_dev_37_test(tmp_path: Path):
    cases_dir = tmp_path / "cases"
    labels_dir = tmp_path / "labels"
    cases_dir.mkdir()
    labels_dir.mkdir()

    # 10 fault types x 5 runs = 50 + 10 healthy = 60
    idx = 0
    for ft_idx in range(10):
        ft = f"fault_{ft_idx}"
        for run in range(5):
            idx += 1
            inc_id = f"C-{idx:03d}"
            (cases_dir / f"{inc_id}.json").write_text(
                json.dumps(
                    {
                        "incident_id": inc_id,
                        "provenance": {"source": "rcaeval"},
                        "data_availability": {"metrics": {"available": True}, "deployments": {"available": False}},
                    }
                ),
                encoding="utf-8",
            )
            (labels_dir / f"{inc_id}.label.json").write_text(
                json.dumps(
                    {
                        "incident_id": inc_id,
                        "ground_truth": {"is_healthy": False, "root_cause_service": "svc", "fault_type": ft},
                    }
                ),
                encoding="utf-8",
            )

    for h in range(10):
        idx += 1
        inc_id = f"H-{h:03d}"
        (cases_dir / f"{inc_id}.json").write_text(
            json.dumps(
                {
                    "incident_id": inc_id,
                    "provenance": {"source": "rcaeval"},
                    "data_availability": {"metrics": {"available": True}},
                }
            ),
            encoding="utf-8",
        )
        (labels_dir / f"{inc_id}.label.json").write_text(
            json.dumps(
                {
                    "incident_id": inc_id,
                    "ground_truth": {"is_healthy": True, "root_cause_service": "none", "fault_type": "healthy"},
                }
            ),
            encoding="utf-8",
        )

    pairs = load_case_and_label_pairs(cases_dir, labels_dir)
    dev, test, manifest = stratified_split(pairs, seed=42)
    assert len(dev) == 23
    assert len(test) == 37
    assert manifest["total_cases"] == 60
    assert ({c["incident_id"] for c, _ in dev} & {c["incident_id"] for c, _ in test}) == set()

    out_dir = tmp_path / "processed"
    write_split_outputs(dev, test, manifest, out_dir)
    assert (out_dir / "dev_cases.jsonl").exists()
    assert (out_dir / "test_cases.jsonl").exists()
    assert (out_dir / "dev_labels.jsonl").exists()
    assert (out_dir / "test_labels.jsonl").exists()
    assert (out_dir / "dataset_manifest.json").exists()

    for line in (out_dir / "test_cases.jsonl").read_text(encoding="utf-8").splitlines():
        assert "ground_truth" not in json.loads(line)


def test_runbooks_load_and_index_without_case_leakage(tmp_path: Path):
    runbooks = load_runbooks()
    assert len(runbooks) >= 8
    for rb in runbooks:
        assert "RCA-F-" not in rb["content"]
        assert "INC-001" not in rb["content"]
        assert "INC-002" not in rb["content"]

    vs = VectorStore(
        persist_dir=str(tmp_path / "chroma_rb"),
        reset=False,
        embedding_function=TestEmbedder(),
    )
    indexed = index_runbooks(vector_store=vs)
    assert indexed == len(runbooks)
    assert vs.count() == len(runbooks)
