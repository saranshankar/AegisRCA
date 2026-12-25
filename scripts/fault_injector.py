"""Safe OpenTelemetry Demo fault injector using flagd (`demo.flagd.json`).

Anti-cheating guarantee (PRD Section 10):
- Agents MUST NEVER see fault flags, injection logs, or labels.
- Injection logs and ground-truth labels are written ONLY to `--labels-dir`,
  completely separate from `--cases-dir`.
- Always restores the original `demo.flagd.json` inside a `finally` block.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from scripts.collect_otel import collect_otel_case


def _utc_iso(unix_ts: float) -> str:
    return datetime.fromtimestamp(unix_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def set_flag_variant(flagd_path: Path, flag_name: str, variant: str) -> None:
    """Update a single flag's defaultVariant in demo.flagd.json atomically."""
    with open(flagd_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    flags = data.get("flags", {})
    if flag_name not in flags:
        raise KeyError(f"Flag '{flag_name}' not found in {flagd_path}. Available: {sorted(flags.keys())}")

    available_variants = flags[flag_name].get("variants", {})
    if variant not in available_variants:
        raise ValueError(
            f"Variant '{variant}' invalid for flag '{flag_name}'. "
            f"Available: {sorted(available_variants.keys())}"
        )

    flags[flag_name]["defaultVariant"] = variant
    tmp_path = flagd_path.with_suffix(flagd_path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    tmp_path.replace(flagd_path)


def run_injection(
    incident_id: str,
    flagd_path: Path,
    cases_dir: Path,
    labels_dir: Path,
    duration_s: int = 120,
    flag_name: Optional[str] = None,
    variant: Optional[str] = None,
    root_cause_service: str = "healthy",
    fault_type: str = "healthy",
    alert_service: str = "frontend",
    alert_message: str = "Automated window check",
    logs_path: Optional[Path] = None,
    prometheus_url: Optional[str] = None,
    jaeger_url: Optional[str] = None,
    deployments_path: Optional[Path] = None,
    sleep_fn=time.sleep,
) -> Dict[str, Any]:
    """Run one fault (or healthy baseline) window, restore flagd, and save case + separate label."""
    if (flag_name is None) != (variant is None):
        raise ValueError("Provide both --flag and --variant for a fault run, or neither for a healthy run.")

    backup_path = flagd_path.with_suffix(flagd_path.suffix + ".bak")
    shutil.copy2(flagd_path, backup_path)

    start_ts = time.time()
    is_healthy = flag_name is None
    try:
        if not is_healthy:
            set_flag_variant(flagd_path, flag_name, variant)  # type: ignore[arg-type]
        if duration_s > 0:
            sleep_fn(duration_s)
        end_ts = time.time()
    finally:
        # Always restore original flags, even if interrupted
        shutil.copy2(backup_path, flagd_path)
        backup_path.unlink(missing_ok=True)

    case = collect_otel_case(
        incident_id=incident_id,
        alert_service=alert_service,
        alert_message=alert_message,
        start_ts=start_ts,
        end_ts=end_ts,
        logs_path=logs_path,
        prometheus_url=prometheus_url,
        jaeger_url=jaeger_url,
        deployments_path=deployments_path,
    )
    # Never place flag names or fault types inside the agent-visible case file
    case["provenance"]["run_kind"] = "otel_demo_collection"

    label = {
        "incident_id": incident_id,
        "ground_truth": {
            "is_healthy": is_healthy,
            "root_cause_service": "none" if is_healthy else root_cause_service,
            "fault_type": "healthy" if is_healthy else fault_type,
        },
        "injection_audit": {
            "flag_name": flag_name,
            "variant": variant,
            "window_start": _utc_iso(start_ts),
            "window_end": _utc_iso(end_ts),
            "flagd_restored": True,
        },
    }

    cases_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    case_path = cases_dir / f"{incident_id}.json"
    label_path = labels_dir / f"{incident_id}.label.json"

    with open(case_path, "w", encoding="utf-8") as f:
        json.dump(case, f, indent=2)
    with open(label_path, "w", encoding="utf-8") as f:
        json.dump(label, f, indent=2)

    return {"case_path": str(case_path), "label_path": str(label_path), "label": label}


def main() -> None:
    parser = argparse.ArgumentParser(description="Safely inject one fault into OpenTelemetry Demo flagd.")
    parser.add_argument("--incident-id", required=True)
    parser.add_argument("--flags", type=Path, required=True, help="Path to demo.flagd.json")
    parser.add_argument("--flag", default=None, help="Flag name to enable (omit for healthy run)")
    parser.add_argument("--variant", default=None, help="Variant name (e.g. 100%%, on)")
    parser.add_argument("--service", default="healthy", help="True root-cause service (stored in label only)")
    parser.add_argument("--fault-type", default="healthy", help="Fault type name (stored in label only)")
    parser.add_argument("--duration", type=int, default=120, help="Seconds to run the fault window")
    parser.add_argument("--logs", type=Path, default=None)
    parser.add_argument("--prometheus-url", default=None)
    parser.add_argument("--jaeger-url", default=None)
    parser.add_argument("--deployments", type=Path, default=None)
    parser.add_argument("--cases-dir", type=Path, default=Path("data/raw/otel_demo"))
    parser.add_argument("--labels-dir", type=Path, default=Path("data/raw/otel_demo_labels"))
    args = parser.parse_args()

    result = run_injection(
        incident_id=args.incident_id,
        flagd_path=args.flags,
        cases_dir=args.cases_dir,
        labels_dir=args.labels_dir,
        duration_s=args.duration,
        flag_name=args.flag,
        variant=args.variant,
        root_cause_service=args.service,
        fault_type=args.fault_type,
        logs_path=args.logs,
        prometheus_url=args.prometheus_url,
        jaeger_url=args.jaeger_url,
        deployments_path=args.deployments,
    )
    print(f"Case saved (label-free): {result['case_path']}")
    print(f"Label + injection log saved separately: {result['label_path']}")


if __name__ == "__main__":
    main()
