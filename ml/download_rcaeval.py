"""Download compact multi-source RCAEval RE2 + RE3 cases (metrics + logs + inject_time).

Downloads only `metrics.parquet`, `logs.parquet`, and `inject_time.txt` (skipping large
`traces.parquet` files to stay fast and disk-friendly). Records exact missing data types
honestly during conversion (`traces.available = False`, `deployments.available = False`).

License: RCAEval dataset is released under CC BY 4.0 by phamquiluan/RCAEval.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List
from huggingface_hub import snapshot_download

REPO_ID = "phamquiluan/RCAEval"


def download_rcaeval_subset(out_dir: Path, max_per_suite_system: int = 0) -> Path:
    """Download RE2 + RE3 metadata, metrics, and logs parquet files from Hugging Face."""
    out_dir.mkdir(parents=True, exist_ok=True)
    allow_patterns: List[str] = [
        "cases.parquet",
        "re2*/inject_time.txt",
        "re2*/metrics.parquet",
        "re2*/logs.parquet",
        "re3*/inject_time.txt",
        "re3*/metrics.parquet",
        "re3*/logs.parquet",
    ]
    local_path = snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=str(out_dir),
        allow_patterns=allow_patterns,
    )
    return Path(local_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download RCAEval RE2+RE3 metrics & logs.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw/rcaeval"))
    args = parser.parse_args()

    path = download_rcaeval_subset(args.out_dir)
    case_files = list(path.rglob("inject_time.txt"))
    print(f"Downloaded {len(case_files)} RCAEval case folders to {path}")


if __name__ == "__main__":
    main()
