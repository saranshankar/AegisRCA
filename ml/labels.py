"""Lightweight, zero-ML-dependency label & prompt helpers shared by training, runtime, and tests."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

LABELS = ["supported", "not_supported", "not_enough_information"]
SYSTEM_PROMPT = (
    "You are an incident evidence verifier. Read the CLAIM and the TELEMETRY EVIDENCE. "
    "Answer with ONLY ONE label: supported, not_supported, or not_enough_information."
)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def format_prompt(tokenizer: Any, claim: str, evidence: str, label: Optional[str] = None) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"CLAIM:\n{claim}\n\nEVIDENCE:\n{evidence}\n\nLABEL:"},
    ]
    if label is not None:
        messages.append({"role": "assistant", "content": label})
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def parse_label(text: str) -> str:
    cleaned = re.sub(r"[^a-z_ ]+", " ", str(text).lower()).strip()
    if "not_enough_information" in cleaned or "not enough" in cleaned or "insufficient" in cleaned or "unsure" in cleaned:
        return "not_enough_information"
    if "not_supported" in cleaned or "not supported" in cleaned or "unsupported" in cleaned or "false" in cleaned:
        return "not_supported"
    if "supported" in cleaned or "true" in cleaned:
        return "supported"
    return "unknown"
