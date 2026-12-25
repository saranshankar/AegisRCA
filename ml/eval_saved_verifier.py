"""Fair, zero-truncation (max_len=1024) evaluation of Base vs Fine-tuned LoRA Verifier."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from peft import PeftModel
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer

from ml.train_verifier_lora import LABELS, format_prompt, load_jsonl, parse_label


def evaluate_batched(
    model: Any,
    tokenizer: Any,
    rows: List[Dict[str, Any]],
    device: str,
    max_len: int = 1024,
    batch_size: int = 8,
    tag: str = "model",
) -> Dict[str, Any]:
    model.eval()
    tokenizer.padding_side = "left"
    y_true: List[str] = []
    y_pred: List[str] = []
    raw_outputs: List[str] = []
    errors_sample: List[Dict[str, Any]] = []
    unparseable = 0
    truncated = 0

    t_start = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            prompts = [format_prompt(tokenizer, r["claim"], r["evidence"], label=None) for r in batch]
            # Verify no prompt is truncated!
            for p in prompts:
                if len(tokenizer(p, add_special_tokens=False)["input_ids"]) > max_len:
                    truncated += 1

            enc = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_len,
            ).to(device)
            prompt_width = enc["input_ids"].shape[1]

            out = model.generate(
                **enc,
                max_new_tokens=10,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

            for i, row in enumerate(batch):
                gen_ids = out[i][prompt_width:]
                raw_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                pred = parse_label(raw_text)
                if pred == "unknown":
                    unparseable += 1
                y_true.append(row["label"])
                y_pred.append(pred)
                raw_outputs.append(raw_text)
                if pred != row["label"] and len(errors_sample) < 8:
                    errors_sample.append(
                        {
                            "case": row["case"],
                            "neg_kind": row["neg_kind"],
                            "true": row["label"],
                            "pred": pred,
                            "raw_output": raw_text[:100],
                            "claim": row["claim"],
                        }
                    )

            done = min(start + batch_size, len(rows))
            if done % 80 == 0 or done == len(rows):
                print(f"  [{tag}] {done}/{len(rows)}...", flush=True)

    total_s = round(time.perf_counter() - t_start, 2)
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)

    non_sup = [(t, p) for t, p in zip(y_true, y_pred) if t != "supported"]
    false_passes = sum(1 for _, p in non_sup if p == "supported")
    false_pass_rate = (false_passes / len(non_sup)) if non_sup else 0.0

    cm_labels = LABELS + (["unknown"] if "unknown" in y_pred else [])
    cm = confusion_matrix(y_true, y_pred, labels=cm_labels).tolist()
    report = classification_report(y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0)

    return {
        "tag": tag,
        "n_test": len(rows),
        "truncated_prompts": truncated,
        "accuracy_pct": round(acc * 100.0, 2),
        "macro_f1_pct": round(macro_f1 * 100.0, 2),
        "false_pass_rate_pct": round(false_pass_rate * 100.0, 2),
        "false_passes": false_passes,
        "n_non_supported": len(non_sup),
        "unparseable_count": unparseable,
        "total_eval_seconds": total_s,
        "avg_latency_ms": round((total_s * 1000.0) / max(1, len(rows)), 1),
        "confusion_matrix_labels": cm_labels,
        "confusion_matrix": cm,
        "per_class": {
            lbl: {
                "precision": round(report[lbl]["precision"] * 100.0, 2),
                "recall": round(report[lbl]["recall"] * 100.0, 2),
                "f1": round(report[lbl]["f1-score"] * 100.0, 2),
                "support": int(report[lbl]["support"]),
            }
            for lbl in LABELS
        },
        "error_samples": errors_sample,
    }


def main() -> None:
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    adapter_dir = Path("ml/models/qwen25_05b_verifier_lora")
    test_rows = load_jsonl(Path("data/finetune/test.jsonl"))
    out_path = Path("ml/results/verifier_comparison_max1024.json")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"Device={device}, dtype={dtype}, test_pairs={len(test_rows)} (unseen Train Ticket)", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 1. Evaluate untuned base model (max_len=1024, zero truncation)
    base_model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, use_kernels=False).to(device)
    base_model.config.use_cache = True
    print("\n=== Base Qwen2.5-0.5B-Instruct (max_len=1024) ===", flush=True)
    base_metrics = evaluate_batched(base_model, tokenizer, test_rows, device=device, max_len=1024, batch_size=8, tag="base")
    print(json.dumps({k: base_metrics[k] for k in ("accuracy_pct", "macro_f1_pct", "false_pass_rate_pct", "unparseable_count", "truncated_prompts")}, indent=2), flush=True)

    # 2. Load saved LoRA adapter on top of base model & evaluate identically
    ft_model = PeftModel.from_pretrained(base_model, str(adapter_dir)).to(device)
    ft_model.config.use_cache = True
    print("\n=== Fine-tuned Qwen2.5-0.5B-Instruct + LoRA (max_len=1024) ===", flush=True)
    ft_metrics = evaluate_batched(ft_model, tokenizer, test_rows, device=device, max_len=1024, batch_size=8, tag="finetuned_lora")
    print(json.dumps({k: ft_metrics[k] for k in ("accuracy_pct", "macro_f1_pct", "false_pass_rate_pct", "unparseable_count", "truncated_prompts")}, indent=2), flush=True)

    summary = {
        "model_name": model_name,
        "adapter_dir": str(adapter_dir),
        "dataset": "phamquiluan/RCAEval (RE2, CC BY 4.0) — 250 real cases, shortcut-free pairs",
        "train_systems": ["online_boutique", "sock_shop"],
        "test_system_unseen": "train_ticket",
        "n_train_pairs": 930,
        "n_val_pairs": 150,
        "n_test_pairs": len(test_rows),
        "max_len": 1024,
        "base": base_metrics,
        "finetuned": ft_metrics,
        "accuracy_delta_pct": round(ft_metrics["accuracy_pct"] - base_metrics["accuracy_pct"], 2),
        "macro_f1_delta_pct": round(ft_metrics["macro_f1_pct"] - base_metrics["macro_f1_pct"], 2),
        "false_pass_delta_pct": round(ft_metrics["false_pass_rate_pct"] - base_metrics["false_pass_rate_pct"], 2),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved fair zero-truncation comparison to {out_path}", flush=True)


if __name__ == "__main__":
    main()
