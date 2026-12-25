"""Fine-tune Qwen/Qwen2.5-0.5B-Instruct with LoRA as a 3-class RCA Evidence Verifier.

Fits cleanly on a 4 GB VRAM GPU (e.g. RTX 3050 Laptop GPU) using fp16 + LoRA.
Evaluates BOTH the untuned base model AND the fine-tuned LoRA model on the exact
same unseen-system test split (`data/finetune/test.jsonl`, Train Ticket), and reports:
  - Overall accuracy
  - Macro-F1
  - Per-class precision / recall / F1
  - False-pass rate (non-supported claims wrongly predicted as `supported`)
  - Confusion matrix & median latency
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from peft import LoraConfig, get_peft_model, TaskType
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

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


class VerifierSFTDataset(Dataset):
    """Causal LM dataset masking prompt tokens with -100 so loss is ONLY on the label tokens."""

    def __init__(self, rows: List[Dict[str, Any]], tokenizer: Any, max_len: int = 512) -> None:
        self.samples: List[Dict[str, torch.Tensor]] = []
        for row in rows:
            prompt_text = format_prompt(tokenizer, row["claim"], row["evidence"], label=None)
            full_text = format_prompt(tokenizer, row["claim"], row["evidence"], label=row["label"])

            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            full_enc = tokenizer(
                full_text,
                add_special_tokens=False,
                truncation=True,
                max_length=max_len,
            )
            input_ids = full_enc["input_ids"]
            attention_mask = full_enc["attention_mask"]
            prompt_len = min(len(prompt_ids), len(input_ids))

            labels = [-100] * prompt_len + input_ids[prompt_len:]
            self.samples.append(
                {
                    "input_ids": torch.tensor(input_ids, dtype=torch.long),
                    "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.samples[idx]


class PadCollator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        max_len = max(x["input_ids"].size(0) for x in batch)
        input_ids, attention_mask, labels = [], [], []
        for x in batch:
            pad = max_len - x["input_ids"].size(0)
            input_ids.append(torch.cat([x["input_ids"], torch.full((pad,), self.pad_token_id, dtype=torch.long)]))
            attention_mask.append(torch.cat([x["attention_mask"], torch.zeros((pad,), dtype=torch.long)]))
            labels.append(torch.cat([x["labels"], torch.full((pad,), -100, dtype=torch.long)]))
        return {
            "input_ids": torch.stack(input_ids),
            "attention_mask": torch.stack(attention_mask),
            "labels": torch.stack(labels),
        }


def evaluate_model(
    model: Any,
    tokenizer: Any,
    rows: List[Dict[str, Any]],
    device: str,
    max_len: int = 512,
    tag: str = "model",
) -> Dict[str, Any]:
    model.eval()
    y_true: List[str] = []
    y_pred: List[str] = []
    latencies: List[float] = []
    unparseable = 0

    with torch.no_grad():
        for idx, row in enumerate(rows):
            prompt = format_prompt(tokenizer, row["claim"], row["evidence"], label=None)
            enc = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=max_len,
            ).to(device)
            t0 = time.perf_counter()
            out = model.generate(
                **enc,
                max_new_tokens=10,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            latencies.append(time.perf_counter() - t0)
            gen_ids = out[0][enc["input_ids"].shape[1]:]
            raw_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            pred = parse_label(raw_text)
            if pred == "unknown":
                unparseable += 1
            y_true.append(row["label"])
            y_pred.append(pred)
            if (idx + 1) % 50 == 0 or (idx + 1) == len(rows):
                print(f"  [{tag}] evaluated {idx + 1}/{len(rows)}...", flush=True)

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)

    # False-pass rate: non-supported claims wrongly accepted as "supported"
    non_sup = [(t, p) for t, p in zip(y_true, y_pred) if t != "supported"]
    false_passes = sum(1 for _, p in non_sup if p == "supported")
    false_pass_rate = (false_passes / len(non_sup)) if non_sup else 0.0

    cm_labels = LABELS + (["unknown"] if "unknown" in y_pred else [])
    cm = confusion_matrix(y_true, y_pred, labels=cm_labels).tolist()
    report = classification_report(y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0)

    lat_sorted = sorted(latencies)
    median_lat = lat_sorted[len(lat_sorted) // 2] if lat_sorted else 0.0

    return {
        "tag": tag,
        "n_test": len(rows),
        "accuracy_pct": round(acc * 100.0, 2),
        "macro_f1_pct": round(macro_f1 * 100.0, 2),
        "false_pass_rate_pct": round(false_pass_rate * 100.0, 2),
        "false_passes": false_passes,
        "n_non_supported": len(non_sup),
        "unparseable_count": unparseable,
        "median_latency_ms": round(median_lat * 1000.0, 1),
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
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA fine-tune Qwen2.5-0.5B-Instruct verifier on RCAEval.")
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--data-dir", type=Path, default=Path("data/finetune"))
    parser.add_argument("--output-dir", type=Path, default=Path("ml/models/qwen25_05b_verifier_lora"))
    parser.add_argument("--results-path", type=Path, default=Path("ml/results/verifier_comparison.json"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--max-eval", type=int, default=0, help="0 = evaluate full unseen test split")
    parser.add_argument("--base-cache", type=Path, default=None, help="Optional JSON with already-measured base metrics")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device == "cuda" else torch.float32)
    print(f"Using device={device}, dtype={dtype}, model={args.model_name}", flush=True)

    train_rows = load_jsonl(args.data_dir / "train.jsonl")
    val_rows = load_jsonl(args.data_dir / "val.jsonl")
    test_rows = load_jsonl(args.data_dir / "test.jsonl")
    if args.max_eval > 0:
        test_rows = test_rows[: args.max_eval]
    print(f"Loaded pairs: train={len(train_rows)}, val={len(val_rows)}, test(unseen TT)={len(test_rows)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        dtype=dtype,
        use_kernels=False,
    ).to(device)
    base_model.config.use_cache = True

    if args.base_cache and args.base_cache.exists():
        print(f"\n=== Step 1: Loading measured BASE metrics from {args.base_cache} ===", flush=True)
        base_metrics = json.loads(args.base_cache.read_text(encoding="utf-8"))
    else:
        print("\n=== Step 1: Evaluating BASE model on unseen Train Ticket test set ===", flush=True)
        base_metrics = evaluate_model(base_model, tokenizer, test_rows, device=device, max_len=args.max_len, tag="base")
    print(json.dumps({k: base_metrics[k] for k in ("accuracy_pct", "macro_f1_pct", "false_pass_rate_pct", "unparseable_count")}, indent=2), flush=True)

    print("\n=== Step 2: Fine-tuning LoRA adapter on OB + SS training set ===", flush=True)
    base_model.config.use_cache = False
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    peft_model.print_trainable_parameters()

    train_ds = VerifierSFTDataset(train_rows, tokenizer, max_len=args.max_len)
    val_ds = VerifierSFTDataset(val_rows, tokenizer, max_len=args.max_len)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_args = TrainingArguments(
        output_dir=str(args.output_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_steps=10,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        bf16=use_bf16,
        fp16=(device == "cuda" and not use_bf16),
        report_to="none",
        seed=args.seed,
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=peft_model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=PadCollator(tokenizer.pad_token_id),
    )
    t_train = time.perf_counter()
    train_out = trainer.train()
    train_seconds = round(time.perf_counter() - t_train, 1)

    peft_model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"Saved fine-tuned LoRA adapter to {args.output_dir} (trained in {train_seconds}s)", flush=True)

    print("\n=== Step 3: Evaluating FINE-TUNED LoRA model on unseen Train Ticket test set ===", flush=True)
    peft_model.config.use_cache = True
    ft_metrics = evaluate_model(peft_model, tokenizer, test_rows, device=device, max_len=args.max_len, tag="finetuned_lora")
    print(json.dumps({k: ft_metrics[k] for k in ("accuracy_pct", "macro_f1_pct", "false_pass_rate_pct", "unparseable_count")}, indent=2), flush=True)

    summary = {
        "model_name": args.model_name,
        "dataset": "phamquiluan/RCAEval (RE2 + RE3, CC BY 4.0)",
        "train_systems": ["online_boutique", "sock_shop"],
        "test_system_unseen": "train_ticket",
        "n_train_pairs": len(train_rows),
        "n_val_pairs": len(val_rows),
        "n_test_pairs": len(test_rows),
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "lora_r": 16,
        "lora_alpha": 32,
        "train_loss": round(float(train_out.training_loss), 4),
        "train_seconds": train_seconds,
        "device": device,
        "base": base_metrics,
        "finetuned": ft_metrics,
        "accuracy_delta_pct": round(ft_metrics["accuracy_pct"] - base_metrics["accuracy_pct"], 2),
        "false_pass_delta_pct": round(ft_metrics["false_pass_rate_pct"] - base_metrics["false_pass_rate_pct"], 2),
    }
    args.results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(args.results_path, "w", encoding="utf-8") as rf:
        json.dump(summary, rf, indent=2)
    print(f"\nSaved full comparison report to {args.results_path}")


if __name__ == "__main__":
    main()
