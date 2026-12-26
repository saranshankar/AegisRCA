"""Runtime wrapper for the fine-tuned Qwen2.5-0.5B-Instruct LoRA Evidence Verifier."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from config import settings
from ml.train_verifier_lora import format_prompt, parse_label


class LoRAVerifier:
    """Lazy-loading semantic claim-evidence verifier backed by our saved LoRA adapter."""

    def __init__(
        self,
        base_model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        adapter_dir: Optional[Path] = None,
        max_len: int = 1024,
    ) -> None:
        self.base_model_name = base_model_name
        self.adapter_dir = Path(adapter_dir or settings.LORA_VERIFIER_DIR)
        self.max_len = max_len
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str = "cpu"

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        if not self.adapter_dir.exists():
            raise FileNotFoundError(
                f"LoRA verifier adapter not found at {self.adapter_dir}. "
                "Run `python -m ml.train_verifier_lora` first."
            )

        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        use_bf16 = self._device == "cuda" and torch.cuda.is_bf16_supported()
        dtype = torch.bfloat16 if use_bf16 else (torch.float16 if self._device == "cuda" else torch.float32)

        self._tokenizer = AutoTokenizer.from_pretrained(self.base_model_name)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        base = AutoModelForCausalLM.from_pretrained(
            self.base_model_name,
            dtype=dtype,
            use_kernels=False,
        ).to(self._device)
        self._model = PeftModel.from_pretrained(base, str(self.adapter_dir)).to(self._device)
        self._model.config.use_cache = True
        self._model.eval()

    def verify_claim(self, claim_text: str, evidence_text: str) -> Dict[str, str]:
        """Classify whether `claim_text` is supported by `evidence_text`.

        Returns {"label": "supported"|"not_supported"|"not_enough_information"|"unknown", "raw_output": ...}.
        """
        import torch

        self._ensure_loaded()
        prompt = format_prompt(self._tokenizer, claim_text, evidence_text, label=None)
        enc = self._tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_len,
        ).to(self._device)

        with torch.no_grad():
            out = self._model.generate(
                **enc,
                max_new_tokens=10,
                do_sample=False,
                pad_token_id=self._tokenizer.pad_token_id,
            )

        gen_ids = out[0][enc["input_ids"].shape[1]:]
        raw_text = self._tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return {"label": parse_label(raw_text), "raw_output": raw_text}
