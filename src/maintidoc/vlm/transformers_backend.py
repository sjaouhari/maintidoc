"""Qwen VL in-process with transformers, 4-bit NF4 on a T4 (Kaggle batch evaluation).

T4 constraints: fp16 compute (no bf16), SDPA attention (no FlashAttention 2), one GPU.
Needs a GPU and `transformers`, `bitsandbytes`, `accelerate`: imported only when constructed.
"""

from __future__ import annotations

import time
from typing import Any

from maintidoc.config import ModelRef, VLMSettings
from maintidoc.vlm.base import VLMRequest, VLMResponse, check_request


class TransformersBackend:
    def __init__(self, ref: ModelRef, limits: VLMSettings) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        self._torch = torch
        self._model: Any = AutoModelForImageTextToText.from_pretrained(
            ref.id,
            revision=ref.revision,
            quantization_config=quant,
            dtype=torch.float16,
            attn_implementation="sdpa",
            device_map={"": 0},
        )
        self._processor: Any = AutoProcessor.from_pretrained(ref.id, revision=ref.revision)
        self.model_id, self.model_revision, self.limits = ref.id, ref.revision, limits

    def generate(self, request: VLMRequest) -> VLMResponse:
        check_request(request, self.limits)
        content: list[dict[str, Any]] = [
            {"type": "image", "image": image} for image in request.images
        ]
        content.append({"type": "text", "text": request.user})
        messages = [
            {"role": "system", "content": [{"type": "text", "text": request.system}]},
            {"role": "user", "content": content},
        ]
        inputs = self._processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self._model.device)
        inputs.pop("token_type_ids", None)
        n_in = int(inputs["input_ids"].shape[1])
        self._torch.cuda.synchronize()
        start = time.perf_counter()
        with self._torch.inference_mode():
            out = self._model.generate(
                **inputs, max_new_tokens=request.max_new_tokens, do_sample=False
            )
        self._torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        new_tokens = out[:, n_in:]
        text = self._processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
        return VLMResponse(
            text=text,
            model_id=self.model_id,
            model_revision=self.model_revision,
            latency_ms=int(seconds * 1000),
            input_tokens=n_in,
            output_tokens=int(new_tokens.shape[1]),
            gpu_seconds=seconds,
        )
