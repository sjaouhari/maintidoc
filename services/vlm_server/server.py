"""OpenAI-compatible VLM server (POST /v1/chat/completions), protected by an API key.

Self-contained on purpose: it imports nothing from `maintidoc`, so the Kaggle notebook embeds
this file as is (a test checks that the notebook's copy is identical).

Run: VLM_API_KEY=... VLM_SERVER_BACKEND=transformers python server.py
Backends: `transformers` (Qwen VL, 4-bit NF4, fp16, SDPA: T4) or `echo` (tests, no GPU).
One request at a time: a single GPU.
"""

from __future__ import annotations

import base64
import binascii
import hmac
import io
import os
import threading
import time
import uuid
from typing import Any, Literal, Protocol

from fastapi import Depends, FastAPI, Header, HTTPException
from PIL import Image
from pydantic import BaseModel, Field

MAX_IMAGES = 3
MAX_SIDE = 1024
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_NEW_TOKENS = 2048
MAX_PROMPT_CHARS = 32_000
DEFAULT_MODEL = ("Qwen/Qwen2.5-VL-7B-Instruct", "cc594898137f460bfe9f0759e9844b3ce807cfb5")


class ImageUrl(BaseModel):
    url: str


class ContentPart(BaseModel):
    type: Literal["text", "image_url"]
    text: str | None = None
    image_url: ImageUrl | None = None


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str | list[ContentPart]


class ChatRequest(BaseModel):
    model: str | None = None
    messages: list[Message] = Field(min_length=1)
    max_tokens: int = Field(default=512, ge=1, le=MAX_NEW_TOKENS)
    temperature: float = 0.0


class Generator(Protocol):
    model_id: str
    model_revision: str

    def generate(
        self, system: str, user: str, images: list[Image.Image], max_new_tokens: int
    ) -> tuple[str, int, int]: ...


class EchoGenerator:
    """No GPU: describes what it received (used by the tests)."""

    model_id, model_revision = "echo", "echo-1"

    def generate(
        self, system: str, user: str, images: list[Image.Image], max_new_tokens: int
    ) -> tuple[str, int, int]:
        sizes = [list(image.size) for image in images]
        return f'{{"echo": true, "images": {sizes}, "user_chars": {len(user)}}}', len(user), 1


class QwenGenerator:
    def __init__(self, model_id: str, revision: str) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        self.torch = torch
        self.model: Any = AutoModelForImageTextToText.from_pretrained(
            model_id,
            revision=revision,
            quantization_config=quant,
            dtype=torch.float16,
            attn_implementation="sdpa",
            device_map={"": 0},
        )
        self.processor: Any = AutoProcessor.from_pretrained(model_id, revision=revision)
        self.model_id, self.model_revision = model_id, revision

    def generate(
        self, system: str, user: str, images: list[Image.Image], max_new_tokens: int
    ) -> tuple[str, int, int]:
        content: list[dict[str, Any]] = [{"type": "image", "image": image} for image in images]
        content.append({"type": "text", "text": user})
        messages = [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": content},
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)
        inputs.pop("token_type_ids", None)
        n_in = int(inputs["input_ids"].shape[1])
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new_tokens = out[:, n_in:]
        text = self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
        return text, n_in, int(new_tokens.shape[1])


def decode_image(url: str) -> Image.Image:
    """data:image/png;base64,... or data:image/jpeg;base64,... -> checked, resized RGB image."""
    for prefix in ("data:image/png;base64,", "data:image/jpeg;base64,"):
        if url.startswith(prefix):
            break
    else:
        raise HTTPException(400, "images must be PNG or JPEG data URLs")
    try:
        data = base64.b64decode(url.split(",", 1)[1], validate=True)
    except (binascii.Error, ValueError) as error:
        raise HTTPException(400, "invalid base64 image") from error
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "image too large")
    if not (data.startswith(b"\x89PNG\r\n\x1a\n") or data.startswith(b"\xff\xd8\xff")):
        raise HTTPException(400, "not a PNG or JPEG image")
    try:
        opened = Image.open(io.BytesIO(data))
        opened.load()
    except Exception as error:
        raise HTTPException(400, "unreadable image") from error
    image: Image.Image = opened.convert("RGB")
    scale = min(1.0, MAX_SIDE / max(image.size))
    if scale < 1.0:
        image = image.resize(
            (int(image.width * scale), int(image.height * scale)), Image.Resampling.LANCZOS
        )
    return image


def split_messages(request: ChatRequest) -> tuple[str, str, list[Image.Image]]:
    system: list[str] = []
    texts: list[str] = []
    images: list[Image.Image] = []
    for message in request.messages:
        parts = (
            [ContentPart(type="text", text=message.content)]
            if isinstance(message.content, str)
            else message.content
        )
        for part in parts:
            if part.type == "text" and part.text:
                (system if message.role == "system" else texts).append(part.text)
            elif part.type == "image_url" and part.image_url is not None:
                images.append(decode_image(part.image_url.url))
    if len(images) > MAX_IMAGES:
        raise HTTPException(400, f"at most {MAX_IMAGES} images")
    user = "\n".join(texts)
    if len(user) + sum(len(s) for s in system) > MAX_PROMPT_CHARS:
        raise HTTPException(413, "prompt too long")
    return "\n".join(system), user, images


def create_app(generator: Generator, api_key: str) -> FastAPI:
    if len(api_key) < 16:
        raise ValueError("VLM_API_KEY must be at least 16 characters")
    app = FastAPI(title="MaintiDoc VLM server")
    gpu_lock = threading.Lock()
    expected = f"Bearer {api_key}".encode()

    def check_key(authorization: str | None = Header(default=None)) -> None:
        if authorization is None or not hmac.compare_digest(authorization.encode(), expected):
            raise HTTPException(401, "invalid API key")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "model": generator.model_id}

    @app.post("/v1/chat/completions", dependencies=[Depends(check_key)])
    def chat(request: ChatRequest) -> dict[str, Any]:
        system, user, images = split_messages(request)
        with gpu_lock:
            start = time.perf_counter()
            text, n_in, n_out = generator.generate(system, user, images, request.max_tokens)
            seconds = time.perf_counter() - start
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "model": generator.model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": n_in,
                "completion_tokens": n_out,
                "total_tokens": n_in + n_out,
            },
            "maintidoc": {
                "model_revision": generator.model_revision,
                "gpu_seconds": round(seconds, 3),
            },
        }

    return app


def main() -> None:
    import uvicorn

    api_key = os.environ.get("VLM_API_KEY", "")
    backend = os.environ.get("VLM_SERVER_BACKEND", "transformers")
    model_id = os.environ.get("VLM_MODEL_ID", DEFAULT_MODEL[0])
    revision = os.environ.get("VLM_MODEL_REVISION", DEFAULT_MODEL[1])
    generator: Generator = (
        EchoGenerator() if backend == "echo" else QwenGenerator(model_id, revision)
    )
    # Localhost only: the tunnel runs on the same machine and is the only way in.
    uvicorn.run(
        create_app(generator, api_key),
        host="127.0.0.1",
        port=int(os.environ.get("VLM_PORT", "8000")),
    )


if __name__ == "__main__":
    main()
