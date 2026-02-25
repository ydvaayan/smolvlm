import io
import os
import threading
import time
import uuid
from base64 import b64decode
from typing import Any, Dict, List, Optional, Tuple

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel
from transformers import AutoModelForVision2Seq, AutoProcessor
from peft import PeftModel


MODEL_ID = os.getenv("MODEL_ID", "HuggingFaceTB/SmolVLM-500M-Instruct")
LOCAL_MODEL_PATH = os.getenv("LOCAL_MODEL_PATH")
LORA_CHECKPOINT_PATH = os.getenv(
    "LORA_CHECKPOINT_PATH",
    "/home/aayanyadav/smolvlm/models/lora-finetuned-SmolVLM500/checkpoint-280",
)

_app = FastAPI(title="SmolVLM 500M API")

_model = None
_processor = None
_model_lock = threading.Lock()


def _resolve_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _resolve_dtype(device: str) -> torch.dtype:
    dtype_str = os.getenv("TORCH_DTYPE", "auto").lower()
    if dtype_str == "float32":
        return torch.float32
    if dtype_str == "float16":
        return torch.float16
    if dtype_str == "bfloat16":
        return torch.bfloat16
    if device == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


def _load_model() -> Tuple[AutoModelForVision2Seq, AutoProcessor, str, torch.dtype]:
    device = _resolve_device()
    dtype = _resolve_dtype(device)

    attn_impl = "eager"
    if device == "cuda":
        attn_impl = os.getenv("ATTN_IMPL", "flash_attention_2")

    model_source = MODEL_ID
    local_only = False
    if LOCAL_MODEL_PATH and os.path.isdir(LOCAL_MODEL_PATH):
        model_source = LOCAL_MODEL_PATH
        local_only = True

    try:
        model = AutoModelForVision2Seq.from_pretrained(
            model_source,
            torch_dtype=dtype,
            _attn_implementation=attn_impl,
            local_files_only=local_only,
        )
    except OSError:
        if local_only:
            model_source = MODEL_ID
            local_only = False
            model = AutoModelForVision2Seq.from_pretrained(
                model_source,
                torch_dtype=dtype,
                _attn_implementation=attn_impl,
            )
        else:
            raise

    if device == "cuda":
        model.to(device)

    if LORA_CHECKPOINT_PATH and os.path.isdir(LORA_CHECKPOINT_PATH):
        model = PeftModel.from_pretrained(model, LORA_CHECKPOINT_PATH)

    model.eval()

    try:
        processor = AutoProcessor.from_pretrained(model_source, local_files_only=local_only)
    except OSError:
        if local_only:
            processor = AutoProcessor.from_pretrained(MODEL_ID)
        else:
            raise

    # Guard against invalid processor settings where size.longest_edge > max_image_size
    if hasattr(processor, "image_processor"):
        ip = processor.image_processor
        max_size = getattr(ip, "max_image_size", None)
        size = getattr(ip, "size", None)
        res_max = getattr(ip, "resolution_max_side", None)

        def _longest_edge_value(v):
            if isinstance(v, dict):
                return v.get("longest_edge")
            return v

        try:
            max_size_val = _longest_edge_value(max_size)
            size_val = _longest_edge_value(size)
            max_size_val = int(max_size_val) if max_size_val is not None else None
            size_val = int(size_val) if size_val is not None else None
            res_max_val = int(res_max) if res_max is not None else None

            if max_size_val is not None:
                if size_val is not None and size_val > max_size_val:
                    if isinstance(size, dict):
                        ip.size["longest_edge"] = max_size_val
                    else:
                        ip.size = max_size_val
                if res_max_val is not None and res_max_val > max_size_val:
                    ip.resolution_max_side = max_size_val
        except (TypeError, ValueError):
            pass

    return model, processor, device, dtype


def get_model():
    global _model, _processor
    if _model is None or _processor is None:
        with _model_lock:
            if _model is None or _processor is None:
                _model, _processor, _device, _dtype = _load_model()
    return _model, _processor


@_app.on_event("startup")
def _warm_start_model() -> None:
    get_model()


def _generate_text(
    messages: List[Dict[str, Any]],
    images: Optional[List[Image.Image]],
    max_new_tokens: int,
    temperature: float,
    repetition_penalty: float,
) -> Tuple[str, int, int]:
    model, processor = get_model()
    device = model.device

    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    if images:
        inputs = processor(text=text, images=images, return_tensors="pt")
    else:
        inputs = processor(text=text, return_tensors="pt")

    if device.type == "cuda":
        inputs = {k: v.to(device) for k, v in inputs.items()}

    input_ids = inputs.get("input_ids")
    prompt_tokens = input_ids.shape[-1] if input_ids is not None else 0

    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0.0,
        "repetition_penalty": repetition_penalty,
        "synced_gpus": False,
    }
    if temperature > 0.0:
        gen_kwargs["temperature"] = temperature

    with torch.inference_mode():
        generated_ids = model.generate(**inputs, **gen_kwargs)

    completion_ids = generated_ids
    if prompt_tokens > 0 and generated_ids.shape[-1] > prompt_tokens:
        completion_ids = generated_ids[:, prompt_tokens:]
    completion_tokens = completion_ids.shape[-1]

    decoded = processor.batch_decode(completion_ids, skip_special_tokens=True)[0].strip()
    if not decoded:
        decoded = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

    return decoded, int(prompt_tokens), int(completion_tokens)


# ---------------------------------------------------------------------------
# OpenAI-compatible helpers (unchanged, already correct)
# ---------------------------------------------------------------------------

def _image_from_data_url(data_url: str) -> Image.Image:
    if not data_url.startswith("data:"):
        raise HTTPException(status_code=400, detail="Only data URLs are supported for image_url")
    try:
        header, payload = data_url.split(",", 1)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid data URL for image_url") from exc
    if ";base64" not in header:
        raise HTTPException(status_code=400, detail="image_url data URL must be base64-encoded")
    raw = b64decode(payload)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def _openai_to_internal_messages(
    messages: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Image.Image]]:
    internal_messages: List[Dict[str, Any]] = []
    images: List[Image.Image] = []

    for msg in messages:
        role = msg.get("role")
        if role not in {"system", "user", "assistant"}:
            raise HTTPException(status_code=400, detail=f"Unsupported role: {role}")

        content = msg.get("content")
        internal_content: List[Dict[str, str]] = []

        if isinstance(content, str):
            internal_content.append({"type": "text", "text": content})
        elif isinstance(content, list):
            for item in content:
                item_type = item.get("type")
                if item_type == "text":
                    internal_content.append({"type": "text", "text": item.get("text", "")})
                elif item_type == "image_url":
                    image_obj = item.get("image_url", {})
                    image_url = image_obj if isinstance(image_obj, str) else image_obj.get("url")
                    if not image_url:
                        raise HTTPException(status_code=400, detail="Missing image_url.url")
                    pil = _image_from_data_url(image_url)
                    images.append(pil)
                    internal_content.append({"type": "image"})
                else:
                    raise HTTPException(status_code=400, detail=f"Unsupported content type: {item_type}")
        else:
            raise HTTPException(status_code=400, detail="Message content must be a string or an array")

        internal_messages.append({"role": role, "content": internal_content})

    return internal_messages, images


class ChatCompletionsRequest(BaseModel):
    model: Optional[str] = None
    messages: List[Dict[str, Any]]
    max_tokens: Optional[int] = 256
    max_completion_tokens: Optional[int] = None
    temperature: Optional[float] = 0.0
    repetition_penalty: Optional[float] = 1.0
    stream: bool = False


@_app.get("/health")
def health():
    return {"status": "ok", "model_id": MODEL_ID}


@_app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [{"id": MODEL_ID, "object": "model", "created": 0, "owned_by": "local"}],
    }


@_app.get("/v1/models/{model_id}")
def retrieve_model(model_id: str):
    if model_id != MODEL_ID:
        raise HTTPException(status_code=404, detail="Model not found")
    return {"id": MODEL_ID, "object": "model", "created": 0, "owned_by": "local"}


@_app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionsRequest):
    if req.stream:
        raise HTTPException(status_code=400, detail="stream=true is not supported")
    if req.model and req.model != MODEL_ID:
        raise HTTPException(status_code=400, detail=f"Unknown model '{req.model}'")

    max_new_tokens = req.max_completion_tokens if req.max_completion_tokens is not None else req.max_tokens
    if max_new_tokens is None:
        max_new_tokens = 256
    if max_new_tokens <= 0 or max_new_tokens > 2048:
        raise HTTPException(status_code=400, detail="max_tokens must be between 1 and 2048")

    temperature = float(req.temperature if req.temperature is not None else 0.0)
    repetition_penalty = float(req.repetition_penalty if req.repetition_penalty is not None else 1.0)
    if repetition_penalty <= 0:
        raise HTTPException(status_code=400, detail="repetition_penalty must be > 0")

    internal_messages, images = _openai_to_internal_messages(req.messages)
    text, prompt_tokens, completion_tokens = _generate_text(
        messages=internal_messages,
        images=images or None,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        repetition_penalty=repetition_penalty,
    )

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL_ID,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


# ---------------------------------------------------------------------------
# /infer — cuagent endpoint (MUST match training message structure exactly)
# ---------------------------------------------------------------------------
# Training format (from cuagent_dataset.py):
#   system: [compact prompt with element map + task]
#   user:   [image] + "Current screenshot."
#
# custom_client.py sends:
#   prompt = compressed system prompt  (Form field)
#   image  = screenshot                (File upload)

@_app.post("/infer")
async def infer(
    image: UploadFile = File(...),
    prompt: str = Form(...),
    max_new_tokens: int = Form(256),
    temperature: float = Form(0.0),
    repetition_penalty: float = Form(1.0),
):
    if max_new_tokens <= 0 or max_new_tokens > 2048:
        return {"error": "max_new_tokens must be between 1 and 2048"}
    if repetition_penalty <= 0:
        return {"error": "repetition_penalty must be > 0"}

    raw = await image.read()
    pil = Image.open(io.BytesIO(raw)).convert("RGB")

    # Build messages matching the EXACT training structure:
    #   system message -> compact prompt (element map + task + rules)
    #   user message   -> image + "Current screenshot."
    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": prompt}],
        },
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": "Current screenshot."},
            ],
        },
    ]

    decoded, prompt_tokens, completion_tokens = _generate_text(
        messages=messages,
        images=[pil],
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        repetition_penalty=repetition_penalty,
    )

    return {
        "text": decoded,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


app = _app
