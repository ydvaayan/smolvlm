import io
import json
import os
import re
import threading
import time
import uuid
from base64 import b64decode
from typing import Any, Dict, List, Optional

import torch
from fastapi import FastAPI, HTTPException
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

_DTYPE_MAP = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def _resolve_dtype(device: str) -> torch.dtype:
    dtype_str = os.getenv("TORCH_DTYPE", "auto").lower()
    if dtype_str in _DTYPE_MAP:
        return _DTYPE_MAP[dtype_str]
    if device == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def _load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = _resolve_dtype(device)
    attn_impl = os.getenv("ATTN_IMPL", "flash_attention_2") if device == "cuda" else "eager"
    load_kwargs = dict(torch_dtype=dtype, _attn_implementation=attn_impl)

    source = MODEL_ID
    if LOCAL_MODEL_PATH and os.path.isdir(LOCAL_MODEL_PATH):
        try:
            model = AutoModelForVision2Seq.from_pretrained(
                LOCAL_MODEL_PATH, **load_kwargs, local_files_only=True)
            source = LOCAL_MODEL_PATH
        except OSError:
            model = AutoModelForVision2Seq.from_pretrained(MODEL_ID, **load_kwargs)
    else:
        model = AutoModelForVision2Seq.from_pretrained(MODEL_ID, **load_kwargs)

    if device == "cuda":
        model.to(device)
    if LORA_CHECKPOINT_PATH and os.path.isdir(LORA_CHECKPOINT_PATH):
        model = PeftModel.from_pretrained(model, LORA_CHECKPOINT_PATH)
    model.eval()

    local_only = source != MODEL_ID
    try:
        processor = AutoProcessor.from_pretrained(source, local_files_only=local_only)
    except OSError:
        processor = AutoProcessor.from_pretrained(MODEL_ID)

    return model, processor


def get_model():
    global _model, _processor
    if _model is None:
        with _model_lock:
            if _model is None:
                _model, _processor = _load_model()
    return _model, _processor


@_app.on_event("startup")
def _warm_start_model():
    get_model()


def _generate_text(messages, images, max_new_tokens, temperature, repetition_penalty):
    model, processor = get_model()
    device = model.device

    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=text, images=images, return_tensors="pt") if images else \
             processor(text=text, return_tensors="pt")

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

    if prompt_tokens > 0 and generated_ids.shape[-1] > prompt_tokens:
        completion_ids = generated_ids[:, prompt_tokens:]
    else:
        completion_ids = generated_ids
    completion_tokens = completion_ids.shape[-1]

    decoded = processor.batch_decode(completion_ids, skip_special_tokens=True)[0].strip()
    if not decoded:
        decoded = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

    return decoded, int(prompt_tokens), int(completion_tokens)


# ---------------------------------------------------------------------------
# OpenAI-compatible helpers
# ---------------------------------------------------------------------------

def _image_from_data_url(data_url: str) -> Image.Image:
    if not data_url.startswith("data:"):
        raise HTTPException(status_code=400, detail="Only data URLs are supported for image_url")
    header, _, payload = data_url.partition(",")
    if not payload or ";base64" not in header:
        raise HTTPException(status_code=400, detail="image_url data URL must be base64-encoded")
    return Image.open(io.BytesIO(b64decode(payload))).convert("RGB")


def _openai_to_internal_messages(messages):
    internal_messages = []
    images = []

    for msg in messages:
        role = msg.get("role")
        if role not in {"system", "user", "assistant"}:
            raise HTTPException(status_code=400, detail=f"Unsupported role: {role}")

        content = msg.get("content")
        if isinstance(content, str):
            internal_content = [{"type": "text", "text": content}]
        elif isinstance(content, list):
            internal_content = []
            for item in content:
                item_type = item.get("type")
                if item_type == "text":
                    internal_content.append({"type": "text", "text": item.get("text", "")})
                elif item_type == "image_url":
                    image_obj = item.get("image_url", {})
                    image_url = image_obj if isinstance(image_obj, str) else image_obj.get("url")
                    if not image_url:
                        raise HTTPException(status_code=400, detail="Missing image_url.url")
                    images.append(_image_from_data_url(image_url))
                    internal_content.append({"type": "image"})
                else:
                    raise HTTPException(status_code=400, detail=f"Unsupported content type: {item_type}")
        else:
            raise HTTPException(status_code=400, detail="Message content must be a string or an array")

        internal_messages.append({"role": role, "content": internal_content})

    return internal_messages, images


# ---------------------------------------------------------------------------
# Shared request/response helpers
# ---------------------------------------------------------------------------

def _resolve_gen_params(req, default_rep_penalty=1.0):
    max_tokens = req.max_completion_tokens or req.max_tokens or 256
    if max_tokens <= 0 or max_tokens > 2048:
        raise HTTPException(status_code=400, detail="max_tokens must be between 1 and 2048")
    temperature = float(req.temperature or 0.0)
    rep_penalty = float(req.repetition_penalty if req.repetition_penalty is not None else default_rep_penalty)
    if rep_penalty <= 0:
        raise HTTPException(status_code=400, detail="repetition_penalty must be > 0")
    return max_tokens, temperature, rep_penalty


def _build_response(text, prompt_tokens, completion_tokens):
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
# Endpoints
# ---------------------------------------------------------------------------

class ChatCompletionsRequest(BaseModel):
    model: Optional[str] = None
    messages: List[Dict[str, Any]]
    max_tokens: Optional[int] = 256
    max_completion_tokens: Optional[int] = None
    temperature: Optional[float] = 0.0
    repetition_penalty: Optional[float] = 1.0
    stream: bool = False


class InferRequest(BaseModel):
    model: Optional[str] = None
    messages: List[Dict[str, Any]]
    max_tokens: Optional[int] = 256
    max_completion_tokens: Optional[int] = None
    temperature: Optional[float] = 0.0
    repetition_penalty: Optional[float] = 1.1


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

    max_new_tokens, temperature, rep_penalty = _resolve_gen_params(req)
    internal_messages, images = _openai_to_internal_messages(req.messages)
    text, prompt_tokens, completion_tokens = _generate_text(
        internal_messages, images or None, max_new_tokens, temperature, rep_penalty,
    )
    return _build_response(text, prompt_tokens, completion_tokens)


# ---------------------------------------------------------------------------
# /infer — cuagent endpoint
#
# Receives the verbose worker system prompt (with device context, element map,
# action history, etc.) and transforms it into the compact training format
# before running inference.
# ---------------------------------------------------------------------------

# Must match COMPACT_SYSTEM_PROMPT in preprocess_cuagent.py exactly.
_COMPACT_SYSTEM_PROMPT = (
    "You are a macOS automation agent. Given a screenshot and element map, output a JSON action plan.\n"
    "Actions: click, right_click, double_click, type, key, scroll, open_app, applescript, wait, complete.\n"
    "Element IDs use grid format: prefix_rROWcCOL.\n"
    'Output JSON: {"steps": [{"action": "...", "element": "...", ...}]}'
)

_RE_APP_NAME = re.compile(r"Current app:\s*(.+?)\s*\(")
_RE_SCREEN_SIZE = re.compile(r"Screen:\s*(\d+x\d+)")
_RE_ELEMENT_ID = re.compile(r"^\[([^\]]+)\]", re.MULTILINE)
_RE_ACTION_HISTORY = re.compile(
    r"\n\nACTION HISTORY \(what you already did\):\n((?:- .+\n?)+)", re.MULTILINE,
)
_RE_TASK_LINE = re.compile(r"\nTask:\s*(.+)")


def _extract_element_map_section(system_prompt: str) -> str:
    lines = system_prompt.split("\n")
    map_lines = []
    in_map = False
    for line in lines:
        if line.startswith("ELEMENT MAP ("):
            in_map = True
            map_lines.append(line)
        elif in_map:
            if line.startswith("["):
                map_lines.append(line)
            else:
                break
    return "\n".join(map_lines)


def _compress_element_map(text: str) -> str:
    out = []
    for line in text.split("\n"):
        if line.startswith("ELEMENT MAP ("):
            line = re.sub(r",\s*\d+/\d+\s+shown", "", line)
        aka_idx = line.find(" aka:")
        if aka_idx >= 0:
            line = line[:aka_idx]
        line = re.sub(r'\s+value="[^"]*"', "", line)
        line = re.sub(r",?\b(?:focused|scrollable|disabled)\b,?", ",", line)
        line = re.sub(r",,+", ",", line)
        line = re.sub(r",(\s)", r"\1", line)
        line = re.sub(r"\s{2,}", " ", line)
        out.append(line)
    return "\n".join(out)


def _build_compact_prompt(element_map_text: str, task_instruction: str,
                          app_name: str = "", screen_size: str = "") -> str:
    parts = [_COMPACT_SYSTEM_PROMPT, ""]
    if app_name or screen_size:
        ctx_parts = []
        if app_name:
            ctx_parts.append(f"App: {app_name}")
        if screen_size:
            ctx_parts.append(f"Screen: {screen_size}")
        parts.append(" | ".join(ctx_parts))
        parts.append("")
    parts.append(element_map_text)
    parts.append("")
    parts.append(f"Task: {task_instruction}")
    return "\n".join(parts)


def _extract_task_from_system(system_text: str) -> str:
    m = _RE_TASK_LINE.search(system_text)
    return m.group(1).strip() if m else ""


def _extract_action_history(system_text: str) -> str:
    """Extract ACTION HISTORY block, normalized to training format."""
    m = _RE_ACTION_HISTORY.search(system_text)
    if not m:
        return ""
    lines = []
    step_num = 0
    for line in m.group(1).strip().split("\n"):
        line = line.strip()
        if not line.startswith("- "):
            continue
        if " reasoning:" in line:
            continue
        step_num += 1
        entry = re.sub(r"^- iter \d+(?:\s*\[[^\]]*\])?:\s*", "", line)
        lines.append(f"- step {step_num}: {entry}")
    if not lines:
        return ""
    return "ACTION HISTORY (what you already did):\n" + "\n".join(lines)


def _postprocess_plan(vlm_output: str, valid_element_ids: set | None = None) -> dict | None:
    """Extract JSON from VLM output, validate element IDs."""
    m = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", vlm_output, re.DOTALL)
    if m:
        vlm_output = m.group(1).strip()

    start = vlm_output.find("{")
    if start < 0:
        return None
    depth = 0
    data = None
    for i in range(start, len(vlm_output)):
        if vlm_output[i] == "{":
            depth += 1
        elif vlm_output[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    data = json.loads(vlm_output[start : i + 1])
                except json.JSONDecodeError:
                    return None
                break
    if data is None:
        return None

    data.setdefault("reasoning", "")
    data.setdefault("confidence", "medium")
    data.setdefault("progress", "")
    data.setdefault("steps", [])

    if valid_element_ids:
        for step in data["steps"]:
            eid = step.get("element")
            if not eid or eid in valid_element_ids:
                continue
            prefix = eid.split("_")[0] + "_" if "_r" in eid else None
            grid = eid[eid.index("_r"):] if "_r" in eid else None
            match = None
            if prefix and grid:
                match = next((v for v in valid_element_ids if v.endswith(grid)), None)
            if not match and prefix:
                match = next((v for v in valid_element_ids if v.startswith(prefix)), None)
            if match:
                step["element"] = match
            else:
                step.pop("element", None)

    return data


def _preprocess_infer_messages(messages):
    """Transform verbose worker messages into the compact training format."""
    system_text = ""
    other_messages = []
    for msg in messages:
        if msg.get("role") == "system":
            content = msg.get("content", "")
            system_text = content if isinstance(content, str) else ""
        else:
            other_messages.append(msg)

    raw_map = _extract_element_map_section(system_text)
    valid_ids = set()

    if raw_map:
        compressed_map = _compress_element_map(raw_map)
        valid_ids = set(_RE_ELEMENT_ID.findall(compressed_map))
        m = _RE_APP_NAME.search(system_text)
        app_name = m.group(1).strip() if m else ""
        m = _RE_SCREEN_SIZE.search(system_text)
        screen_size = m.group(1) if m else ""
        task = _extract_task_from_system(system_text)
        compact_prompt = _build_compact_prompt(compressed_map, task, app_name, screen_size)

        action_history = _extract_action_history(system_text)
        if action_history:
            compact_prompt += "\n\n" + action_history
    else:
        compact_prompt = system_text

    _, images = _openai_to_internal_messages(other_messages)

    training_messages = [
        {"role": "system", "content": [{"type": "text", "text": compact_prompt}]},
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": "Current screenshot."},
        ]},
    ]

    return training_messages, images[-1:] if images else [], valid_ids


@_app.post("/infer")
async def infer(req: InferRequest):
    max_new_tokens, temperature, rep_penalty = _resolve_gen_params(req, default_rep_penalty=1.1)
    training_messages, images, valid_ids = _preprocess_infer_messages(req.messages)
    decoded, prompt_tokens, completion_tokens = _generate_text(
        training_messages, images or None, max_new_tokens, temperature, rep_penalty,
    )
    plan = _postprocess_plan(decoded, valid_ids or None)
    if plan is not None:
        decoded = json.dumps(plan, ensure_ascii=False)
    return _build_response(decoded, prompt_tokens, completion_tokens)


app = _app
