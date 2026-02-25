# SmolVLM 250M Local API

This repo provides a minimal FastAPI server to run SmolVLM (~250M) locally with image + text input and text output.

## Quickstart

1. Create a venv and install deps:

```bash
conda create --name smolvlm python=3.10
conda activate smolvlm
pip install -r requirements.txt
```

2. Run the server:

```bash
export MODEL_ID=HuggingFaceTB/SmolVLM-256M-Instruct
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

3. Call the legacy API:

```bash
curl -s -X POST "http://localhost:8000/infer" \
  -F "image=@/path/to/image.jpg" \
  -F "prompt=Describe the image in one sentence" \
  -F "max_new_tokens=128" \
  -F "temperature=0.0" \
  -F "repetition_penalty=1.1"
```

4. Call the OpenAI-compatible API:

```bash
curl -s -X POST "http://localhost:8000/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "HuggingFaceTB/SmolVLM-256M-Instruct",
    "messages": [
      {
        "role": "user",
        "content": [
          {"type": "text", "text": "Describe this image in one sentence"},
          {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,<BASE64_IMAGE>"}}
        ]
      }
    ],
    "max_tokens": 128,
    "temperature": 0.0,
    "repetition_penalty": 1.1
  }'
```

## Endpoints

- `GET /health`
- `POST /infer`
  - form-data fields:
    - `image` (file, required)
    - `prompt` (text, required)
    - `max_new_tokens` (int, optional, default 256)
    - `temperature` (float, optional, default 0.0)
    - `repetition_penalty` (float, optional, default 1.0)
- `GET /v1/models`
- `GET /v1/models/{model_id}`
- `POST /v1/chat/completions`
  - OpenAI-style schema
  - currently supports non-streaming responses (`stream=false`)
  - image input must be `image_url` with a base64 data URL (`data:image/...;base64,...`)

## Notes

- First request downloads model weights from Hugging Face.
- For GPU, ensure CUDA is installed and `torch.cuda.is_available()` returns true.
- You can override `MODEL_ID` to another SmolVLM variant.
- To prefer a local checkpoint, set `LOCAL_MODEL_PATH` to a directory containing the model and processor files. If it is missing or invalid, the server falls back to `MODEL_ID` from Hugging Face.
- If you hit image size errors, set `MAX_IMAGE_SIDE` (default `256`) to downscale inputs before preprocessing.
- The server also clamps processor `resolution_max_side` to `max_image_size` at startup to avoid transformer config errors.
