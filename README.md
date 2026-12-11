# Venom

Venom is a local multimodal agent prototype. Water UI (`frontend/water-ui`) captures camera and microphone streams in the browser over WebSocket or WebRTC, while the backend handles speech recognition, vision, memory, and LLM interaction. External hardware connects over a shared WebSocket protocol (`venom-device/1`).

By default, Venom runs in a browser with DeepSeek and DashScope API keys and stores memory locally without a database.

## Quick start

**Prerequisites:** Windows 10/11, Linux, or macOS; [uv](https://docs.astral.sh/uv/); Chrome or Edge (camera + microphone); and two API keys:

- `DEEPSEEK_API_KEY` (required) — LLM calls via [DeepSeek](https://platform.deepseek.com)
- `DASHSCOPE_API_KEY` — speech recognition, speech synthesis, and memory embeddings via [Alibaba Cloud Model Studio (Bailian)](https://bailian.console.aliyun.com/) (Water UI is voice-driven; without it, camera capture still runs, speech input/playback and vector search are disabled, and text input is only accepted via client `asr_result` messages)

```sh
# 1. Install dependencies (Python 3.11 or 3.12)
uv python install 3.12
uv sync --python 3.12

# 2. Configure environment (PowerShell: Copy-Item .env.example .env)
cp .env.example .env
# Edit .env and fill in DEEPSEEK_API_KEY and DASHSCOPE_API_KEY

# 3. (Optional) Inspect resolved config locally
# Makes no network calls and redacts API keys / embedded URI passwords
# (first run creates ~/.venom/memory_namespace if absent)
uv run --no-sync --python 3.12 python -m config

# 4. Start the backend (Windows: .\venom.cmd)
./venom
```

Open `https://localhost:8765` (or the LAN URL printed in the terminal from a phone), accept the self-signed certificate warning, click the **Start Agent** control (UI labels are in Chinese), and allow camera/microphone access. Address the agent as **Xiao Ou**, or hold the push-to-talk control in noisy environments. Press `Ctrl+C` to stop.

## Configuration

`.env` holds credentials and deployment overrides (see [`.env.example`](.env.example)); behavior defaults live in [`config/default.yaml`](config/default.yaml).

| Area | Default | Key overrides |
| --- | --- | --- |
| Port | `8765` | `WATER_UI_PORT` |
| LLM | DeepSeek `deepseek-flash` | `DEEPSEEK_MODEL`, `BRAIN_VL_MODEL`, `MEMORY_MODEL`, `VISUAL_MODEL`, `DEEPSEEK_BASE_URL` (interaction needs a vision-capable model) |
| ASR | DashScope `qwen3-asr-flash-realtime` | Optional `doubao-realtime` adapter auto-selected when its credentials are set in `.env`; force with `ASR_PROVIDER=qwen-realtime\|doubao-realtime` (see [`.env.example`](.env.example) and [`config/default.yaml`](config/default.yaml)) |
| TTS | DashScope `qwen3-tts-flash-realtime` | Optional user-provided local HTTP/WS endpoint via `TTS_PROVIDER=cosyvoice-local` and `COSYVOICE_BASE_URL` (`control.tts.voice_mode`, default `audio_stream`): `POST /inference_tts` or `POST /inference_tts_stream` (form field `tts_text`), or WS `/inference_tts_text_stream` (`start` → `ready` → `text` → `end`, streaming binary PCM until `done`, or `cancel` on interrupt), returning raw 24 kHz mono s16le PCM. Incompatible with default upstream server routes; see [`providers/audio/cosyvoice_local.py`](providers/audio/cosyvoice_local.py). Server, weights, and any reference audio are supplied separately under their own terms |
| Embeddings | DashScope `qwen3.7-text-embedding-flash` (1024d) | Self-hosted: set `memory.embedding.provider: openai-compatible` with `EMBEDDING_BASE_URL` and `EMBEDDING_API_KEY` (do not mix vectors from different models) |
| Memory | Local files in `data/memory/<namespace>/` | `MEMORY_ROOT`; namespace is auto-saved in `~/.venom/memory_namespace` (override via `.env.local` `MEMORY_NAMESPACE`, ignored in shared `.env`). Optional DBs: `MILVUS_URI` (session/object memory), `MONGODB_URI` (frames) |
| Floor plan | Demo map in `main_agent/brain/maps/` | Used only for SLAM robots; set `VENOM_MAP_DIR` (see [`config/map_assets.py`](config/map_assets.py) for `map.json` schema) or `VENOM_MAP_ENABLED=0` |

## Embodiments and devices

Select an embodiment with `VENOM_EMBODIMENT` (`browser` by default): `browser`, `wonderbot`, `robot`, `robot-mobile`, or a custom profile name. The repository includes reference adapters for `example` (hardware-free) and `wonderbot`; the humanoid robot adapter for `robot` / `robot-mobile` is **not** included in this repository (only protocol compatibility is kept).

For `wonderbot`, copy `devices/wonderbot/local.example.yaml` to `devices/wonderbot/local.yaml` and fill in your device parameters first. Start the backend with the matching `VENOM_EMBODIMENT` (and `VENOM_DEVICE_ID` if running multiple devices), then run the adapter in a second terminal:

```sh
# Hardware-free example adapter (start backend with VENOM_EMBODIMENT=example)
uv run --no-sync --python 3.12 python -m devices example --device-id example-01

# WonderBot reference adapter (start backend with VENOM_EMBODIMENT=wonderbot)
uv run --no-sync --python 3.12 python -m devices wonderbot --device-id car-01

# Custom Python adapter implementing devices/common/ contracts
uv run --no-sync --python 3.12 python -m devices custom \
  --adapter my_package.my_adapter:MyAdapter --profile my-robot --device-id my-robot-01
```

On the same host, adapters trust the backend's local certificate automatically; from another machine, pass `--backend` and `--ca-cert` (copying `backend/cert.pem` or using a trusted certificate). For non-Python clients, implement `venom-device/1` over two JSON WebSockets:

- **Control:** `wss://<backend>/ws/device/<device_id>` (`device_register` → `device_registered`, `tool_call` / `tool_cancel` / `tool_result`)
- **Media:** `wss://<backend>/ws` (`media_hello`, `media_packet`)

See [`devices/example/adapter.py`](devices/example/adapter.py), [`devices/common/client.py`](devices/common/client.py), and [`backend/protocol/device.py`](backend/protocol/device.py) for the exact payload structure.

## Optional components

### Face recognition (`FaceIdentity`)

Runs as a separate service using [InsightFace 1.0.1](https://pypi.org/project/insightface/1.0.1/) (locked dependencies support x86-64 Linux and Windows). When enabled, Venom sends selected JPEG frames to the configured FaceIdentity service, which processes them and stores its gallery in `face_db/` on the service host (`FACE_DB_DIR` overrides).

Add `FACE_IDENTITY_ENABLED=1` and `FACE_IDENTITY_PORT=19765` to `.env` (`run_server.py` defaults to port `9765` when unset, while the default `production` profile in `config/default.yaml` expects `19765`), then start the service in a separate terminal:

```sh
uv sync --python 3.12 --extra face-identity
uv run --no-sync --python 3.12 python model_services/FaceIdentity/run_server.py
```

- Warm up: open `http://127.0.0.1:19765/api/v1/health?warmup=true` (`buffalo_l` downloads on first use; for offline setup, extract the full `buffalo_l` `.onnx` model pack directly into `model_services/FaceIdentity/models/buffalo_l/`).
- Manage identities: open `http://127.0.0.1:19765/identity-admin`.
- Options: `INSIGHTFACE_PROVIDER=CUDAExecutionProvider` + `INSIGHTFACE_CTX_ID=0` (CUDA 11.8 / cuDNN 8); for a remote host, set `FACE_IDENTITY_HOST` on the service and update `face_identity.profiles` in `config/default.yaml` (`FACE_IDENTITY_PROFILE`); `FACE_ANNOTATION_FONT` for non-ASCII labels; on Linux, install the optional [InspireFace](https://github.com/HyperInspire/InspireFace#license) quality filter with `uv sync --python 3.12 --extra face-identity --extra face-quality` and set `IMAGE_QUALITY_ENABLED=true`, `IMAGE_QUALITY_BACKEND=inspireface`, and `INSPIREFACE_MODEL_PATH` to a local resource pack file.
- Terms: InsightFace pretrained weights are restricted to non-commercial research (see upstream terms linked on the PyPI package page); InspireFace resource packs are obtained separately under their own terms.

### Task brain (`pi`)

Venom uses its built-in task runner (`TaskBrainRunner`) by default. To switch to the optional [pi](https://github.com/earendil-works/pi) runner (MIT; requires Node.js ≥ 22.19 and Git), build the commit pinned in [`PI_VERSION`](main_agent/brain/task/pi_agent/PI_VERSION), set `TASK_AGENT=pi` in `.env`, and restart the backend:

```sh
uv run --no-sync --python 3.12 python main_agent/brain/task/pi_agent/setup_pi.py
```

The setup script checks out the pinned revision into `main_agent/brain/task/pi_agent/pi/` (gitignored), updates `cross-spawn=7.1.0` in the `coding-agent` and `mcp` workspace manifests, and runs `npm install --ignore-scripts` followed by `npm run build`. By default it inherits DeepSeek settings (`PI_MODEL`, `PI_BASE_URL`, `PI_API_KEY`, `PI_NODE` override). When the effective model is not `deepseek-flash`, both `PI_CONTEXT_WINDOW` and `PI_MAX_TOKENS` must also be set to positive integers.

## Layout

```text
frontend/water-ui/            Browser client (media capture, playback, UI)
backend/                      HTTP, WebSocket, WebRTC, and device protocol
main_agent/                   Perception, runtime, prompts, memory, and demo map
devices/                      Reference adapters (common, example, wonderbot)
model_services/FaceIdentity/  Optional face recognition service
providers/                    DeepSeek, ASR, TTS, embedding, and vision clients
config/                       Default YAML and config diagnostics (`python -m config`)
scripts/                      UI icon generation and memory DB migration
```

## Development checks

```sh
uv lock --check
uv run --no-sync --python 3.12 python -m config
```

After editing `frontend/water-ui/js/` or `frontend/water-ui/css/`, rebuild the bundled assets (`dist/app.bundle.js` and `dist/app.bundle.css`; requires Node.js and npm):

```sh
npm --prefix frontend/water-ui ci
npm --prefix frontend/water-ui run build
```

## Acknowledgements

Thanks to the open-source ecosystem and optional integrations used by Venom, including [pi](https://github.com/earendil-works/pi), [InsightFace](https://pypi.org/project/insightface/1.0.1/), and [InspireFace](https://github.com/HyperInspire/InspireFace#license).


Released under the [Apache License 2.0](LICENSE). Optional tools, libraries, model weights, and cloud services are obtained or used separately under their own terms.

Copyright 2026 OPPO
