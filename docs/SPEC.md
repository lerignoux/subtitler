# Subtitler — SPEC

> **Superseded.** This document describes the original three-container Vue 3 + `api/` design,
> which has been replaced by the single-container `subtitler/` package + `web/` UI described in
> [README.md](README.md). Kept for reference; do not implement from it.

> **Goal:** A self-hosted, browser-first tool that lets users upload a video, generate subtitles via speech-to-text, and choose how those subtitles are applied — as a standalone `.srt` file, as embedded subtitle tracks, or burned into the video.

---

## 1. Architecture Overview

```
┌─────────────────────┐         ┌──────────────────────────┐
│   Frontend (app/)   │         │   Backend (api/)          │
│  Vue 3 + Vite       │────────▶│  FastAPI + Whisper        │
│  FFmpeg.wasm        │  HTTP   │  WebSocket (status)       │
│  Subtitle burning   │  WSS    │  FFmpeg                   │
└─────────────────────┘         └──────────────────────────┘
                                    │
                                    ▼
                              ┌─────────────────┐
                              │  Nginx Reverse  │
                              │     Proxy       │
                              └─────────────────┘
```

- **`app/`** — Vue 3 + Vite frontend. FFmpeg.wasm handles the final burn/embed step entirely in-browser (no server round-trip needed).
- **`api/`** — Python FastAPI service. Handles video → MP3 extraction, Whisper transcription, subtitle file generation, and serves the resulting `.srt` (or optionally the final processed video) via HTTP.
- **`docker-compose.yml`** — Orchestrates `nginx`, `app`, and `api` containers on a shared network.

---

## 2. Directory Structure

```
subtitler/
├── SPEC.md                      # ← this file
├── docker-compose.yml           # Root orchestration
├── .env.tpl                     # Environment template
├── nginx/
│   ├── Dockerfile
│   └── nginx.conf
├── app/                         # Vue 3 frontend
│   ├── Dockerfile
│   ├── package.json
│   ├── vite.config.ts
│   ├── index.html
│   ├── src/
│   │   ├── App.vue
│   │   ├── main.ts
│   │   ├── components/
│   │   │   ├── VideoUploader.vue
│   │   │   ├── SubtitleOptions.vue
│   │   │   ├── TaskStatus.vue
│   │   │   ├── TaskResumePanel.vue
│   │   │   └── SubtitleEditor.vue
│   │   ├── composables/
│   │   │   ├── useFFmpeg.ts
│   │   │   ├── useWebSocket.ts
│   │   │   ├── useTasks.ts       # localStorage persistence
│   │   │   └── useApi.ts
│   │   └── types.ts
│   └── public/
│       └── favicon.ico
└── api/                         # Python FastAPI backend
    ├── Dockerfile
    ├── requirements.txt
    ├── main.py
    ├── tasks.py                  # Task store + WebSocket management
    └── output/                   # Volume mount: generated files
```

---

## 3. API Specification (`api/`)

### 3.1 Stack
- **Python 3.12+**
- **FastAPI** + **Uvicorn** (ASGI)
- **OpenAI Whisper** (for speech-to-text)
- **FFmpeg** (for audio extraction: video → MP3)
- **WebSocket** (for real-time task status)

### 3.2 Endpoints

#### `POST /upload`
Upload a video file. Server extracts audio (MP3, 44.1 kHz mono) and starts transcription asynchronously.

**Request:**
```
multipart/form-data:
  file: <video file>
  language: <ISO 639-1 code, e.g. "en", "fr", "es">
  format: <srt | embed | burn>
```

**Response (202 Accepted):**
```json
{
  "task_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "processing",
  "message": "Transcription started"
}
```

#### `GET /tasks/{task_id}`
Check task status (for non-WebSocket clients).

**Response (200 OK):**
```json
{
  "task_id": "...",
  "status": "completed",        // queued | processing | completed | failed
  "progress": 75,               // 0-100
  "message": "Transcribing audio..."
}
```

**Response (200 OK, completed):**
```json
{
  "task_id": "...",
  "status": "completed",
  "file_url": "/output/550e8400-.../subtitles.srt"   // or final video
}
```

#### `GET /output/{task_id}`
Download the generated file (`.srt` or processed video).

**Response:** File download with appropriate `Content-Type` (`text/plain` for `.srt`, `video/mp4` for video).

#### `WS /ws/{task_id}`
WebSocket connection for real-time status updates.

**Client → Server:** No messages required; client simply connects.

**Server → Client (JSON messages):**
```json
{"status": "processing", "message": "Extracting audio from video...", "progress": 10}
{"status": "processing", "message": "Running Whisper transcription...", "progress": 40}
{"status": "processing", "message": "Generating SRT file...", "progress": 75}
{"status": "completed", "message": "Done!", "file_url": "/output/.../subtitles.srt"}
```

### 3.3 Task Lifecycle

```
1. Client calls POST /upload with video + language + format
2. Server:
   a. Saves video to temp directory (named by task_id)
   b. Runs `ffmpeg -i video.mp4 -vn -ar 44100 -ac 1 -b:a 192k audio.mp3`
   c. Starts async Whisper transcription in background
   d. Returns task_id immediately
3. Client connects to WS /ws/{task_id} to receive progress updates
4. On completion, client can:
   a. Download raw .srt via GET /output/{task_id}
   b. Optionally request embed/burn (if format was set to embed or burn)
5. Task data persisted in memory; files cleaned up after 24h
```

### 3.4 Task Store
A simple in-memory dictionary (`dict[str, TaskInfo]`) — sufficient for single-user/self-hosted deployments. For production, swap in Redis.

```python
@dataclass
class TaskInfo:
    task_id: str
    status: str          # "queued" | "processing" | "completed" | "failed"
    progress: int        # 0-100
    message: str
    file_path: str | None
    language: str
    format: str          # "srt" | "embed" | "burn"
    created_at: datetime
    video_path: str      # temp path to original video
```

---

## 4. Frontend Specification (`app/`)

### 4.1 Stack
- **Vue 3** + **Vite**
- **TypeScript**
- **FFmpeg.wasm** (`@ffmpeg/ffmpeg` + `@ffmpeg/util`) — for client-side subtitle burning/embedding
- **WebSockets** — for real-time backend status

### 4.2 Key Features

#### 4.2.1 Video Upload
- Drag-and-drop zone + file picker
- Accepts MP4, WebM, MOV, AVI
- Immediately shows file name and size

#### 4.2.2 Subtitle Options Panel
Displayed after video selection:
- **Language selector** — dropdown of supported languages (configurable via API)
- **Format selector** — three radio options:
  1. **SRT file only** — download the raw subtitle file
  2. **Embed subtitles** — backend embeds SRT as a subtitle track in the video (requires server FFmpeg)
  3. **Burn subtitles** — backend burns subtitles into video frames (requires server FFmpeg)

> **Note:** Formats 2 and 3 are handled by the backend. Format 1 can optionally be burned *in-browser* using FFmpeg.wasm if the user prefers.

#### 4.2.3 Task Submission
On submit:
1. Send `POST /upload` with file + options
2. Receive `task_id`
3. Save task to **localStorage** (see §4.2.4)
4. Open **WebSocket** to `ws://api/ws/{task_id}`
5. Display progress bar + status messages

#### 4.2.4 Task Persistence (localStorage)
```typescript
interface StoredTask {
  taskId: string;
  fileName: string;
  fileSize: number;
  language: string;
  format: 'srt' | 'embed' | 'burn';
  submittedAt: number;    // timestamp
  status: 'queued' | 'processing' | 'completed' | 'failed';
  lastStatus: string;
  fileUrl: string | null;
}
```

- Tasks stored as JSON array in `localStorage` under key `subtitler_tasks`
- On page load, scan localStorage for active/in-progress tasks
- Auto-connect to WebSocket for any `queued` or `processing` tasks
- Show "Resume" badge next to completed tasks with download link
- Expired tasks (older than 24h) auto-removed on next load

#### 4.2.5 In-Browser SRT Burn (FFmpeg.wasm)
For users who chose "SRT file only" and then want to burn it:
- Download the `.srt` from the API
- Use FFmpeg.wasm in-browser to run:
  ```
  ffmpeg -i input.mp4 -vf subtitles=subtitle.srt output-burned.mp4
  ```
- Show preview video inline + download button
- No server round-trip needed

#### 4.2.6 UI Components
| Component | Purpose |
|---|---|
| `VideoUploader` | Drag-and-drop zone, file input, file info display |
| `SubtitleOptions` | Language + format selection form |
| `TaskStatus` | Progress bar, status messages, error display |
| `TaskResumePanel` | Lists saved tasks from localStorage with status |
| `SubtitleEditor` | (optional) Simple inline SRT viewer/editor for review |

---

## 5. Docker Configuration

### 5.1 Root `docker-compose.yml`

```yaml
services:
  api:
    container_name: subtitler-api
    build:
      context: ./api
    env_file:
      - .env
    environment:
      - HOST=http://localhost
    ports:
      - "8188:80"
    volumes:
      - ./api/output:/app/api/output
    restart: unless-stopped
    networks:
      - subtitler

  app:
    container_name: subtitler-app
    build:
      context: ./app
    depends_on:
      - api
    ports:
      - "9001:80"
    volumes:
      - ./app:/app
    restart: unless-stopped
    networks:
      - subtitler

  nginx:
    container_name: subtitler-nginx
    build:
      context: ./nginx
    depends_on:
      - api
      - app
    ports:
      - "80:80"
      - "443:443"
    restart: unless-stopped
    volumes:
      - ./nginx/nginx.conf:/etc/nginx/nginx.conf
      - ./certificates:/etc/nginx/certs:ro
    networks:
      - subtitler

networks:
  subtitler:
```

### 5.2 `api/Dockerfile`
Based on `lerignoux/base-ai-service` (same as family-ai TTS).

```dockerfile
FROM lerignoux/base-ai-service

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg

RUN mkdir -p /app/api/output
WORKDIR /app/api
COPY . /app/api

RUN uv pip install -r /app/api/requirements.txt

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "80"]
```

### 5.3 `api/requirements.txt`

```
aiofiles~=24.1
fastapi~=0.115
uvicorn[standard]~=0.30
openai-whisper==20250625
whisper-timestamped~=1.15
torch~=2.5
numpy~=1.22
python-multipart~=0.0
pydantic~=2.7
```

### 5.4 `app/Dockerfile`

```dockerfile
FROM node:lts-alpine3.19

RUN mkdir /app
COPY . /app

WORKDIR /app/app

RUN npm install
CMD ["npm", "run", "dev"]
```

### 5.5 `nginx/nginx.conf`

```nginx
events {
    worker_connections 1024;
}

http {
    # WebSocket upgrade support
    map $http_upgrade $connection_upgrade {
        default upgrade;
        ''      close;
    }

    upstream subtitler-app {
        server app:80;
    }

    upstream subtitler-api {
        server api:80;
    }

    server {
        listen 80;
        server_name localhost;

        # Frontend
        location / {
            proxy_pass http://subtitler-app;
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
        }

        # API
        location /api/ {
            proxy_pass http://subtitler-api/;
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
        }

        # WebSocket
        location /ws/ {
            proxy_pass http://subtitler-api;
            proxy_http_version 1.1;
            proxy_set_header Upgrade $http_upgrade;
            proxy_set_header Connection $connection_upgrade;
            proxy_set_header Host $host;
        }

        # Output files
        location /output/ {
            proxy_pass http://subtitler-api/;
            proxy_set_header Host $host;
            proxy_buffering off;
        }
    }
}
```

### 5.6 `.env.tpl`

```
HOST=http://localhost
```

---

## 6. CORS & Network Setup

The API must allow the frontend origin:

```python
origins = ["http://localhost", "http://localhost:80", "http://localhost:9001"]
if "HOST" in os.environ:
    origins.append(os.environ["HOST"])

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
```

WebSocket connections from the frontend will be proxied through Nginx to `api:80`.

---

## 7. Clarifying Questions

Before implementation, please confirm:

### Q1: GPU Support
The family-ai TTS/translate services use NVIDIA GPU. Should the subtitler `api` container also be allocated a GPU for Whisper transcription? This requires:
```yaml
deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia
          capabilities: [gpu]
```
**Recommendation:** Yes, for reasonable transcription speeds.

### Q2: Task Lifetime & Cleanup
How long should completed task files be retained?
- **Suggestion:** 24 hours (auto-clean on server), with frontend localStorage persisting the task reference indefinitely.

### Q3: Language Support
Which subtitle languages should be supported?
- **Suggestion:** Start with English, French, Spanish, Chinese (matching family-ai's Argos translate languages). Expandable.

### Q4: In-Browser vs Server Burn/Embed
Should the "embed" and "burn" options be:
- **(A)** Handled server-side (as in family-ai TTS) — single API call, result downloadable,
- **(B)** Handled client-side with FFmpeg.wasm — requires downloading the SRT first, then the user triggers the burn in-browser,
- **(C)** Both — server offers embed/burn, but the user can also do it in-browser for quick iterations.

**Recommendation:** (C) — flexibility without complexity. Server does heavy processing; FFmpeg.wasm handles the final user-facing burn.

### Q5: Base Image
Should we use `lerignoux/base-ai-service` (same as family-ai) or a lighter base? The base image is used by ollama, tts, and translate services.

### Q6: Single-Page vs Multi-Page
Should the frontend be a single-page app (all in one route), or should there be separate routes (e.g., `/` for upload, `/tasks` for resume panel)?

### Q7: Authentication
Is this a single-user self-hosted tool (no auth needed), or should we add basic API key auth for the backend endpoints?

---

## 8. Implementation Plan

### Phase 1 — API
1. Create `api/` directory with Dockerfile, requirements.txt, main.py
2. Implement `/upload` endpoint (video → MP3 extraction via FFmpeg)
3. Implement Whisper transcription with async background tasks
4. Implement WebSocket `/ws/{task_id}` for status streaming
5. Implement `/output/{task_id}` for file download
6. Test API in isolation (`docker compose up api`)

### Phase 2 — Frontend (basic)
1. Create `app/` directory with Vite + Vue 3 + TypeScript
2. Implement video upload (drag-and-drop + file picker)
3. Implement language/format selection
4. Implement API call (`POST /upload`) and WebSocket connection
5. Display progress bar and status

### Phase 3 — Frontend (advanced)
1. Implement localStorage task persistence
2. Implement resume panel for in-progress/completed tasks
3. Add FFmpeg.wasm integration for in-browser subtitle burning
4. Polish UI (CSS, responsive design)

### Phase 4 — Docker & Integration
1. Create `nginx/` with reverse proxy + WebSocket support
2. Create root `docker-compose.yml`
3. Create `.env.tpl`
4. End-to-end testing

---

## 9. File References (inspired by family-ai)

| This Project | family-ai Equivalent |
|---|---|
| `api/main.py` | `family-ai/tts/main.py` |
| `api/requirements.txt` | `family-ai/tts/requirements.txt` |
| `api/Dockerfile` | `family-ai/tts/Dockerfile` |
| `app/Dockerfile` | `family-ai/app/Dockerfile` |
| `docker-compose.yml` | `family-ai/docker-compose.yml` |
| `.env.tpl` | `family-ai/.env.tpl` |
| `nginx/nginx.conf` | `family-ai/nginx/nginx.conf` |
