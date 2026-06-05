# 🎬 Subtitler

A self-hosted, browser-first tool that lets you upload a video, generate subtitles via speech-to-text, and choose how those subtitles are applied — as a standalone `.srt` file, embedded subtitle tracks, or burned into the video.

## Architecture

```
┌──────────────┐     ┌─────────────────────┐
│   Browser    │────▶│   Nginx Proxy       │
│  (Vue 3 +    │     │   :80, :443         │
│   FFmpeg.wasm)│    │                     │
│              │────▶│   API (FastAPI)     │
└──────────────┘     │   :8088 (direct)    │
                     │                     │
                     │  Whisper + FFmpeg   │
                     └─────────────────────┘
```

## Quick Start

### Prerequisites
- Docker & Docker Compose
- (Optional) NVIDIA GPU for faster Whisper transcription

### 1. Clone & Configure

```bash
cd subtitler
cp .env.tpl .env
```

### 2. Run with Docker Compose

```bash
docker compose up --build -d
```

Services:
| Service | URL |
|---------|-----|
| Frontend | http://localhost:9001 |
| API (direct) | http://localhost:8188 |
| Nginx (proxy) | http://localhost:80 |

### 3. Use the App

1. Open http://localhost:9001
2. Drag & drop a video or click to browse
3. Select language and output format (SRT / Embed / Burn)
4. Click "Start Transcription"
5. Watch progress in real-time via WebSocket
6. Download your subtitles or processed video

### GPU Support

To enable NVIDIA GPU for Whisper transcription, add to `docker-compose.yml`:

```yaml
services:
  api:
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              capabilities: [gpu]
```

## Development

### Backend (API)

```bash
cd api
uv pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8080 --reload
```

### Frontend (App)

```bash
cd app
npm install
npm run dev
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/upload` | Upload video for transcription |
| `GET` | `/tasks` | List all active tasks |
| `GET` | `/tasks/{id}` | Get task status |
| `GET` | `/languages` | List supported languages |
| `WS` | `/ws/{id}` | WebSocket for real-time progress |
| `GET` | `/output/{id}/{file}` | Download generated file |
| `DELETE` | `/tasks/{id}` | Delete a task |

## Supported Languages

English, French, Spanish, Chinese, German, Italian, Portuguese, Japanese, Korean, Russian, Arabic, Hindi

## License

MIT
