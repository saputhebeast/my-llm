# LLM Service

Production-grade LLM backend powered by **Ollama** + **Redis** session memory.

> Reusable backend for any project that needs LLM capabilities — chat, streaming, conversation memory, model management.

## Quick Start

```bash
# One-command setup
make install

# Start infrastructure (Ollama + Redis + auto–model pull)
make up

# Run locally with hot reload
make dev
```

API docs: **http://localhost:3001/docs**

## API

### Chat

```bash
# Simple chat
curl -X POST http://localhost:3001/api/chat \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-secret" \
  -d '{"message": "Hello!"}'

# Chat with session memory
curl -X POST http://localhost:3001/api/chat \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-secret" \
  -d '{"message": "My name is Sapumal", "session_id": "conv-1"}'

# Streaming (SSE)
curl -N -X POST http://localhost:3001/api/chat/stream \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-secret" \
  -d '{"message": "Tell me a story", "session_id": "conv-1"}'
```

### Sessions

```bash
curl http://localhost:3001/api/sessions                  # List
curl http://localhost:3001/api/sessions/conv-1            # Get
curl -X DELETE http://localhost:3001/api/sessions/conv-1  # Delete
```

### Models

```bash
curl http://localhost:3001/api/models                     # List
curl -X POST http://localhost:3001/api/models/pull \
  -H "Content-Type: application/json" \
  -d '{"name": "llama3.2"}'                              # Pull
```

### Health

```bash
curl http://localhost:3001/health
```

## Architecture

```
Client → FastAPI → LLM Service → Ollama Provider → Ollama
                       ↕
                 Session Service → Redis
```

**Design patterns**: Strategy (providers), Repository (sessions), Dependency Injection (FastAPI), Middleware (auth, logging, errors).

## Auth

Set `API_KEY` in `.env` to enable. Without a valid `X-API-Key` header:
- Requests are **rate limited** (default: 10/min)
- Repeated violations → **IP permanently blocked**

Leave `API_KEY` empty to disable auth entirely.

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_DEFAULT_MODEL` | `llama3.2` | Default model |
| `OLLAMA_TIMEOUT` | `120` | Request timeout (seconds) |
| `OLLAMA_MAX_RETRIES` | `3` | Retry count on failure |
| `REDIS_URL` | `redis://localhost:6379` | Redis connection |
| `SESSION_TTL` | `3600` | Session expiry (seconds) |
| `MAX_SESSION_MESSAGES` | `50` | Sliding window size |
| `API_KEY` | _(empty)_ | API key (empty = disabled) |
| `RATE_LIMIT_RPM` | `10` | Unauthenticated req/min |
| `PORT` | `3001` | Server port |
| `ENVIRONMENT` | `development` | `development` or `production` |

## Development

```bash
make install    # Setup venv + deps
make dev        # Run with hot reload
make test       # Run tests
make lint       # Ruff + mypy
make format     # Auto-format
make up         # Podman compose up
make down       # Podman compose down
make clean      # Remove caches
```

## Project Structure

```
app/
├── main.py              # FastAPI app factory
├── config.py            # Settings (pydantic-settings)
├── dependencies.py      # Dependency injection
├── models/              # Pydantic schemas
├── routers/             # API endpoints
├── services/            # Business logic
├── providers/           # LLM provider abstraction
└── middleware/           # Auth, logging, error handling
tests/                   # pytest suite
```
