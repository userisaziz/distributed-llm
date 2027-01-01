import asyncio
import json
import os
import sqlite3
import time
import uuid
from contextlib import asynccontextmanager, contextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import StreamingResponse

DB_PATH = os.getenv("JOB_DB_PATH", "/data/jobs.sqlite3")
LLAMA_URL = os.getenv("LLAMA_SERVER_URL", "http://llama:8080").rstrip("/")
LLAMA_API_KEY = os.getenv("LLAMA_API_KEY", "")
BACKEND_TOKEN = os.getenv("BACKEND_TOKEN", "")
MAX_ACTIVE = max(1, int(os.getenv("MAX_ACTIVE_JOBS", "2")))
TASKS: dict[str, asyncio.Task] = {}


@contextmanager
def db():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
    with db() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY, status TEXT NOT NULL, created REAL NOT NULL,
            updated REAL NOT NULL, error TEXT, model TEXT
        )""")
        conn.execute("""CREATE TABLE IF NOT EXISTS events (
            job_id TEXT NOT NULL, seq INTEGER NOT NULL, payload TEXT NOT NULL,
            created REAL NOT NULL, PRIMARY KEY(job_id, seq)
        )""")
        # A process restart cannot safely resume an in-flight llama.cpp request.
        conn.execute("UPDATE jobs SET status='interrupted', error='gateway restarted during generation', updated=? WHERE status='running'", (time.time(),))


def require_auth(authorization: str | None):
    if BACKEND_TOKEN and authorization != "Bearer " + BACKEND_TOKEN:
        raise HTTPException(status_code=401, detail="unauthorized")


def event_write(job_id: str, payload: dict[str, Any]):
    with db() as conn:
        row = conn.execute("SELECT COALESCE(MAX(seq),0)+1 AS n FROM events WHERE job_id=?", (job_id,)).fetchone()
        seq = int(row["n"])
        conn.execute("INSERT INTO events(job_id,seq,payload,created) VALUES(?,?,?,?)",
                     (job_id, seq, json.dumps(payload, separators=(",", ":")), time.time()))
        conn.execute("UPDATE jobs SET updated=? WHERE id=?", (time.time(), job_id))
    return seq


def job_update(job_id: str, status: str, error: str | None = None):
    with db() as conn:
        conn.execute("UPDATE jobs SET status=?,error=?,updated=? WHERE id=?",
                     (status, error, time.time(), job_id))


async def generate(job_id: str, body: dict[str, Any]):
    headers = {"content-type": "application/json"}
    if LLAMA_API_KEY:
        headers["authorization"] = "Bearer " + LLAMA_API_KEY
    request_body = dict(body)
    request_body["stream"] = True
    request_body.setdefault("model", os.getenv("MODEL_ALIAS", "Qwen3-4B"))
    request_body.setdefault("max_tokens", 128)
    request_body.setdefault("temperature", 0)
    try:
        timeout = httpx.Timeout(connect=15, read=None, write=30, pool=15)
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream("POST", LLAMA_URL + "/v1/chat/completions",
                                    headers=headers, json=request_body) as response:
                if response.status_code >= 400:
                    detail = (await response.aread()).decode("utf-8", "replace")[:2000]
                    raise RuntimeError(f"llama.cpp returned HTTP {response.status_code}: {detail}")
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if not raw:
                        continue
                    if raw == "[DONE]":
                        break
                    try:
                        chunk = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    choice = (chunk.get("choices") or [{}])[0]
                    delta = choice.get("delta") or {}
                    content = delta.get("content")
                    if content:
                        event_write(job_id, {"type": "delta", "content": content})
                    if choice.get("finish_reason"):
                        event_write(job_id, {"type": "finish", "reason": choice["finish_reason"]})
        job_update(job_id, "completed")
        event_write(job_id, {"type": "done"})
    except asyncio.CancelledError:
        job_update(job_id, "interrupted", "gateway task was cancelled")
        event_write(job_id, {"type": "error", "message": "generation interrupted"})
        raise
    except Exception as exc:
        message = str(exc)[:2000]
        job_update(job_id, "failed", message)
        event_write(job_id, {"type": "error", "message": message})
    finally:
        TASKS.pop(job_id, None)


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield
    # Do not cancel generation tasks on ordinary request disconnects. The process
    # manager owns shutdown; jobs are marked interrupted on the next startup.
    for task in list(TASKS.values()):
        task.cancel()


app = FastAPI(title="Qwen Native Inference Gateway", version="1.0.0", lifespan=lifespan)


@app.get("/health")
async def health():
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            r = await client.get(LLAMA_URL + "/health")
        llama_ok = r.is_success
    except Exception:
        llama_ok = False
    return {"ok": llama_ok, "engine": "llama.cpp", "llamaServer": llama_ok,
            "activeJobs": sum(not t.done() for t in TASKS.values()), "maxActiveJobs": MAX_ACTIVE}


@app.post("/v1/chat/jobs", status_code=202)
async def create_job(body: dict[str, Any], authorization: str | None = Header(default=None)):
    require_auth(authorization)
    if not body.get("messages") and not body.get("prompt"):
        raise HTTPException(status_code=400, detail="messages or prompt is required")
    if sum(not task.done() for task in TASKS.values()) >= MAX_ACTIVE:
        raise HTTPException(status_code=429, detail="inference queue is full")
    job_id = uuid.uuid4().hex
    now = time.time()
    model = str(body.get("model") or os.getenv("MODEL_ALIAS", "Qwen3-4B"))
    with db() as conn:
        conn.execute("INSERT INTO jobs(id,status,created,updated,model) VALUES(?,?,?,?,?)",
                     (job_id, "running", now, now, model))
    task = asyncio.create_task(generate(job_id, body))
    TASKS[job_id] = task
    return {"id": job_id, "status": "running", "events": f"/v1/chat/jobs/{job_id}/events"}


@app.get("/v1/chat/jobs/{job_id}")
async def get_job(job_id: str, authorization: str | None = Header(default=None)):
    require_auth(authorization)
    with db() as conn:
        row = conn.execute("SELECT id,status,created,updated,error,model FROM jobs WHERE id=?", (job_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="job not found")
    return dict(row)


@app.get("/v1/chat/jobs/{job_id}/events")
async def get_events(job_id: str, after: int = Query(default=0, ge=0),
                     authorization: str | None = Header(default=None)):
    require_auth(authorization)
    with db() as conn:
        exists = conn.execute("SELECT 1 FROM jobs WHERE id=?", (job_id,)).fetchone()
    if not exists:
        raise HTTPException(status_code=404, detail="job not found")

    async def stream():
        cursor = after
        idle = 0
        while True:
            with db() as conn:
                rows = conn.execute("SELECT seq,payload FROM events WHERE job_id=? AND seq>? ORDER BY seq LIMIT 100",
                                    (job_id, cursor)).fetchall()
                status = conn.execute("SELECT status FROM jobs WHERE id=?", (job_id,)).fetchone()
            if rows:
                idle = 0
                for row in rows:
                    cursor = int(row["seq"])
                    yield f"id: {cursor}\ndata: {row['payload']}\n\n"
                    if json.loads(row["payload"]).get("type") in ("done", "error"):
                        return
                continue
            if status and status["status"] in ("completed", "failed", "interrupted"):
                return
            idle += 1
            if idle % 10 == 0:
                yield ": keepalive\n\n"
            await asyncio.sleep(0.5)

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"cache-control": "no-cache, no-transform", "x-accel-buffering": "no"})
