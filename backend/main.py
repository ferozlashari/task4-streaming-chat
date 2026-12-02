"""FastAPI server: streaming chat (SSE) with server-side session history + optional RAG.
Run: uvicorn main:app --reload --port 8000"""
import json
import os
from pathlib import Path
from typing import List, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

import rag

app = FastAPI(title="Streaming Chat API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---- session state: {session_id: [{role, content, sources}]}, saved to disk so a restart keeps history ----
SESS_FILE = Path(__file__).parent / "sessions.json"
try:
    SESSIONS: dict = json.loads(SESS_FILE.read_text())
except Exception:
    SESSIONS = {}


def save_sessions():
    SESS_FILE.write_text(json.dumps(SESSIONS))


GENERAL_SYSTEM = "You are a helpful, concise assistant. Tell the user they can upload documents to chat about them."
RAG_SYSTEM = """You answer questions using ONLY the document context below and the conversation so far.
If the answer is not in the context, reply exactly: "{not_found}"

Context:
{context}"""


def sse(obj) -> str:
    return f"data: {json.dumps(obj)}\n\n"


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=8, max_length=64)
    message: str = Field(min_length=1)
    provider: Literal["gemini", "openai"] = "gemini"


@app.get("/api/status")
def status():
    meta = rag.get_meta()
    return {"indexed": bool(meta), **meta}


@app.post("/api/upload")
def upload(files: List[UploadFile] = File(...), provider: Literal["gemini", "openai"] = Form("gemini")):
    rag.reset_uploads()
    for f in files:
        name = Path(f.filename or "").name
        if Path(name).suffix.lower() not in rag.ALLOWED_EXT:
            raise HTTPException(400, f"{name or 'file'}: only .pdf and .txt are supported")
        (rag.UPLOAD_DIR / name).write_bytes(f.file.read())
    try:
        meta = rag.ingest_folder(rag.UPLOAD_DIR, provider)
    except Exception as e:
        raise HTTPException(400, f"Indexing failed: {e}")
    return {"indexed": True, **meta}


@app.delete("/api/index")
def delete_index():
    rag.clear_index()
    return {"indexed": False}


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str):
    return {"messages": SESSIONS.get(session_id, [])}


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str):
    SESSIONS.pop(session_id, None)
    save_sessions()
    return {"deleted": True}


@app.post("/api/chat/stream")
def chat_stream(req: ChatRequest):
    history = SESSIONS.setdefault(req.session_id, [])

    def generate():
        try:
            sources: List[str] = []
            if rag.get_meta():
                docs = rag.retrieve(req.message, k=4)
                sources = list(dict.fromkeys(rag.citation(d) for d in docs))
                system = RAG_SYSTEM.format(context=rag.build_context(docs), not_found=rag.NOT_FOUND)
            else:
                system = GENERAL_SYSTEM

            msgs = [SystemMessage(content=system)]
            for m in history[-10:]:                         # last 10 messages as conversation memory
                msgs.append(HumanMessage(content=m["content"]) if m["role"] == "user"
                            else AIMessage(content=m["content"]))
            msgs.append(HumanMessage(content=req.message))

            parts: List[str] = []
            for chunk in rag.get_llm(req.provider).stream(msgs):
                t = rag.text_of(chunk)
                if t:
                    parts.append(t)
                    yield sse({"type": "token", "text": t})

            answer = "".join(parts)
            if answer.strip().startswith(rag.NOT_FOUND):
                sources = []
            if sources:
                yield sse({"type": "sources", "sources": sources})
            history.extend([{"role": "user", "content": req.message},
                            {"role": "assistant", "content": answer, "sources": sources}])
            save_sessions()
            yield sse({"type": "done"})
        except Exception as e:
            yield sse({"type": "error", "text": str(e)})

    return StreamingResponse(generate(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
