# Task 4: Streaming Chat UI (wraps the RAG pipeline)

Full-stack app: **Next.js** frontend + **FastAPI** backend.

## Features
- **Token-by-token streaming** answers (Server-Sent Events from FastAPI, read with `fetch` in Next.js).
- **Chat history and session management:** several chats in the sidebar, each with its own saved history (browser keeps the chat list, the backend keeps messages in `sessions.json`). Create, switch and delete chats.
- The last 10 messages are sent to the model, so follow-up questions work.
- **Optional RAG:** upload PDFs/TXT and answers come from them with source page citations. Without documents it works as a normal chat.

## API
- `POST /api/chat/stream` `{ session_id, message, provider }` → SSE events: `token`, `sources`, `done`, `error`
- `GET /api/sessions/{id}`, `DELETE /api/sessions/{id}`
- `POST /api/upload`, `GET /api/status`, `DELETE /api/index`

Try it with `backend/sample_docs/sample_rag_notes.pdf`.

## Run it (two terminals)

Needs Python 3.10–3.12 and Node.js 18+.

**1. Backend (FastAPI, port 8000)**
```bash
cd backend
python -m venv venv
venv\Scripts\activate            # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env           # Mac/Linux: cp .env.example .env  -> then add your API key
uvicorn main:app --reload --port 8000
```

**2. Frontend (Next.js, port 3000)**
```bash
cd frontend
npm install
npm run dev
```
Open http://localhost:3000. Interactive API docs: http://localhost:8000/docs

If the page says it cannot reach the backend, check that terminal 1 is running and shows no errors.
