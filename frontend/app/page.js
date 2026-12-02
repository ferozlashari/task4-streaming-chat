"use client";
import { useEffect, useRef, useState } from "react";
import { API } from "../lib/api";
import { streamSSE } from "../lib/sse";

const KEY = "chat_sessions";
const newSession = () => ({ id: crypto.randomUUID(), title: "New chat" });

export default function Home() {
  const [sessions, setSessions] = useState([]);
  const [active, setActive] = useState(null);
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [provider, setProvider] = useState("gemini");
  const [status, setStatus] = useState(null);
  const [files, setFiles] = useState([]);
  const [error, setError] = useState("");
  const endRef = useRef(null);

  const refreshStatus = () =>
    fetch(`${API}/api/status`).then((r) => r.json()).then(setStatus)
      .catch(() => setError("Cannot reach the backend. Is it running on port 8000?"));

  // restore session list from the browser
  useEffect(() => {
    let list = [];
    try { list = JSON.parse(localStorage.getItem(KEY) || "[]"); } catch {}
    if (!list.length) list = [newSession()];
    setSessions(list); setActive(list[0].id); refreshStatus();
  }, []);
  useEffect(() => { if (sessions.length) localStorage.setItem(KEY, JSON.stringify(sessions)); }, [sessions]);

  // load history of the active session from the backend
  useEffect(() => {
    if (!active) return;
    fetch(`${API}/api/sessions/${active}`).then((r) => r.json())
      .then((d) => setMessages(d.messages || [])).catch(() => setMessages([]));
  }, [active]);
  useEffect(() => { endRef.current?.scrollIntoView({ behavior: "smooth" }); }, [messages]);

  function addSession() {
    const s = newSession();
    setSessions((l) => [s, ...l]); setActive(s.id); setMessages([]);
  }
  async function removeSession(id) {
    await fetch(`${API}/api/sessions/${id}`, { method: "DELETE" }).catch(() => {});
    const rest = sessions.filter((s) => s.id !== id);
    if (!rest.length) { const s = newSession(); setSessions([s]); setActive(s.id); setMessages([]); return; }
    setSessions(rest);
    if (id === active) setActive(rest[0].id);
  }

  async function send(e) {
    e.preventDefault();
    const text = input.trim();
    if (!text || busy) return;
    setInput(""); setBusy(true); setError("");
    setSessions((l) => l.map((s) => (s.id === active && s.title === "New chat" ? { ...s, title: text.slice(0, 30) } : s)));
    setMessages((m) => [...m, { role: "user", content: text }, { role: "assistant", content: "", sources: [] }]);
    const updateLast = (fn) => setMessages((m) => { const c = [...m]; c[c.length - 1] = fn(c[c.length - 1]); return c; });
    try {
      await streamSSE(`${API}/api/chat/stream`, { session_id: active, message: text, provider }, (ev) => {
        if (ev.type === "token") updateLast((l) => ({ ...l, content: l.content + ev.text }));
        else if (ev.type === "sources") updateLast((l) => ({ ...l, sources: ev.sources }));
        else if (ev.type === "error") setError(ev.text);
      });
    } catch (err) { setError(err.message); } finally { setBusy(false); }
  }

  async function upload() {
    setError("");
    try {
      const fd = new FormData();
      files.forEach((f) => fd.append("files", f)); fd.append("provider", provider);
      const res = await fetch(`${API}/api/upload`, { method: "POST", body: fd });
      const body = await res.json();
      if (!res.ok) throw new Error(body.detail || "Upload failed");
      setStatus(body); setFiles([]);
    } catch (e) { setError(e.message); }
  }

  return (
    <div className="wrap" style={{ maxWidth: 1200 }}>
      <h1>Streaming Document Chat</h1>
      <p className="sub">Chat with real-time streaming. Upload documents and answers will cite their sources.</p>
      <div className="layout">
        <div>
          <div className="card">
            <div className="row" style={{ justifyContent: "space-between", marginBottom: 8 }}>
              <h2 style={{ margin: 0 }}>Chats</h2>
              <button onClick={addSession} disabled={busy}>+ New</button>
            </div>
            {sessions.map((s) => (
              <div key={s.id} className={`item ${s.id === active ? "active" : ""}`}
                onClick={() => !busy && setActive(s.id)}>
                <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{s.title}</span>
                <span className="muted" onClick={(ev) => { ev.stopPropagation(); if (!busy) removeSession(s.id); }}>✕</span>
              </div>
            ))}
          </div>
          <div className="card">
            <h2>Documents</h2>
            <select value={provider} onChange={(e) => setProvider(e.target.value)} style={{ marginBottom: 8 }}>
              <option value="gemini">Gemini</option><option value="openai">OpenAI</option>
            </select>
            <input type="file" multiple accept=".pdf,.txt" onChange={(e) => setFiles([...e.target.files])} />
            <button style={{ marginTop: 8 }} onClick={upload} disabled={!files.length}>Build index</button>
            <p className="muted" style={{ marginBottom: 0 }}>
              {status?.indexed ? `✓ ${status.files.join(", ")} (${status.chunks} chunks)` : "No documents: general chat mode"}
            </p>
          </div>
        </div>
        <div className="card">
          <div className="chatbox">
            {!messages.length && <p className="muted">Say hello, or ask about your documents.</p>}
            {messages.map((m, i) => (
              <div key={i}>
                <div className={`msg ${m.role === "user" ? "user" : "bot"}`}>{m.content || (busy ? "…" : "")}</div>
                {m.sources?.length > 0 && <div>{m.sources.map((s) => <span className="chip" key={s}>📄 {s}</span>)}</div>}
              </div>
            ))}
            <div ref={endRef} />
          </div>
          {error && <p className="err">{error}</p>}
          <form onSubmit={send} className="row" style={{ marginTop: 8 }}>
            <input style={{ flex: 1 }} value={input} onChange={(e) => setInput(e.target.value)} placeholder="Type a message..." />
            <button className="primary" disabled={busy || !input.trim()}>{busy ? "Streaming..." : "Send"}</button>
          </form>
        </div>
      </div>
    </div>
  );
}
