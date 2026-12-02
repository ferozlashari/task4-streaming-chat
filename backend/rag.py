"""
RAG core: load PDF/TXT -> recursive chunking -> embeddings -> ChromaDB -> retrieval with page citations.
"""
import json
import os
import shutil
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

BASE = Path(__file__).parent
PERSIST_DIR = str(BASE / "chroma_db")
UPLOAD_DIR = BASE / "uploads"
META_FILE = BASE / "index_meta.json"      # remembers which provider built the index
COLLECTION = "documents"
NOT_FOUND = "I could not find this in the provided documents."
ALLOWED_EXT = {".pdf", ".txt"}

QA_PROMPT = ChatPromptTemplate.from_template(
    """You are a careful assistant. Answer the question using ONLY the context below.
If the answer is not in the context, reply exactly: "{not_found}"
Do not use outside knowledge. Keep the answer clear and short.

Context:
{context}

Question: {question}

Answer:"""
)


class NoIndexError(Exception):
    pass


# ---------------- models ----------------
def get_embeddings(provider: str):
    if provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        return GoogleGenerativeAIEmbeddings(model=os.getenv("GEMINI_EMBED_MODEL", "models/gemini-embedding-001"))
    from langchain_openai import OpenAIEmbeddings
    return OpenAIEmbeddings(model=os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small"))


def get_llm(provider: str):
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"), temperature=0)
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)


def text_of(msg) -> str:
    """Plain text of a LangChain message/chunk (content can be a string or a list of parts)."""
    c = getattr(msg, "content", msg)
    if isinstance(c, str):
        return c
    return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)


# ---------------- index metadata ----------------
def get_meta() -> dict:
    try:
        return json.loads(META_FILE.read_text())
    except Exception:
        return {}


def reset_uploads():
    shutil.rmtree(UPLOAD_DIR, ignore_errors=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def clear_index():
    try:
        import chromadb
        chromadb.PersistentClient(path=PERSIST_DIR).delete_collection(COLLECTION)
    except Exception:
        pass
    META_FILE.unlink(missing_ok=True)
    reset_uploads()


# ---------------- 1. load  2. chunk  3. embed + store ----------------
def load_documents(folder) -> List[Document]:
    files = sorted(f for f in Path(folder).rglob("*") if f.suffix.lower() in ALLOWED_EXT)
    if not files:
        raise FileNotFoundError("No .pdf or .txt files found")
    docs: List[Document] = []
    for f in files:
        loader = PyPDFLoader(str(f)) if f.suffix.lower() == ".pdf" else TextLoader(str(f), encoding="utf-8")
        for d in loader.load():
            d.metadata["source"] = f.name
            if "page" in d.metadata:                       # PyPDF pages start at 0
                d.metadata["page"] = int(d.metadata["page"]) + 1
            docs.append(d)
    return docs


def chunk_documents(docs, chunk_size=800, chunk_overlap=150) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, separators=["\n\n", "\n", ". ", " ", ""])
    return splitter.split_documents(docs)


def _store(provider: str) -> Chroma:
    return Chroma(collection_name=COLLECTION, embedding_function=get_embeddings(provider),
                  persist_directory=PERSIST_DIR)


def ingest_folder(folder, provider: str) -> dict:
    docs = load_documents(folder)
    chunks = chunk_documents(docs)
    store = _store(provider)
    store.reset_collection()
    store.add_documents(chunks)
    meta = {"provider": provider, "files": sorted({d.metadata["source"] for d in docs}),
            "pages": len(docs), "chunks": len(chunks)}
    META_FILE.write_text(json.dumps(meta))
    return meta


# ---------------- 4. retrieve + cite ----------------
def citation(doc: Document) -> str:
    page = doc.metadata.get("page")
    name = doc.metadata.get("source", "unknown")
    return f"{name}, page {page}" if page else name


def build_context(docs) -> str:
    return "\n\n".join(f"[{citation(d)}]\n{d.page_content}" for d in docs)


def retrieve(question: str, k: int = 4) -> List[Document]:
    meta = get_meta()
    if not meta:
        raise NoIndexError("No documents indexed yet. Upload a PDF or TXT file first.")
    return _store(meta["provider"]).similarity_search(question, k=k)


def answer_question(question: str):
    """Returns (answer, unique source citations). Uses the provider the index was built with."""
    docs = retrieve(question)
    chain = QA_PROMPT | get_llm(get_meta()["provider"]) | StrOutputParser()
    text = chain.invoke({"context": build_context(docs), "question": question, "not_found": NOT_FOUND}).strip()
    sources = [] if text.startswith(NOT_FOUND) else list(dict.fromkeys(citation(d) for d in docs))
    return text, sources
