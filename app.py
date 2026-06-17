"""
====================================================
  RAG Customer Support Chatbot — Flask Web App
====================================================
Drop this file in the same folder as your documents
(.pdf, .docx, .txt) and run:  python app.py
"""

import os, time, pickle, textwrap
from pathlib import Path
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
DOCS_FOLDER  = Path(__file__).parent          # same folder as app.py
CACHE_FILE   = DOCS_FOLDER / ".rag_index.pkl"
CHUNK_SIZE   = 400
OVERLAP      = 80
TOP_K        = 5
SUPPORTED    = {".pdf", ".docx", ".txt"}

# ── Global pipeline (lazy-loaded on first request) ────────────────────────────
pipeline = None
pipeline_status = {"state": "idle", "message": "Not initialised yet."}


# ══════════════════════════════════════════════════════════════════════════════
#  Document Loading
# ══════════════════════════════════════════════════════════════════════════════

def load_pdf(path):
    try:
        import pdfplumber
        parts = []
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    parts.append(t)
        return "\n".join(parts)
    except Exception:
        return ""

def load_docx(path):
    try:
        from docx import Document
        doc = Document(path)
        paras = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        paras.append(cell.text)
        return "\n".join(paras)
    except Exception:
        return ""

def load_txt(path):
    try:
        return Path(path).read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""

LOADERS = {".pdf": load_pdf, ".docx": load_docx, ".txt": load_txt}

def scan_documents():
    docs = []
    for ext, loader in LOADERS.items():
        for fp in sorted(DOCS_FOLDER.glob(f"*{ext}")):
            text = loader(str(fp))
            if text.strip():
                docs.append({"source": fp.name, "text": text})
    return docs

def get_doc_list():
    found = []
    for ext in SUPPORTED:
        for fp in sorted(DOCS_FOLDER.glob(f"*{ext}")):
            found.append(fp.name)
    return found


# ══════════════════════════════════════════════════════════════════════════════
#  Chunking
# ══════════════════════════════════════════════════════════════════════════════

def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        c = " ".join(words[start:end])
        if c.strip():
            chunks.append(c)
        if end == len(words):
            break
        start += chunk_size - overlap
    return chunks

def build_corpus(docs):
    all_chunks, all_sources = [], []
    for doc in docs:
        chunks = chunk_text(doc["text"])
        all_chunks.extend(chunks)
        all_sources.extend([doc["source"]] * len(chunks))
    return all_chunks, all_sources


# ══════════════════════════════════════════════════════════════════════════════
#  RAG Pipeline Class
# ══════════════════════════════════════════════════════════════════════════════

class RAGPipeline:
    def __init__(self):
        self.embedder  = None
        self.index     = None
        self.chunks    = []
        self.sources   = []
        self.generator = None

    # ── Embedding ─────────────────────────────────────────────────────────────
    def _load_embedder(self):
        from sentence_transformers import SentenceTransformer
        self.embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    def _encode(self, texts):
        return self.embedder.encode(
            texts, batch_size=64, show_progress_bar=False,
            convert_to_numpy=True, normalize_embeddings=True)

    # ── Index ──────────────────────────────────────────────────────────────────
    def _build_index(self, embeddings):
        import faiss, numpy as np
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings.astype(np.float32))

    def _save_cache(self, embeddings):
        with open(CACHE_FILE, "wb") as f:
            pickle.dump({
                "chunks": self.chunks, "sources": self.sources,
                "embeddings": embeddings
            }, f)

    def _load_cache(self):
        if not CACHE_FILE.exists():
            return False
        try:
            import faiss, numpy as np
            with open(CACHE_FILE, "rb") as f:
                data = pickle.load(f)
            self.chunks  = data["chunks"]
            self.sources = data["sources"]
            emb = data["embeddings"].astype(np.float32)
            self._build_index(emb)
            return True
        except Exception:
            return False

    # ── Generator ─────────────────────────────────────────────────────────────
    def _load_generator(self):
        from transformers import pipeline as hf_pipeline, \
                                  AutoTokenizer, AutoModelForSeq2SeqLM
        tok   = AutoTokenizer.from_pretrained("google/flan-t5-base")
        model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
        self.generator = hf_pipeline(
            "text2text-generation", model=model, tokenizer=tok,
            max_new_tokens=256, do_sample=False)

    # ── Full initialisation ───────────────────────────────────────────────────
    def initialise(self, force_reindex=False):
        global pipeline_status
        pipeline_status = {"state": "loading", "message": "Loading embedding model…"}
        self._load_embedder()

        if not force_reindex and self._load_cache():
            pipeline_status = {"state": "loading", "message": "Cache loaded. Loading answer model…"}
        else:
            pipeline_status = {"state": "loading", "message": "Scanning documents…"}
            docs = scan_documents()
            if not docs:
                pipeline_status = {"state": "error",
                                   "message": "No documents found. Place .pdf/.docx/.txt files in the app folder."}
                return False

            pipeline_status = {"state": "loading", "message": f"Embedding {len(docs)} document(s)…"}
            self.chunks, self.sources = build_corpus(docs)
            embeddings = self._encode(self.chunks)
            self._build_index(embeddings)
            self._save_cache(embeddings)

        pipeline_status = {"state": "loading", "message": "Loading answer generation model…"}
        self._load_generator()
        pipeline_status = {"state": "ready",
                           "message": f"Ready — {len(self.chunks)} chunks indexed from {len(set(self.sources))} document(s)."}
        return True

    # ── Query ─────────────────────────────────────────────────────────────────
    def query(self, question):
        import numpy as np
        q_emb = self._encode([question]).astype(np.float32)
        scores, idxs = self.index.search(q_emb, TOP_K)
        retrieved = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx >= 0:
                retrieved.append({
                    "text":   self.chunks[idx],
                    "source": self.sources[idx],
                    "score":  float(score),
                })

        if not retrieved:
            return {"answer": "I couldn't find relevant information in the documents.", "sources": []}

        ctx_parts = []
        for i, c in enumerate(retrieved, 1):
            ctx_parts.append(f"[{i}] (from {c['source']}):\n{c['text'][:600]}")
        context = "\n\n".join(ctx_parts)

        prompt = (
            "You are a helpful customer support assistant. "
            "Answer the question using ONLY the information provided in the context below. "
            "If the context does not contain enough information, say so clearly.\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"QUESTION: {question}\n\nANSWER:"
        )
        result = self.generator(prompt, max_new_tokens=256)[0]["generated_text"]
        return {"answer": result.strip(), "sources": retrieved}


# ══════════════════════════════════════════════════════════════════════════════
#  Background initialisation (runs in a thread so Flask starts immediately)
# ══════════════════════════════════════════════════════════════════════════════

import threading

def _init_pipeline(force=False):
    global pipeline
    pipeline = RAGPipeline()
    pipeline.initialise(force_reindex=force)

def start_pipeline(force=False):
    t = threading.Thread(target=_init_pipeline, args=(force,), daemon=True)
    t.start()


# ══════════════════════════════════════════════════════════════════════════════
#  Flask Routes
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return render_template("index.html", documents=get_doc_list())


@app.route("/api/status")
def api_status():
    docs = get_doc_list()
    return jsonify({**pipeline_status, "documents": docs})


@app.route("/api/chat", methods=["POST"])
def api_chat():
    if pipeline_status["state"] != "ready":
        return jsonify({"error": "Pipeline not ready yet. Please wait.", "state": pipeline_status["state"]}), 503

    data = request.get_json(silent=True) or {}
    question = (data.get("message") or "").strip()
    if not question:
        return jsonify({"error": "Empty question."}), 400

    t0 = time.time()
    try:
        result = pipeline.query(question)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    elapsed = round(time.time() - t0, 2)
    sources = [{"source": s["source"], "score": round(s["score"], 3),
                "snippet": s["text"][:200]} for s in result["sources"]]
    return jsonify({"answer": result["answer"], "sources": sources, "time": elapsed})


@app.route("/api/reindex", methods=["POST"])
def api_reindex():
    if CACHE_FILE.exists():
        CACHE_FILE.unlink()
    pipeline_status["state"] = "loading"
    pipeline_status["message"] = "Re-indexing…"
    start_pipeline(force=True)
    return jsonify({"ok": True, "message": "Re-indexing started."})


# ══════════════════════════════════════════════════════════════════════════════
#  Entry Point
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    start_pipeline()
    app.run(debug=False, port=5000)