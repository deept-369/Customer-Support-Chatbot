"""
====================================================
  Intelligent Customer Support Chatbot
  Local RAG Pipeline — No External APIs Required
====================================================

How it works:
  1. Scans the current folder for .pdf and .docx files
  2. Extracts and chunks the text
  3. Embeds chunks using a local sentence-transformer model
  4. On each user query, retrieves the top-K most relevant chunks
  5. Feeds those chunks + the query into a local LLM to generate an answer
"""

import os
import sys
import time
import pickle
import textwrap
from pathlib import Path

# ── pretty printing helper ────────────────────────────────────────────────────
BOLD  = "\033[1m"
CYAN  = "\033[96m"
GREEN = "\033[92m"
YELLOW= "\033[93m"
RESET = "\033[0m"

def banner(text): print(f"\n{BOLD}{CYAN}{text}{RESET}")
def info(text):   print(f"  {GREEN}✔{RESET}  {text}")
def warn(text):   print(f"  {YELLOW}⚠{RESET}  {text}")


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 1 — Document Loading
# ══════════════════════════════════════════════════════════════════════════════

def load_pdf(path: str) -> str:
    """Extract text from a PDF file."""
    try:
        import pdfplumber
        text_parts = []
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    text_parts.append(t)
        return "\n".join(text_parts)
    except ImportError:
        warn("pdfplumber not installed. Run: pip install pdfplumber")
        return ""
    except Exception as e:
        warn(f"Could not read PDF {path}: {e}")
        return ""


def load_docx(path: str) -> str:
    """Extract text from a Word (.docx) file."""
    try:
        from docx import Document
        doc = Document(path)
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        # also read tables
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        paragraphs.append(cell.text)
        return "\n".join(paragraphs)
    except ImportError:
        warn("python-docx not installed. Run: pip install python-docx")
        return ""
    except Exception as e:
        warn(f"Could not read DOCX {path}: {e}")
        return ""


def load_txt(path: str) -> str:
    """Extract text from a plain-text file."""
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except Exception as e:
        warn(f"Could not read TXT {path}: {e}")
        return ""


def load_documents(folder: str) -> list[dict]:
    """
    Scan a folder for supported document types and return a list of
    {"source": filename, "text": full_text} dicts.
    """
    supported = {".pdf": load_pdf, ".docx": load_docx, ".txt": load_txt}
    docs = []
    folder = Path(folder)

    for ext, loader in supported.items():
        for file_path in sorted(folder.glob(f"*{ext}")):
            info(f"Loading: {file_path.name}")
            text = loader(str(file_path))
            if text.strip():
                docs.append({"source": file_path.name, "text": text})
            else:
                warn(f"No text extracted from {file_path.name}")

    return docs


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 2 — Text Chunking
# ══════════════════════════════════════════════════════════════════════════════

def chunk_text(text: str, chunk_size: int = 400, overlap: int = 80) -> list[str]:
    """
    Split text into overlapping chunks by word count.
    Overlapping ensures context isn't cut off at boundaries.
    """
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk)
        if end == len(words):
            break
        start += chunk_size - overlap   # slide forward with overlap
    return chunks


def build_corpus(docs: list[dict], chunk_size=400, overlap=80) -> tuple[list[str], list[str]]:
    """
    Turn loaded documents into a flat list of text chunks and their source labels.
    Returns (chunks, sources).
    """
    all_chunks, all_sources = [], []
    for doc in docs:
        chunks = chunk_text(doc["text"], chunk_size, overlap)
        all_chunks.extend(chunks)
        all_sources.extend([doc["source"]] * len(chunks))
        info(f"  {doc['source']} → {len(chunks)} chunks")
    return all_chunks, all_sources


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 3 — Embedding with a Local Sentence-Transformer
# ══════════════════════════════════════════════════════════════════════════════

class Embedder:
    """
    Wraps a local sentence-transformers model.
    Model is downloaded once and cached by HuggingFace in ~/.cache/huggingface.
    No API key. Runs fully offline after first download.
    """
    MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"   # ~90 MB, fast & accurate

    def __init__(self):
        banner("Loading embedding model …")
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(self.MODEL_NAME)
        info(f"Embedder ready: {self.MODEL_NAME}")

    def encode(self, texts: list[str], batch_size=64, show_progress=False):
        return self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True,   # cosine similarity becomes dot-product
        )


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 4 — Vector Store (FAISS)
# ══════════════════════════════════════════════════════════════════════════════

class VectorStore:
    """
    Stores chunk embeddings in a FAISS flat index (exact nearest-neighbour search).
    Persists to disk so re-indexing is skipped on future runs unless documents change.
    """
    CACHE_FILE = ".rag_index.pkl"

    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.index = None
        self.chunks: list[str] = []
        self.sources: list[str] = []

    def build(self, chunks: list[str], sources: list[str]):
        import faiss, numpy as np
        banner("Building vector index …")
        self.chunks = chunks
        self.sources = sources

        print(f"  Embedding {len(chunks)} chunks (this may take a minute) …")
        embeddings = self.embedder.encode(chunks, show_progress=True)

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)   # Inner Product = cosine when normalised
        self.index.add(embeddings.astype(np.float32))

        # Cache to disk
        with open(self.CACHE_FILE, "wb") as f:
            pickle.dump({"chunks": chunks, "sources": sources,
                         "embeddings": embeddings}, f)
        info(f"Index built: {len(chunks)} vectors, dim={dim}")

    def load_cache(self) -> bool:
        """Return True if cache was loaded successfully."""
        if not Path(self.CACHE_FILE).exists():
            return False
        import faiss, numpy as np
        try:
            with open(self.CACHE_FILE, "rb") as f:
                data = pickle.load(f)
            self.chunks = data["chunks"]
            self.sources = data["sources"]
            embeddings = data["embeddings"].astype(np.float32)
            dim = embeddings.shape[1]
            self.index = faiss.IndexFlatIP(dim)
            self.index.add(embeddings)
            info(f"Cache loaded: {len(self.chunks)} chunks")
            return True
        except Exception as e:
            warn(f"Cache load failed ({e}), rebuilding …")
            return False

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """Return top_k most relevant chunks for the query."""
        import numpy as np
        q_emb = self.embedder.encode([query]).astype(np.float32)
        scores, idxs = self.index.search(q_emb, top_k)
        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx >= 0:
                results.append({
                    "text":   self.chunks[idx],
                    "source": self.sources[idx],
                    "score":  float(score),
                })
        return results


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 5 — Local LLM Answer Generator
# ══════════════════════════════════════════════════════════════════════════════

class AnswerGenerator:
    """
    Uses a local HuggingFace model to generate an answer given:
      - retrieved context chunks
      - the user's question

    Default model: google/flan-t5-base  (~250 MB)
      - Instruction-tuned, works well for QA
      - Runs on CPU, no GPU required
    """
    MODEL_NAME = "google/flan-t5-base"

    def __init__(self):
        banner("Loading answer-generation model …")
        from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
        tokenizer = AutoTokenizer.from_pretrained(self.MODEL_NAME)
        model = AutoModelForSeq2SeqLM.from_pretrained(self.MODEL_NAME)
        self.pipe = pipeline(
            "text2text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=256,
            do_sample=False,       # deterministic (greedy)
        )
        info(f"Generator ready: {self.MODEL_NAME}")

    def answer(self, question: str, context_chunks: list[dict]) -> str:
        """
        Build a prompt from retrieved chunks and generate an answer.
        """
        if not context_chunks:
            return "I couldn't find relevant information in the documents."

        # Build context block (top chunks, trimmed to avoid token overflow)
        context_lines = []
        for i, c in enumerate(context_chunks, 1):
            context_lines.append(f"[{i}] (from {c['source']}):\n{c['text'][:600]}")
        context_block = "\n\n".join(context_lines)

        prompt = (
            "You are a helpful customer support assistant. "
            "Answer the question using ONLY the information provided in the context below. "
            "If the context does not contain enough information, say so clearly.\n\n"
            f"CONTEXT:\n{context_block}\n\n"
            f"QUESTION: {question}\n\n"
            "ANSWER:"
        )

        result = self.pipe(prompt, max_new_tokens=256)[0]["generated_text"]
        return result.strip()


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 6 — RAG Pipeline (puts it all together)
# ══════════════════════════════════════════════════════════════════════════════

class RAGPipeline:
    def __init__(self, docs_folder: str = ".", top_k: int = 5,
                 chunk_size: int = 400, overlap: int = 80,
                 force_reindex: bool = False):
        self.docs_folder = docs_folder
        self.top_k = top_k

        # 1. Embedder
        self.embedder = Embedder()

        # 2. Vector store
        self.store = VectorStore(self.embedder)

        # 3. Try loading cache, rebuild if needed or forced
        cache_valid = (not force_reindex) and self.store.load_cache()
        if not cache_valid:
            banner("Scanning for documents …")
            docs = load_documents(docs_folder)
            if not docs:
                print(f"\n{YELLOW}No documents found in '{docs_folder}'.{RESET}")
                print("  Place .pdf, .docx, or .txt files in the same folder as this script.")
                sys.exit(1)
            banner("Chunking documents …")
            chunks, sources = build_corpus(docs, chunk_size, overlap)
            self.store.build(chunks, sources)

        # 4. Answer generator
        self.generator = AnswerGenerator()

    def query(self, question: str) -> dict:
        """Full RAG query: retrieve → generate → return."""
        t0 = time.time()
        retrieved = self.store.search(question, self.top_k)
        answer = self.generator.answer(question, retrieved)
        elapsed = time.time() - t0
        return {"answer": answer, "sources": retrieved, "time": elapsed}


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 7 — Interactive Chat Loop
# ══════════════════════════════════════════════════════════════════════════════

def print_sources(sources: list[dict]):
    print(f"\n  {YELLOW}Sources used:{RESET}")
    seen = set()
    for s in sources:
        key = (s["source"], s["text"][:60])
        if key not in seen:
            seen.add(key)
            snippet = s["text"][:120].replace("\n", " ")
            print(f"    📄 {s['source']}  (score: {s['score']:.3f})")
            print(f"       {snippet}…")


def chat_loop(pipeline: RAGPipeline):
    print(f"\n{BOLD}{'═'*60}{RESET}")
    print(f"{BOLD}  Customer Support Chatbot  —  Type 'quit' to exit{RESET}")
    print(f"{BOLD}{'═'*60}{RESET}")
    print("  Commands:")
    print("    /sources  — toggle showing retrieved source snippets")
    print("    /reindex  — force re-read all documents")
    print("    quit      — exit\n")

    show_sources = False

    while True:
        try:
            user_input = input(f"{BOLD}You:{RESET} ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if user_input == "/sources":
            show_sources = not show_sources
            print(f"  Source display: {'ON' if show_sources else 'OFF'}")
            continue
        if user_input == "/reindex":
            Path(VectorStore.CACHE_FILE).unlink(missing_ok=True)
            print("  Cache cleared. Restart the script to re-index.")
            continue

        result = pipeline.query(user_input)

        # Wrap answer nicely
        wrapped = textwrap.fill(result["answer"], width=70,
                                initial_indent="  ", subsequent_indent="  ")
        print(f"\n{BOLD}{GREEN}Bot:{RESET}\n{wrapped}")
        print(f"\n  {YELLOW}[answered in {result['time']:.1f}s]{RESET}")

        if show_sources:
            print_sources(result["sources"])

        print()


# ══════════════════════════════════════════════════════════════════════════════
#  Entry Point
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Local RAG Customer-Support Chatbot")
    parser.add_argument("--folder",     default=".",   help="Folder with documents (default: current dir)")
    parser.add_argument("--top-k",      default=5, type=int, help="Number of chunks to retrieve (default: 5)")
    parser.add_argument("--chunk-size", default=400, type=int, help="Words per chunk (default: 400)")
    parser.add_argument("--overlap",    default=80, type=int,  help="Overlap between chunks (default: 80)")
    parser.add_argument("--reindex",    action="store_true",   help="Force re-indexing of documents")
    args = parser.parse_args()

    rag = RAGPipeline(
        docs_folder=args.folder,
        top_k=args.top_k,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        force_reindex=args.reindex,
    )

    chat_loop(rag)