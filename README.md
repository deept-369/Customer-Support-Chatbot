# 🤖 Intelligent Customer Support Chatbot
### Local RAG Pipeline — No API Keys, Runs 100% Offline

---

## What It Does

This chatbot reads your company's PDF/Word/text documents and answers customer questions
based strictly on that content. It works by:

1. **Loading** all .pdf, .docx, and .txt files from the same folder
2. **Chunking** documents into overlapping 400-word pieces
3. **Embedding** each chunk as a vector using a local AI model (all-MiniLM-L6-v2)
4. **Indexing** the vectors with FAISS for fast similarity search
5. **Retrieving** the top-5 most relevant chunks for each user question
6. **Generating** a grounded answer using a local LLM (flan-t5-base)

Everything runs on your machine. No internet connection needed after first model download.

---

# Project Screenshots

<p align="center">
  <img src="images/img-2.png" width="100%">
</p>

<p align="center">
  <img src="images/img-1.png" width="49%">
  <img src="images/img-3.png" width="49%">
</p>

---
## Setup (One Time)

### 1. Install Python dependencies

```bash
pip install -r requirements.txt
```

> First install downloads ~350 MB of models from HuggingFace. After that, fully offline.

### 2. Place your documents in this folder

Supported formats:
- `.pdf`  — company manuals, product guides, policy documents
- `.docx` — Word documents
- `.txt`  — plain text knowledge bases

Example files that work well:
- `return_policy.pdf`
- `product_manual.docx`
- `faq.txt`

### 3. Run the chatbot

```bash
python rag_chatbot.py
```

---

## First Run Flow

```
Loading embedding model …       ← downloads once (~90 MB)
Loading: company_knowledge_base.txt
Chunking documents …
  company_knowledge_base.txt → 4 chunks
Building vector index …
  Embedding 4 chunks …
Loading answer-generation model … ← downloads once (~250 MB)

════════════════════════════════════════
  Customer Support Chatbot  — Type 'quit' to exit
════════════════════════════════════════

You: How do I return a product?
Bot: Customers may return any product within 30 days of purchase for a full refund.
     To start a return, visit returns.acmecorp.com or call 1-800-ACME-123.
     Refunds are processed within 5-7 business days.
```

---

## Commands

| Command     | What it does                                 |
|-------------|----------------------------------------------|
| `quit`      | Exit the chatbot                             |
| `/sources`  | Toggle showing retrieved document snippets   |
| `/reindex`  | Clear cache and re-read all documents        |

---

## Command-Line Options

```bash
# Use documents from a specific folder
python rag_chatbot.py --folder /path/to/docs

# Retrieve more context per question (default: 5)
python rag_chatbot.py --top-k 8

# Smaller chunks (faster, less context per chunk)
python rag_chatbot.py --chunk-size 200 --overlap 40

# Force re-indexing after you add/change documents
python rag_chatbot.py --reindex
```

---

## Models Used

| Component   | Model                              | Size   | Purpose                      |
|-------------|------------------------------------|--------|------------------------------|
| Embedder    | `all-MiniLM-L6-v2`                 | ~90 MB | Turn text into vectors       |
| Generator   | `google/flan-t5-base`              | ~250 MB| Generate answers from context|

Both models are downloaded from HuggingFace on first use and cached locally.
They run on CPU — no GPU required.

---

## Updating Documents

When you add, remove, or change documents:

```bash
python rag_chatbot.py --reindex
```

Or delete the cache file manually:
```bash
del .rag_index.pkl        # Windows
rm .rag_index.pkl         # Mac/Linux
```

---

## Project Structure

```
your-folder/
├── rag_chatbot.py           ← main script
├── requirements.txt         ← dependencies
├── README.md                ← this file
├── company_knowledge_base.txt  ← sample document
├── your_manual.pdf          ← add your documents here
├── your_policy.docx         ← add your documents here
└── .rag_index.pkl           ← auto-generated index cache
```

---

## Troubleshooting

**"No documents found"**
→ Put .pdf/.docx/.txt files in the same folder as rag_chatbot.py

**"torch not found" or slow install**
→ Install PyTorch first: https://pytorch.org/get-started/locally/

**Bot says "I couldn't find relevant information"**
→ The question may not match document content. Try `/sources` to see what was retrieved.
→ Try `--top-k 10` to retrieve more chunks.

**Out of memory on old hardware**
→ Use `--chunk-size 200` for smaller chunks and less RAM usage.
