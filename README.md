# RAG_Sanskrit

**Sanskrit Document Retrieval-Augmented Generation (RAG) System**  
CPU-only inference pipeline for querying Sanskrit text corpora.

---

## Project Structure

```
RAG_Sanskrit_<YourName>/
├── code/
│   ├── ingest.py                          ← Document loader, chunker, embedder, indexer
│   ├── query.py                           ← Query interface and RAG generation loop
│   ├── config.py                          ← Centralized configuration
│   └── tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf  ← LLM model (download separately)
├── data/
│   └── Rag-docs.docx                      ← Sanskrit source documents
├── report/
│   └── report.pdf                         ← Technical report
└── README.md
```

---

## Prerequisites

- Python 3.10 or higher
- [UV package manager](https://github.com/astral-sh/uv)
- ~2 GB free disk space (for model + vector store)

---

## Setup Instructions

### Step 1 — Install UV

```bash
pip install uv
```

### Step 2 — Create virtual environment

```bash
cd RAG_Sanskrit_<YourName>
uv venv
```

### Step 3 — Activate the environment

```bash
# macOS / Linux
source .venv/bin/activate

# Windows (PowerShell)
.venv\Scripts\activate
```

### Step 4 — Install dependencies

```bash
uv pip install -r requirements.txt
```

> **Note for Windows / CPU-only llama-cpp-python:** If the above fails on `llama-cpp-python`, run:
> ```bash
> uv pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
> ```

---

## Download the LLM Model

Download the quantized TinyLlama model (~670 MB) from HuggingFace:

```
https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf
```

Place the downloaded file inside the `code/` directory:

```
code/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf
```

---

## Running the System

### Step 1 — Ingest documents (run once)

This loads all `.docx`, `.txt`, and `.pdf` files from `/data`, chunks them, generates embeddings, and saves to a local ChromaDB vector store.

```bash
cd code
python ingest.py
```

Expected output:
```
Loading documents...
Indexing 24 chunks from 1 document(s)...
Ingestion complete. Vector store saved to: .../code/chroma_store
```

> You only need to run `ingest.py` once. The vector store persists across sessions.

### Step 2 — Start the query interface

```bash
python query.py
```

Expected output:
```
Loading LLM (CPU only)...
Sanskrit RAG ready. Type your query (or 'quit' to exit).

Query: _
```

### Step 3 — Query the system

You can enter queries in Sanskrit (Devanagari), IAST transliteration, or English:

```
Query: शंखनादः कः आसीत्
[Retrieved 3 chunks]
Translate your query to English (or press Enter to use as-is): Who was Shankhanaad?

Answer:
Shankhanaad was the servant of Govardhanadasah who was sent
to the market to fetch sugar.
```

To exit the query loop:
```
Query: quit
```

---

## Configuration

All settings are centralized in `code/config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `CHUNK_SIZE` | 500 | Characters per chunk |
| `CHUNK_OVERLAP` | 50 | Overlap between chunks |
| `TOP_K` | 3 | Number of chunks retrieved per query |
| `EMBED_MODEL` | `paraphrase-multilingual-MiniLM-L12-v2` | Sentence transformer model |
| `MAX_TOKENS` | 300 | Max tokens for LLM response |
| `TEMPERATURE` | 0.1 | LLM sampling temperature |

---

## Technical Stack

| Component | Library / Tool |
|-----------|---------------|
| Document loading | `python-docx`, `pypdf` |
| Text chunking | Custom character splitter |
| Embeddings | `sentence-transformers` (multilingual) |
| Vector store | `ChromaDB` (persistent, local) |
| LLM | TinyLlama 1.1B Q4_K_M via `llama-cpp-python` |
| Inference | CPU only (`n_gpu_layers=0`) |

---

## Known Limitations

- **TinyLlama and Devanagari:** TinyLlama-1.1B has limited capability generating fluent responses directly in Devanagari script. Retrieval works correctly in Sanskrit; response quality is best when the generation-stage query is provided in English or IAST transliteration. This is a known constraint of small quantized models on non-Latin scripts and is documented as a performance observation in the technical report.

- **Hardware constraints:** The system is designed to run on low-resource machines without GPU. On machines with less than 8 GB RAM, response latency may be higher (~30–60 seconds per query). A more capable model (e.g., Mistral-7B-GGUF) would improve answer quality significantly but requires more RAM.

- **Corpus size:** The current corpus (`Rag-docs.docx`) contains four Sanskrit prose passages. A larger domain-specific corpus would improve retrieval precision.

---

## Troubleshooting

**`ModuleNotFoundError: llama_cpp`**  
Run: `uv pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu`

**`Collection 'sanskrit_rag' does not exist`**  
You need to run `python ingest.py` before `query.py`.

**LLM loads but answer is empty or repeating**  
Ensure the `.gguf` model file path in `config.py` matches exactly where you placed the file.

---
