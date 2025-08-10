# SoilBot: A Simple Soil Q&A Chatbot

SoilBot is a lightweight, offline-friendly chatbot that answers questions about soils, soil health, nutrients, and basic agronomy using a small curated knowledge base and TF‑IDF retrieval.

- No API keys required
- Runs locally in your browser or via HTTP API
- Easy to extend with your own notes and PDFs

## Quickstart (UI)

1) Create and activate a Python 3.10+ environment (optional but recommended)

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2) Install dependencies

```bash
pip install -r requirements.txt
```

3) Run the Streamlit app

```bash
streamlit run app.py
```

Then open the URL shown in your terminal (usually `http://localhost:8501`).

## Quickstart (API)

1) Install dependencies (same as above)

2) Run the API server

```bash
uvicorn server:app --reload --port 8000
```

3) Call the API

- Health
```bash
curl -s http://localhost:8000/health | jq
```

- Ask a question
```bash
curl -s -X POST http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"query":"How do I raise soil pH?","top_k":6}' | jq
```

- Rebuild the index (after adding new `.md` files)
```bash
curl -s -X POST http://localhost:8000/reindex | jq
```

## How it works

- The app loads small Markdown files from `data/` and splits them into chunks.
- It builds a TF‑IDF index with scikit‑learn.
- For each question, it retrieves the most relevant chunks and composes a concise answer, along with sources.

## Add your own knowledge

- Put `.md` files in `data/` (you can paste lecture notes, summaries, or cleaned text from PDFs).
- Click "Rebuild index" in the sidebar or call the `/reindex` API to include new content.

## Project structure

```
soilbot/
├─ app.py              # Streamlit UI
├─ server.py           # FastAPI HTTP endpoints
├─ rag.py              # Retrieval + simple answer composition
├─ data/               # Markdown knowledge base
│  ├─ soil_types.md
│  ├─ soil_testing.md
│  ├─ soil_management.md
│  ├─ fertilizers.md
│  ├─ ph_correction.md
│  └─ irrigation.md
├─ requirements.txt
└─ README.md
```

## Notes

- This is an educational prototype. Always validate agronomic decisions with local extension services or certified agronomists.
- You can later swap TF‑IDF for embeddings (e.g., `sentence-transformers`) or add a small local LLM if your machine allows it.