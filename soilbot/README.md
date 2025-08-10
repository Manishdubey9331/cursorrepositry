# SoilBot: A Simple Soil Q&A Chatbot

SoilBot is a lightweight, offline-friendly chatbot that answers questions about soils, soil health, nutrients, and basic agronomy using a small curated knowledge base and TF‑IDF retrieval.

- No API keys required
- Runs locally in your browser
- Easy to extend with your own notes and PDFs

## Quickstart

1) Create and activate a Python 3.10+ environment (optional but recommended)

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2) Install dependencies

```bash
pip install -r requirements.txt
```

3) Run the app

```bash
streamlit run app.py
```

Then open the URL shown in your terminal (usually `http://localhost:8501`).

## How it works

- The app loads small Markdown files from `data/` and splits them into chunks.
- It builds a TF‑IDF index with scikit‑learn.
- For each question, it retrieves the most relevant chunks and composes a concise answer, along with sources.

## Add your own knowledge

- Put `.md` files in `data/` (you can paste lecture notes, summaries, or cleaned text from PDFs).
- Click "Rebuild index" in the sidebar to include new content.

## Project structure

```
soilbot/
├─ app.py              # Streamlit UI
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