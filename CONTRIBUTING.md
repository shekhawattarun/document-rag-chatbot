# Contributing

Developer: Tarun Shekhawat  
Status: Initial Draft

## Local setup

1. Create and activate a Python virtual environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Copy `.env.example` to `.env`.
4. Run `pytest -v` before committing.
5. Start the API with `uvicorn app.main:app --reload`.
6. Start the UI with `streamlit run ui.py`.

## Commit guidance

Use clear commit messages, for example:

- `feat: add PDF ingestion`
- `feat: add FAISS retrieval`
- `test: add RAG pipeline unit tests`
- `fix: improve citation handling`
- `docs: update local setup`
