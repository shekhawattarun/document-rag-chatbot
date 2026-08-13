# Document-Aware AI Chatbot using RAG

Complete local RAG demo with:

- PDF, DOCX, TXT, PNG, JPG/JPEG ingestion
- OCR for images using Tesseract
- Overlapping chunking
- SentenceTransformer embeddings
- FAISS vector search
- Local LLM through Ollama (no API key)
- Grounded answers with source citations
- Multi-document querying
- Conversation history
- FastAPI REST API
- Streamlit UI

## 1. Prerequisites

Use Python 3.10+.

Install Tesseract OCR for image files.

Windows: install Tesseract OCR and add `tesseract.exe` to PATH.

Ubuntu/Debian:

```bash
sudo apt-get install tesseract-ocr
```

Install Ollama, then pull a local model:

```bash
ollama pull gemma3:4b
```

## 2. Setup

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Linux/macOS:

```bash
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

The embedding model downloads once on first use and is then cached locally.

## 3. Start API

```bash
uvicorn app.main:app --reload --port 8000
```

Swagger:
`http://localhost:8000/docs`

## 4. Start UI

In a second terminal:

```bash
streamlit run ui.py
```

UI:
`http://localhost:8501`

## 5. Tests

```bash
pytest -q
```

## RAG flow

Upload -> text extraction/OCR -> chunking -> embeddings -> FAISS

Question -> query embedding -> top-K search -> relevance filter -> prompt -> Ollama -> answer + citations

The system refuses to use general LLM knowledge when the retrieved document evidence is insufficient.


## Unit Test Coverage

The `tests/` folder includes unit tests for:

- Text cleaning and chunking
- TXT document ingestion
- DOCX document ingestion
- PDF extraction behavior
- Image OCR ingestion
- Unsupported file rejection
- Conversation memory
- SentenceTransformer embedding wrapper
- FAISS vector-store insert/search/clear behavior
- RAG retrieval and relevance filtering
- Grounded-answer fallback behavior
- Citation construction
- Ollama success/failure handling
- FastAPI root, health, validation, and query endpoints

Run:

```bash
pytest -v
```

These tests mock heavyweight external dependencies where appropriate so the
unit-test suite does not need to download an embedding model or call a live
Ollama model.


## Push to GitHub

After extracting this project:

```bash
git init
git add .
git commit -m "Initial commit: Document-Aware RAG Chatbot"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/document-rag-chatbot.git
git push -u origin main
```

If the repository already exists locally, skip `git init`.

## Repository contents

```text
document_rag_chatbot/
├── .github/workflows/ci.yml
├── app/
├── tests/
├── storage/uploads/.gitkeep
├── .env.example
├── .gitignore
├── CONTRIBUTING.md
├── Dockerfile
├── docker-compose.yml
├── LICENSE
├── pytest.ini
├── README.md
├── requirements.txt
└── ui.py
```

The GitHub Actions workflow runs the unit tests automatically on pushes and pull requests.
