# Long-Document QA Demo — MiniMax-M1-80k

A small, reproducible starter to ask **page-cited questions over long PDFs** using the MiniMax-M1-80k model via an **OpenAI-compatible** API.

- ⭐ **What you get:** one-file runner (`src/longdoc_demo.py`) that extracts text from a PDF, builds a prompt with page markers, and gets a cited answer from the model.
- 🧪 **Who it’s for:** anyone who wants to quickly demo long-context QA without building a full RAG pipeline.
- 🖥️ **Works on:** local (macOS/Linux/Windows) and **Google Colab**.

---

## 1) Quickstart

### A. Get an API endpoint & key (OpenAI-compatible)
Use any OpenAI-compatible host that serves MiniMax-M1-80k (e.g., Novita).

- **Base URL (Novita):** `https://api.novita.ai/v3/openai`  

- **Model name:** `minimaxai/minimax-m1-80k`  

- **API key:** create in your provider dashboard.

### B. Clone & install
```bash
git clone <your-repo-url> minimax-longdoc
cd minimax-longdoc
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2) After installing, create a .env file in the project root:

OAI_BASE_URL=https://api.novita.ai/v3/openai

OAI_API_KEY=sk-...................

OAI_MODEL=minimaxai/minimax-m1-80k

## 3) Place a PDF in the project root (e.g., kpoppaper.pdf) and run:

python src/longdoc_demo.py --pdf your.pdf --question "What are the three most important findings in this document? Cite page numbers." --max-tokens 600

You should see an ANSWER with a short synthesis and (p. X, Y) citations.