# MiniMax-M1-80k — Model Review & Demo

This repo provides:
- A provider-agnostic inference wrapper (`src/inference_minimax.py`)
- A long-document QA demo (`src/longdoc_demo.py`)
- A small reasoning set runner + metrics (`src/reasoning_evaluate.py`, `src/metrics.py`)
- A comparison harness to run baselines (`src/compare.py`)

## 1) Setup
```bash
python -m venv .venv && source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
cp .env.example .env