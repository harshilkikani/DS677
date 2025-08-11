"""
Long-document QA runner that uses MiniMaxClient from inference_minimax.py

Examples:
  python src/longdoc_demo.py --pdf path/to/big.pdf \
    --question "List three key contributions and cite pages."
"""
from __future__ import annotations
import os
import argparse
from inference_minimax import (
    MiniMaxClient, GenConfig, extract_pdf_text, build_longdoc_prompt
)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True, help="Path to a PDF")
    ap.add_argument("--question", required=True, help="Question to ask")
    ap.add_argument("--max-tokens", type=int, default=700)
    ap.add_argument("--system", type=str, default="You are a careful analyst. Cite page numbers when possible.")
    args = ap.parse_args()

    pages = extract_pdf_text(args.pdf)
    prompt = build_longdoc_prompt(pages, args.question)

    client = MiniMaxClient()
    cfg = GenConfig(max_tokens=args.max_tokens)
    out = client.chat(system=args.system, user=prompt, cfg=cfg)
    print("\n=== ANSWER ===\n")
    print(out)

if __name__ == "__main__":
    main()
