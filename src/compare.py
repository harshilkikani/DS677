"""
Run the same prompts against:
  - MiniMax-M1-80k (primary)
  - ALT_MODEL_1
  - ALT_MODEL_2

Usage:
  python src/compare.py --data data/reasoning_small.jsonl --max-tokens 400 --out results.jsonl
"""
from __future__ import annotations
import os
import json
import time
import argparse
from typing import Dict, Any, List
from inference_minimax import MiniMaxClient, GenConfig, load_jsonl

SYSTEM = "Be concise and correct."

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--out", type=str, default="results.jsonl")
    args = ap.parse_args()

    # Primary model via env (default in GenConfig) + alternates via env
    alt1 = os.getenv("ALT_MODEL_1")
    alt2 = os.getenv("ALT_MODEL_2")

    items = load_jsonl(args.data)
    client = MiniMaxClient()

    def ask(model_id: str, q: str) -> str:
        cfg = GenConfig(model=model_id, max_tokens=args.max_tokens)
        return client.chat(system=SYSTEM, user=q, cfg=cfg).strip()

    results: List[Dict[str, Any]] = []
    for ex in items:
        q = ex.get("question") or ex.get("prompt") or ""
        row = {"id": ex.get("id"), "question": q, "gold": ex.get("answer")}
        # MiniMax-M1-80k
        row["minimax"] = ask(model_id=os.getenv("OAI_MODEL", "minimaxai/minimax-m1-80k"), q=q)
        time.sleep(0.2)
        # ALT 1
        if alt1:
            row["alt1_model"] = alt1
            row["alt1"] = ask(alt1, q)
            time.sleep(0.2)
        # ALT 2
        if alt2:
            row["alt2_model"] = alt2
            row["alt2"] = ask(alt2, q)
            time.sleep(0.2)

        results.append(row)

    with open(args.out, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Wrote {len(results)} rows to {args.out}")

if __name__ == "__main__":
    main()