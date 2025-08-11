"""
Run the small reasoning set with MiniMax-M1-80k and score EM/ROUGE-L.

Usage:
  python src/reasoning_evaluate.py --data data/reasoning_small.jsonl --max-tokens 400
"""
from __future__ import annotations
import re
import json
import argparse
from typing import Dict, Any, List

from inference_minimax import MiniMaxClient, GenConfig, load_jsonl
from metrics import exact_match_smart, rouge_l

# Stricter instruction: require final-only and force a <final> wrapper
SYSTEM = (
    "You are a meticulous problem solver.\n"
    "- Think privately if you must, but DO NOT include analysis or <think> blocks in your final output.\n"
    "- Return only the final answer.\n"
    "- If the answer is numeric, output just the number (no units, no words).\n"
    "- If the answer is yes/no, output exactly 'yes' or 'no' (lowercase).\n"
    "- Wrap your final answer in <final>...</final>."
)

# Local sanitizer (mirrors inference_minimax.py behavior)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FINAL_RE = re.compile(r"<final>(.*?)</final>", re.DOTALL | re.IGNORECASE)
_NUM_RE   = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)")

def _strip_thoughts(raw: str) -> str:
    if not raw:
        return ""
    m = _FINAL_RE.search(raw)
    if m:
        t = m.group(1).strip()
        if t:
            return t
    text = _THINK_RE.sub("", raw).strip()
    if not text:
        parts = re.split(r"</think>", raw, flags=re.IGNORECASE)
        if len(parts) > 1:
            text = parts[-1].strip()
    return text or raw.strip()

def postprocess(pred: str, gold: str) -> str:
    p = (pred or "").strip()

    # If gold looks numeric, extract the first number from p
    try:
        float(gold)
        m = _NUM_RE.search(p)
        if m:
            return m.group(0)
    except Exception:
        pass

    # If gold is yes/no, coerce cleanly
    gnorm = (gold or "").strip().lower()
    if gnorm in {"yes", "no"}:
        pl = p.lower()
        if "yes" in pl and "no" not in pl:
            return "yes"
        if "no" in pl and "yes" not in pl:
            return "no"

    # Otherwise return trimmed p
    return p

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--max-tokens", type=int, default=400)
    args = ap.parse_args()

    items = load_jsonl(args.data)
    client = MiniMaxClient()

    # Lower temperature for consistency; stop on </think> as a safety net
    cfg = GenConfig(max_tokens=args.max_tokens, temperature=0.2, top_p=0.9, stop=["</think>"])

    preds: List[Dict[str, Any]] = []
    ems, rouges = [], []

    for ex in items:
        q = ex.get("question") or ex.get("prompt") or ""

        # Nudge formatting: add a one-line reminder in the user turn too
        user = (
            f"{q}\n\n"
            "Return only the final answer. If numeric, output just the number. "
            "If yes/no, output exactly 'yes' or 'no'. Wrap the final answer in <final>...</final>."
        )

        raw = client.chat(system=SYSTEM, user=user, cfg=cfg).strip()
        clean = _strip_thoughts(raw)

        gold = (ex.get("answer") or "").strip()
        pred = postprocess(clean, gold)

        rec = {"id": ex.get("id"), "question": q, "gold": gold, "pred": pred}
        preds.append(rec)

        if gold:
            ems.append(exact_match_smart(pred, gold))
            rouges.append(rouge_l(pred, gold))

    print(json.dumps(preds, ensure_ascii=False, indent=2))
    if ems:
        em_avg = sum(ems) / len(ems)
        rouge_avg = sum(rouges) / len(rouges)
        print("\n=== METRICS ===")
        print(f"Exact Match: {em_avg:.3f}")
        print(f"ROUGE-L:    {rouge_avg:.3f}")

if __name__ == "__main__":
    main()