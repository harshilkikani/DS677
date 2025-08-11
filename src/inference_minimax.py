from __future__ import annotations
import os
import re
import json
import argparse
import time
from dataclasses import dataclass
from typing import Dict, Any, List, Optional

import requests

# --- Load .env automatically (needs `pip install python-dotenv`) ---
try:
    from dotenv import load_dotenv  # type: ignore
    load_dotenv()
except Exception:
    pass

# --- Optional dep for PDF demo (needs `pip install pypdf`) ---
try:
    from pypdf import PdfReader
except Exception:
    PdfReader = None

# Debug toggle: set DEBUG_MINIMAX=1 to print raw/clean model text
DEBUG = os.getenv("DEBUG_MINIMAX", "0") == "1"

# =========================
# Output sanitization helpers
# =========================

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FINAL_RE = re.compile(r"<final>(.*?)</final>", re.DOTALL | re.IGNORECASE)

def _strip_thoughts(raw: str) -> str:
    """Remove hidden reasoning if a provider returns it.
    Preference order:
      1) <final>...</final> block if present
      2) Remove <think>...</think> and return remainder
      3) Fallback to text after </think>
      4) As last resort, return raw (never return empty)
    """
    if not raw:
        return ""

    # 1) Prefer explicit final block
    m = _FINAL_RE.search(raw)
    if m:
        text = m.group(1).strip()
        if text:
            return text

    # 2) Strip <think>...</think>
    text = _THINK_RE.sub("", raw).strip()

    # 3) If stripping nuked everything, try content after </think>
    if not text:
        parts = re.split(r"</think>", raw, flags=re.IGNORECASE)
        if len(parts) > 1:
            text = parts[-1].strip()

    # 4) Never return empty
    return text or raw.strip()

# =========================
# Config + Client
# =========================

@dataclass
class GenConfig:
    model: str = os.getenv("OAI_MODEL", "minimaxai/minimax-m1-80k")
    temperature: float = 1.0
    top_p: float = 0.95
    max_tokens: int = 512
    stop: Optional[List[str]] = None  # e.g., ["</think>"] if needed

class MiniMaxClient:
    """
    Minimal OpenAI-compatible chat client for /chat/completions.
    Tested with Novita base URL.

    Env required:
      - OAI_BASE_URL (e.g., https://api.novita.ai/v3/openai)
      - OAI_API_KEY
    Optional:
      - OAI_MODEL (default set in GenConfig)
    """

    def __init__(self) -> None:
        self.base = (os.getenv("OAI_BASE_URL") or "").rstrip("/")
        self.key = os.getenv("OAI_API_KEY") or ""
        if not self.base or not self.key:
            raise RuntimeError(
                "Missing OAI_BASE_URL or OAI_API_KEY. "
                "Set them in your environment or .env file."
            )

    def chat(self, system: str, user: str, cfg: Optional[GenConfig] = None) -> str:
        cfg = cfg or GenConfig()
        url = f"{self.base}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.key}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": cfg.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": cfg.temperature,
            "top_p": cfg.top_p,
            "max_tokens": cfg.max_tokens,
        }
        if cfg.stop:
            payload["stop"] = cfg.stop

        try:
            resp = requests.post(url, headers=headers, data=json.dumps(payload), timeout=120)
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"Network error calling {url}: {e}")

        if not resp.ok:
            msg = f"HTTP {resp.status_code} from {url}\nBody: {resp.text}"
            if resp.status_code == 401:
                msg += "\nTip: 401 usually means an invalid or missing OAI_API_KEY."
            if resp.status_code == 404:
                msg += "\nTip: 404 can mean wrong base URL (OAI_BASE_URL) or path."
            if resp.status_code == 400:
                msg += "\nTip: 400 often means invalid model name or parameters. Check OAI_MODEL and payload."
            raise RuntimeError(msg)

        data = resp.json()
        try:
            raw = data["choices"][0]["message"]["content"]
        except Exception as e:
            raise RuntimeError(f"Unexpected response schema: {data}") from e

        clean = _strip_thoughts(raw)
        if DEBUG:
            print("\n[DEBUG raw]\n", raw)
            print("\n[DEBUG clean]\n", clean)
        return clean

# =========================
# Long-document helpers
# =========================

def _require_pypdf() -> None:
    if PdfReader is None:
        raise ImportError("pypdf is required. Install with: pip install pypdf")

def extract_pdf_text(path: str, max_pages: Optional[int] = None) -> List[str]:
    _require_pypdf()
    reader = PdfReader(path)
    pages: List[str] = []
    for i, pg in enumerate(reader.pages):
        if max_pages is not None and i >= max_pages:
            break
        try:
            pages.append(pg.extract_text() or "")
        except Exception:
            pages.append("")
    return pages

def build_longdoc_prompt(pages: List[str], question: str, sample_pages: Optional[List[int]] = None) -> str:
    """
    Serialize selected pages into a compact prompt.
    If your provider’s practical context is smaller than 1M, we sample pages.
    """
    if sample_pages is None:
        head = list(range(min(10, len(pages))))
        tail = list(range(max(0, len(pages) - 5), len(pages)))
        sample_pages = sorted(set(head + tail))

    parts: List[str] = [
        "You will answer using ONLY the provided document text. Cite page numbers when possible.",
        "Document pages (format: --- Page i ---\\n<text>):",
    ]
    for i in sample_pages:
        snippet = pages[i][:8000]  # light per-page cap
        parts.append(f"--- Page {i+1} ---\n{snippet}")
    parts.append(f"\nQuestion: {question}\nAnswer:")
    return "\n\n".join(parts)

def run_longdoc_qa(pdf_path: str, question: str, max_tokens: int = 512,
                   system: str = "You are a careful analyst. Do NOT include analysis or <think>. Cite page numbers.") -> str:
    pages = extract_pdf_text(pdf_path)
    prompt = build_longdoc_prompt(pages, question)
    client = MiniMaxClient()
    # Optional stop to cut any leaked reasoning blocks early
    cfg = GenConfig(max_tokens=max_tokens, stop=["</think>"])
    return client.chat(system=system, user=prompt, cfg=cfg)

# =========================
# Reasoning set helpers
# =========================

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items

def run_reasoning_set(path: str,
                      system: str = "You are a meticulous problem solver. Final answer only; no analysis or <think>.",
                      max_tokens: int = 512) -> List[Dict[str, Any]]:
    data = load_jsonl(path)
    client = MiniMaxClient()
    out: List[Dict[str, Any]] = []
    for ex in data:
        q = ex.get("question") or ex.get("prompt") or ""
        ans = client.chat(system=system, user=q, cfg=GenConfig(max_tokens=max_tokens, stop=["</think>"])).strip()
        out.append({"id": ex.get("id"), "question": q, "model_answer": ans, "gold": ex.get("answer")})
        time.sleep(0.2)  # gentle pacing for rate limits
    return out

# =========================
# CLI
# =========================

def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")

    # simple chat
    parser.add_argument("--prompt", type=str, help="User prompt for a one-off chat")
    parser.add_argument("--system", type=str, default="You are helpful and precise. Final answer only; no analysis or <think>.")
    parser.add_argument("--max-tokens", type=int, default=512)

    # longdoc demo
    p_long = sub.add_parser("longdoc")
    p_long.add_argument("--pdf", required=True)
    p_long.add_argument("--question", required=True)
    p_long.add_argument("--max-tokens", type=int, default=600)

    # reasoning demo
    p_reas = sub.add_parser("reason")
    p_reas.add_argument("--data", required=True)
    p_reas.add_argument("--max-tokens", type=int, default=400)

    args = parser.parse_args()

    if args.cmd == "longdoc":
        out = run_longdoc_qa(args.pdf, args.question, max_tokens=args.max_tokens)
        print("\n=== ANSWER ===\n")
        print(out)
        return

    if args.cmd == "reason":
        results = run_reasoning_set(args.data, max_tokens=args.max_tokens)
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return

    if args.prompt:
        client = MiniMaxClient()
        out = client.chat(system=args.system, user=args.prompt, cfg=GenConfig(max_tokens=args.max_tokens, stop=["</think>"]))
        print(out)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()