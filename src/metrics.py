from __future__ import annotations
from typing import List, Tuple

def normalize_text(s: str) -> str:
    return " ".join((s or "").strip().lower().split())

def _lcs(X: List[str], Y: List[str]) -> int:
    m, n = len(X), len(Y)
    dp = [[0]*(n+1) for _ in range(m+1)]
    for i in range(m):
        for j in range(n):
            if X[i] == Y[j]:
                dp[i+1][j+1] = dp[i][j] + 1
            else:
                dp[i+1][j+1] = max(dp[i][j+1], dp[i+1][j])
    return dp[m][n]

def rouge_l(pred: str, ref: str) -> float:
    p_tokens = normalize_text(pred).split()
    r_tokens = normalize_text(ref).split()
    if not p_tokens or not r_tokens: return 0.0
    lcs = _lcs(p_tokens, r_tokens)
    prec = lcs / len(p_tokens)
    rec = lcs / len(r_tokens)
    if prec + rec == 0: return 0.0
    beta2 = 1.2**2
    return ((1 + beta2) * prec * rec) / (rec + beta2 * prec)

def _try_float(s: str):
    try:
        return float(s)
    except Exception:
        return None

def exact_match_smart(pred: str, gold: str) -> float:
    """Exact match with small conveniences:
       - numeric: 42 vs 42.0
       - yes/no normalization
       - plain lowercase/spacing normalization
    """
    p = normalize_text(pred)
    g = normalize_text(gold)

    # yes/no normalization
    yn = {"y":"yes","yes":"yes","n":"no","no":"no"}
    if p in yn and g in yn:
        return 1.0 if yn[p] == yn[g] else 0.0

    # numeric normalization
    pf = _try_float(p); gf = _try_float(g)
    if pf is not None and gf is not None:
        return 1.0 if abs(pf - gf) < 1e-9 else 0.0

    # fallback: normalized string equality
    return 1.0 if p == g else 0.0