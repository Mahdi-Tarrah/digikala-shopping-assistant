"""Print the README evaluation tables from results/summary.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

NAME = sys.argv[1] if len(sys.argv) > 1 else "summary.json"  # or summary_heldout.json
S = json.loads((Path(__file__).resolve().parents[1] / "results" / NAME).read_text(encoding="utf-8"))


def f(x, kind="num"):
    if x is None:
        return "–"
    if kind == "pct":
        return f"{100 * x:.0f}%"
    if kind == "s":
        return f"{x:.1f} s"
    if kind == "int":
        return f"{x:,.0f}"
    if kind == "usd":
        return f"${x * 1000:.2f}"
    return f"{x:.2f}"


def table(part, rows):
    b, u = S[part]["baseline"], S[part]["full"]
    out = ["| Metric | Baseline | Full system |", "|---|---|---|"]
    for label, key, kind in rows:
        bv, uv = b.get(key), u.get(key)
        out.append(f"| {label} | {f(bv, kind)} | **{f(uv, kind)}** |")
    return "\n".join(out)


COMMON = [("Judge: relevance (1–5)", "judge_relevance", "num"),
          ("Judge: usefulness (1–5)", "judge_usefulness", "num"),
          ("Judge: faithfulness (1–5)", "judge_faithfulness", "num"),
          ("Latency p50", "latency_p50_s", "s"), ("Latency p95", "latency_p95_s", "s"),
          ("Tokens in / answer", "prompt_tokens", "int"), ("Tokens out / answer", "completion_tokens", "int"),
          ("Cost per 1,000 answers", "cost_usd", "usd")]

print("### Discover\n")
print(table("discover", [("Relevant products in top 5 (judge)", "precision_at_5", "pct"),
                         ("Returned products meeting price / brand / budget", "constraint_pass", "pct"),
                         ("Mean recommendation share of results", "mean_rec_pct", "num"),
                         ("Mean Wilson satisfaction of results", "mean_wilson", "num")] + COMMON[3:]))
print("\n### Ask about a product\n")
print(table("qa", [("Valid citations (code)", "citation_precision", "pct"),
                   ("Cited reviews really support the point (judge)", "citation_support", "pct"),
                   ("Numbers found in the data (code)", "number_precision", "pct"),
                   ("Top aspect from the data mentioned", "key_aspect", "pct")] + COMMON))
print("\n### Compare\n")
print(table("compare", [("Right winner on clear pairs", "winner_ok", "pct"),
                        ("No confident winner on near ties", "no_overclaim", "pct"),
                        ("Warns when one product has almost no reviews", "flags_weak_data", "pct"),
                        ("Valid citations (code)", "citation_precision", "pct"),
                        ("Numbers found in the data (code)", "number_precision", "pct")] + COMMON))
print("\n### Manager analytics\n")
print(table("manager", [("Right analysis chosen", "intent_ok", "pct"), ("Right category", "category_ok", "pct"),
                        ("Refuses questions the data cannot answer", "refused_ok", "pct"),
                        ("Key finding from the data stated", "key_fact_ok", "pct"),
                        ("Numbers found in the data (code)", "number_precision", "pct")] + COMMON))
for part, k in (("search", "precision_at_5"), ("retrieval", "precision_at_8")):
    if part not in S:
        continue
    print(f"\n### {part}\n")
    print("| " + " | ".join(S[part]) + " |")
    print("|" + "---|" * len(S[part]))
    print("| " + " | ".join(f(S[part][m][k], "pct") for m in S[part]) + " |")
print("\nrouter", json.dumps(S.get("router"), indent=1))
