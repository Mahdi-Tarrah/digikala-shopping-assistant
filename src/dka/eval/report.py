"""Summarise every evaluation run into results/summary.json and results/SUMMARY.md.

Run: python -m dka.eval.report
"""

from __future__ import annotations

import json
import statistics as st

from ..config import RESULTS_DIR
from .run import OUT


def _rows(name: str) -> list[dict]:
    path = OUT / f"{name}.jsonl"
    if not path.exists():
        return []
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            rows[r["id"]] = r  # a rerun of an id replaces the older row
    return list(rows.values())


def _mean(vals):
    vals = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return round(st.mean(vals), 6) if vals else None


def _rate(vals):
    vals = [bool(v) for v in vals if v is not None]
    return round(sum(vals) / len(vals), 3) if vals else None


def _lat(rows):
    # End-to-end time minus the wait for the free tier's rate limit.
    vals = sorted(r["latency_s"] - (r.get("queue_s") or 0) for r in rows
                  if isinstance(r.get("latency_s"), (int, float)))
    if not vals:
        return None, None
    return round(st.median(vals), 2), round(vals[min(len(vals) - 1, int(0.95 * len(vals)))], 2)


def _judge(rows, key):
    return _mean([r.get("judge", {}).get(key) for r in rows if isinstance(r.get("judge"), dict)])


def _common(rows) -> dict:
    p50, p95 = _lat(rows)
    return {"n": len(rows), "latency_p50_s": p50, "latency_p95_s": p95,
            "llm_calls": _mean([r.get("llm_calls") for r in rows]),
            "prompt_tokens": _mean([r.get("prompt_tokens") for r in rows]),
            "completion_tokens": _mean([r.get("completion_tokens") for r in rows]),
            "cost_usd": _mean([r.get("cost_usd") for r in rows]),
            "judge_relevance": _judge(rows, "relevance"), "judge_usefulness": _judge(rows, "usefulness"),
            "judge_faithfulness": _judge(rows, "faithfulness")}


def summarise() -> dict:
    s: dict = {}
    for mode in ("baseline", "full"):
        r = _rows(f"discover_{mode}")
        if r:
            s.setdefault("discover", {})[mode] = {
                **_common(r), "precision_at_5": _mean([x["p_at_5"] for x in r]),
                "constraint_pass": _rate([ok for x in r if x.get("constraints_ok") for ok in x["constraints_ok"]]),
                "mean_rec_pct": _mean([x["mean_rec_pct"] for x in r]),
                "mean_wilson": _mean([x["mean_satisfaction"] for x in r])}
        r = _rows(f"qa_{mode}")
        if r:
            s.setdefault("qa", {})[mode] = {
                **_common(r), "number_precision": _mean([x.get("number_precision") for x in r]),
                "citation_precision": _mean([x.get("citation_precision") for x in r]),
                "citation_support": _mean([x.get("citation_support") for x in r]),
                "key_aspect": _rate([x.get("key_aspect_ok") for x in r])}
        r = _rows(f"compare_{mode}")
        if r:
            s.setdefault("compare", {})[mode] = {
                **_common(r), "winner_ok": _rate([x.get("winner_ok") for x in r]),
                "no_overclaim": _rate([x.get("no_overclaim") for x in r]),
                "flags_weak_data": _rate([x.get("flags_weak_data") for x in r]),
                "number_precision": _mean([x.get("number_precision") for x in r]),
                "citation_precision": _mean([x.get("citation_precision") for x in r])}
        r = _rows(f"manager_{mode}")
        if r:
            s.setdefault("manager", {})[mode] = {
                **_common(r), "intent_ok": _rate([x.get("intent_ok") for x in r]),
                "category_ok": _rate([x.get("category_ok") for x in r]),
                "refused_ok": _rate([x.get("refused_ok") for x in r]),
                "key_fact_ok": _rate([x.get("key_fact_ok") for x in r]),
                "number_precision": _mean([x.get("number_precision") for x in r]),
                "rules_share": _rate([x.get("router") == "rules" for x in r if "router" in x])}
    for mode in ("bm25", "dense", "hybrid"):
        r = _rows(f"search_{mode}")
        if r:
            s.setdefault("search", {})[mode] = {"precision_at_5": _mean([x["p_at_5"] for x in r]), "n": len(r)}
        r = _rows(f"retrieval_{mode}")
        if r:
            s.setdefault("retrieval", {})[mode] = {"precision_at_8": _mean([x["p_at_8"] for x in r]), "n": len(r)}
    for mode in ("rules", "full"):
        r = _rows(f"router_{mode}")
        if r:
            covered = [x for x in r if x["router"] == "rules"]
            s.setdefault("router", {})[mode] = {
                "n": len(r), "accuracy": _rate([x["ok"] for x in r]),
                "rules_coverage": _rate([x["router"] == "rules" for x in r]),
                "rules_accuracy": _rate([x["ok"] for x in covered]),
                "llm_calls": sum(x.get("llm_calls") or 0 for x in r)}
    rec = RESULTS_DIR / "recommend"
    if rec.exists():
        s["recommend"] = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in rec.glob("*.json")}
    extra = RESULTS_DIR / "extra.json"
    if extra.exists():
        s.update(json.loads(extra.read_text(encoding="utf-8")))
    name = "summary_heldout.json" if OUT.name.endswith("heldout") else "summary.json"
    (RESULTS_DIR / name).write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    return s


if __name__ == "__main__":
    print(json.dumps(summarise(), ensure_ascii=False, indent=1))
