"""How far can the LLM judge be trusted? Two checks without new labels.

1. Judge vs code. Rows whose answer contains a number that is NOT in the
   data (found by grounding.py) should get a lower faithfulness score than
   rows whose numbers all match. If the judge cannot see that difference,
   its faithfulness score is not worth much.
2. Judge vs a second judge from another model family on the same answers
   (Spearman correlation and share of scores within one point). The second
   judge is the generator's family, so its scores also show self-preference.

Run: python -m dka.eval.judge_check   -> results/judge_check.json
"""

from __future__ import annotations

import json
import random

from scipy.stats import spearmanr

from .. import llm
from ..config import RESULTS_DIR
from . import judge
from .run import OUT

PARTS = ["qa_baseline", "qa_full", "compare_baseline", "compare_full", "manager_baseline", "manager_full"]


def _rows():
    for part in PARTS:
        path = OUT / f"{part}.jsonl"
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                if isinstance(r.get("judge"), dict) and isinstance(r["judge"].get("faithfulness"), int):
                    yield part, r


def main(n_second: int = 36) -> dict:
    rows = list(_rows())
    bad = [r["judge"]["faithfulness"] for _, r in rows if r.get("unsupported_numbers")]
    good = [r["judge"]["faithfulness"] for _, r in rows
            if r.get("number_precision") == 1.0 and not r.get("unsupported_numbers")]
    out = {"judge_vs_code": {
        "answers_with_unsupported_numbers": len(bad),
        "mean_faithfulness_when_numbers_wrong": round(sum(bad) / len(bad), 2) if bad else None,
        "answers_with_all_numbers_right": len(good),
        "mean_faithfulness_when_numbers_right": round(sum(good) / len(good), 2) if good else None}}

    # Second judge on a balanced random sample (baseline and full answers).
    rng = random.Random(7)
    sample = rng.sample(rows, min(n_second, len(rows)))
    first, second, by_mode = [], [], {"baseline": [], "full": []}
    for part, r in sample:
        try:
            j2 = judge.quality(r.get("question", ""), {"note": "same facts as the first judge"},
                               r["answer"], "یک کاربر", model=llm.CHAT_MODEL)
        except Exception:
            continue
        if not isinstance(j2.get("usefulness"), int):
            continue
        a = r["judge"]["relevance"] + r["judge"]["usefulness"]
        b = j2["relevance"] + j2["usefulness"]
        first.append(a)
        second.append(b)
        by_mode["full" if part.endswith("full") else "baseline"].append((a, b))
    if len(first) >= 5:
        rho, p = spearmanr(first, second)
        out["second_judge"] = {
            "model_first": llm.JUDGE_MODEL, "model_second": llm.CHAT_MODEL, "n": len(first),
            "spearman_relevance_plus_usefulness": round(float(rho), 3), "p_value": float(p),
            "within_one_point": round(sum(abs(x - y) <= 1 for x, y in zip(first, second)) / len(first), 3),
            "mean_first": {m: round(sum(a for a, _ in v) / len(v), 2) for m, v in by_mode.items() if v},
            "mean_second": {m: round(sum(b for _, b in v) / len(v), 2) for m, v in by_mode.items() if v}}
    (RESULTS_DIR / "judge_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=1))
