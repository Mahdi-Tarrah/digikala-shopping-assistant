"""Human check of the LLM judge.

    python -m dka.eval.human sheet       # -> results/human/sheet.csv (blind, shuffled)
    (a person fills the empty columns in Excel or any spreadsheet)
    python -m dka.eval.human score       # -> results/human/agreement.json

The sheet holds 40 answers (20 baseline, 20 full; QA, compare and manager),
shuffled, without the system name. Each row shows the question, the facts
the system had and the answer. The rater gives usefulness and faithfulness
from 1 to 5. `score` reports, per metric, the Spearman correlation between
human and judge, the share within one point, and the human means of
baseline vs full, so the judge-based comparison can be confirmed or not.
"""

from __future__ import annotations

import csv
import json
import random
import sys

from scipy.stats import spearmanr

from ..config import RESULTS_DIR
from .run import OUT, SETS

DIR = RESULTS_DIR / "human"
PARTS = ["qa", "compare", "manager"]
COLUMNS = ["row", "question", "facts", "answer", "usefulness_1_5", "faithfulness_1_5", "note"]


def _rows(name: str) -> list[dict]:
    path = OUT / f"{name}.jsonl"
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.exists() else []


def _facts(part: str, row: dict) -> str:
    """What a rater needs to judge faithfulness, computed from the data."""
    q = {x["id"]: x for x in json.loads((SETS / f"{part}.json").read_text(encoding="utf-8"))}[row["id"]]
    if part == "manager":
        from ..manager import analyse
        res = analyse(q["intent"], q["category"]) if q["intent"] != "unsupported" else {}
        res.pop("overview", None)
        return json.dumps(res, ensure_ascii=False)[:3000]
    if part == "qa":
        from ..qa import facts
        return json.dumps(facts(q["product_id"]), ensure_ascii=False)[:3000]
    from ..compare import product_facts
    return json.dumps([product_facts(p) for p in q["products"]], ensure_ascii=False)[:3000]


def sheet(n_per_mode: int = 20, seed: int = 11) -> None:
    rng = random.Random(seed)
    picked = []
    for mode in ("baseline", "full"):
        pool = [(part, r) for part in PARTS for r in _rows(f"{part}_{mode}")
                if isinstance(r.get("judge"), dict) and "faithfulness" in r["judge"]]
        picked += rng.sample(pool, min(n_per_mode, len(pool)))
    rng.shuffle(picked)
    DIR.mkdir(parents=True, exist_ok=True)
    key = []
    with (DIR / "sheet.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for i, (part, r) in enumerate(picked, 1):
            w.writerow([i, r.get("question", ""), _facts(part, r), r["answer"], "", "", ""])
            key.append({"row": i, "part": part, "mode": r["mode"], "id": r["id"],
                        "judge_usefulness": r["judge"].get("usefulness"),
                        "judge_faithfulness": r["judge"].get("faithfulness")})
    (DIR / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {len(picked)} rows to {DIR / 'sheet.csv'}")


def score() -> dict:
    key = {k["row"]: k for k in json.loads((DIR / "key.json").read_text(encoding="utf-8"))}
    with (DIR / "sheet.csv").open(encoding="utf-8-sig") as f:
        filled = [r for r in csv.DictReader(f) if r["usefulness_1_5"].strip() and r["faithfulness_1_5"].strip()]
    out: dict = {"rated_rows": len(filled)}
    for metric in ("usefulness", "faithfulness"):
        human = [int(r[f"{metric}_1_5"]) for r in filled]
        judge = [key[int(r["row"])][f"judge_{metric}"] for r in filled]
        rho = spearmanr(human, judge)[0] if len(filled) >= 5 else None
        by_mode = {m: [h for h, r in zip(human, filled) if key[int(r["row"])]["mode"] == m]
                   for m in ("baseline", "full")}
        out[metric] = {"spearman": None if rho is None else round(float(rho), 3),
                       "within_one_point": round(sum(abs(h - j) <= 1 for h, j in zip(human, judge)) / max(len(filled), 1), 3),
                       "human_mean": {m: round(sum(v) / len(v), 2) for m, v in by_mode.items() if v}}
    (DIR / "agreement.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["sheet"]:
        sheet()
    elif sys.argv[1:] == ["score"]:
        print(json.dumps(score(), ensure_ascii=False, indent=1))
    else:
        print(__doc__)
