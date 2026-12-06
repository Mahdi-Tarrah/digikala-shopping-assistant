"""Recompute key_fact_ok of stored manager answers after a check change."""

import json
import os

from dka.config import RESULTS_DIR, ROOT
from dka.eval.run import key_fact_ok

for split, sets in (("eval", ROOT / "eval_sets"), ("eval_heldout", ROOT / "eval_sets" / "heldout")):
    qs = {q["id"]: q for q in json.loads((sets / "manager.json").read_text(encoding="utf-8"))}
    for mode in ("baseline", "full"):
        path = RESULTS_DIR / split / f"manager_{mode}.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        for r in rows:
            q = qs[r["id"]]
            if q["intent"] == "unsupported":
                continue
            ok = key_fact_ok(q, r["answer"])
            r["key_fact_ok"] = ok if mode == "baseline" else (ok and r.get("intent_ok") and r.get("category_ok"))
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + chr(10) for r in rows), encoding="utf-8")
        print(split, mode, sum(bool(r.get("key_fact_ok")) for r in rows), "/", sum("key_fact_ok" in r for r in rows))
