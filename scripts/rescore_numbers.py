"""Recompute the number check of stored answers after a grounding rule change."""

import json

from dka import compare, manager, qa
from dka.eval.run import OUT, SETS
from dka.grounding import number_grounding


def facts_for(part, q):
    if part == "qa":
        return qa.facts(q["product_id"])
    if part == "manager":
        return manager.analyse(q["intent"], q["category"]) if q["intent"] != "unsupported" else None
    f = [compare.product_facts(p) for p in q["products"]]
    return {"products": f, "verdict": compare.computed_verdict(f)}


# Comparison answers include a table rendered by code, so they are re-run
# instead of rescored (the pipeline checks only the model-written text).
for part in ("qa", "manager"):
    qs = {q["id"]: q for q in json.loads((SETS / f"{part}.json").read_text(encoding="utf-8"))}
    for mode in ("baseline", "full"):
        path = OUT / f"{part}_{mode}.jsonl"
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        for r in rows:
            facts = facts_for(part, qs[r["id"]])
            if facts is None or "number_precision" not in r:
                continue
            if part == "manager" and mode == "baseline":  # baseline is checked against every analysis
                q = qs[r["id"]]
                facts = {i: manager.analyse(i, q["category"]) for i in manager.INTENTS}
            g = number_grounding(r["answer"], facts)
            r["number_precision"], r["unsupported_numbers"] = g["number_precision"], g["unsupported"]
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + chr(10) for r in rows), encoding="utf-8")
        print(part, mode, "rescored")
