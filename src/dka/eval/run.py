"""Run the evaluation: every part, baseline and full system, same questions.

    python -m dka.eval.run discover qa compare manager router retrieval search
    python -m dka.eval.run qa --mode full --limit 5
    python -m dka.eval.run qa --defer-judge     # generate now ...
    python -m dka.eval.run --judge-pending      # ... judge later (another model)

Rows go to results/eval/<part>_<mode>.jsonl; finished ids are skipped on a
rerun, so a pause or a crash only delays the run. The LLM cache is off, so
latency and tokens are real.

--defer-judge stores the judge's inputs in each row instead of calling it.
On a single GPU this lets the generator and the judge (two different model
families) run one after the other instead of swapping in and out of memory.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from .. import compare as C
from .. import discover as D
from .. import llm, qa as QA, reviews, router as R, search, stats
from .. import manager as M
from ..catalog import catalog
from ..config import RESULTS_DIR, ROOT
from ..text import normalize_fa, tokens
from . import judge

# EVAL_SPLIT=heldout runs the held-out sets (built after the design was frozen)
_SPLIT = os.environ.get("EVAL_SPLIT", "")
SETS = ROOT / "eval_sets" / _SPLIT if _SPLIT else ROOT / "eval_sets"
OUT = RESULTS_DIR / (f"eval_{_SPLIT}" if _SPLIT else "eval")
DEFER = False
_write = threading.Lock()


def _load(part: str) -> list[dict]:
    return json.loads((SETS / f"{part}.json").read_text(encoding="utf-8"))


def _mentions(text: str, words: list[str]) -> bool:
    t = normalize_fa(text).replace("‌", " ")
    return any(w and normalize_fa(w).replace("‌", " ") in t for w in words)


def _gen_usage(u: dict) -> dict:
    return {k: u.get(k) for k in ("llm_calls", "prompt_tokens", "completion_tokens", "cost_usd",
                                  "queue_s")}


def _json_safe(obj):
    return json.loads(json.dumps(obj, ensure_ascii=False, default=str))


# ------------------------------------------------------------- judge calls

def _judge(row: dict, field: str, fn: str, *args, **kwargs) -> None:
    """Call the judge now, or store the call for --judge-pending."""
    if DEFER:
        row.setdefault("_pending", []).append(
            {"field": field, "fn": fn, "args": _json_safe(list(args)), "kwargs": _json_safe(kwargs)})
        return
    try:
        value = getattr(judge, fn)(*args, **kwargs)
    except Exception as exc:  # the row records why, the run goes on
        value = {"error": str(exc)[:200]}
    _apply(row, field, value)


def _apply(row: dict, field: str, value) -> None:
    row[field] = value
    if field == "relevance" and isinstance(value, list):
        k = row.get("k_eval", 5)
        row[f"p_at_{k}"] = round(sum(value) / k, 3)
    if field == "support_labels" and isinstance(value, list) and value:
        row["citation_support"] = round(sum(value) / len(value), 3)
    if field == "judge" and row.get("_compare"):
        _compare_outcome(row)


# ------------------------------------------------------------------ discover

def _product_line(p: dict) -> str:
    return f"{p['title']} | دسته: {p['category']} | قیمت: {p['price_toman']} تومان"


def eval_discover(q: dict, mode: str) -> dict:
    out = D.recommend(q["query"], mode=mode)
    prods = out["products"][:5]
    gold, cat = q["gold"], catalog()
    row = {"id": q["id"], "mode": mode, "query": q["query"], "latency_s": out["latency_s"],
           **_gen_usage(out["usage"]), "n": len(prods), "k_eval": 5,
           "products": [{"id": p["product_id"], "title": p["title"], "price_toman": p["price_toman"],
                         "rec_pct": p["rec_pct"], "satisfaction": p["satisfaction"]} for p in prods],
           "constraints": out.get("constraints")}
    checks = {}
    if gold.get("price_max_toman"):
        checks["price"] = [p["price_toman"] is not None and p["price_toman"] <= gold["price_max_toman"] for p in prods]
    if gold.get("brand"):
        checks["brand"] = [p["brand"] == gold["brand"] for p in prods]
    if gold.get("budget") == "low":
        # same definition for both systems: at or below the category median price
        checks["budget"] = [float(cat.at[p["product_id"], "price_pct_in_category"]) <= 50 for p in prods]
    row["constraint_checks"] = checks
    row["constraints_ok"] = [all(v[i] for v in checks.values()) for i in range(len(prods))] if checks else None
    sats = [p["satisfaction"] for p in prods]
    row["mean_satisfaction"] = round(sum(sats) / len(sats), 3) if sats else None
    row["mean_rec_pct"] = round(sum(p["rec_pct"] or 0 for p in prods) / len(prods), 1) if prods else None
    _judge(row, "relevance", "relevance", q["query"], [_product_line(p) for p in prods],
           "مرتبط یعنی همان نوع کالایی است که کاربر خواسته و برای کاربرد گفته‌شده مناسب است؛ شرط قیمت و برند را اینجا نادیده بگیر.")
    return row


def eval_search(q: dict, mode: str) -> dict:
    """Product search only (no query understanding, no satisfaction ranking)."""
    hits = search.search(q["query"], top=5, mode=mode)
    cat = catalog()
    lines = [f"{cat.at[p, 'title']} | دسته: {cat.at[p, 'category1']}" for p, _ in hits]
    row = {"id": q["id"], "mode": mode, "k_eval": 5}
    _judge(row, "relevance", "relevance", q["query"], lines,
           "مرتبط یعنی همان نوع کالایی است که کاربر خواسته؛ قیمت و برند را نادیده بگیر.")
    return row


# ------------------------------------------------------------------------ qa

def eval_qa(q: dict, mode: str) -> dict:
    out = QA.answer(q["product_id"], q["question"], mode=mode)
    text = out["answer"] + " " + " ".join(p["text"] for p in out["points"]) + " " + (out.get("verdict") or "")
    row = {"id": q["id"], "mode": mode, "type": q["type"], "question": q["question"],
           "answer": text.strip(), "latency_s": out["latency_s"], **_gen_usage(out["usage"]),
           "number_precision": out["checks"]["numbers"]["number_precision"],
           "unsupported_numbers": out["checks"]["numbers"]["unsupported"],
           "citations": out["checks"]["citations"]["citations"],
           "citation_precision": out["checks"]["citations"]["citation_precision"],
           "n_points": len(out["points"])}
    gold = q["gold"]
    if q["type"] == "praise" and gold["top_praised"]:
        row["key_aspect_ok"] = _mentions(text, [gold["top_praised"][0].split()[0]])
    if q["type"] == "complaints" and gold["top_complained"]:
        row["key_aspect_ok"] = _mentions(text, [gold["top_complained"][0].split()[0]])
    facts = {"product": out["facts"], "reviews": [e["text"] for e in out["evidence"]]}
    _judge(row, "judge", "quality", q["question"], facts, text, "یک خریدار")
    if mode == "full" and out["points"]:
        texts = {e["comment_id"]: e["text"] for e in out["evidence"]}
        _judge(row, "support_labels", "support", out["points"], texts)
    return row


def eval_retrieval(q: dict, mode: str) -> dict:
    """Review retrieval only (no generation): precision@8 per retriever."""
    pid = q["product_id"]
    ids = reviews.rank(q["question"], pid, mode=mode)[:8]
    rows = reviews.rows(pid, ids)
    row = {"id": q["id"], "mode": mode, "k_eval": 8, "ids": [int(i) for i in ids]}
    _judge(row, "relevance", "relevance", q["question"], list(rows["text"]),
           f"موارد نظرهای خریداران محصول «{q['title']}» هستند. مرتبط یعنی نظر به پاسخ این سؤال کمک می‌کند.")
    return row


# ------------------------------------------------------------------- compare

def eval_compare(q: dict, mode: str) -> dict:
    out = C.compare(q["products"], q["question"], mode=mode)
    ids = out["product_ids"]
    row = {"id": q["id"], "type": q["type"], "mode": mode, "question": out["question"],
           "answer": out["answer"], "latency_s": out["latency_s"], **_gen_usage(out["usage"]),
           "number_precision": out["checks"]["numbers"]["number_precision"],
           "unsupported_numbers": out["checks"]["numbers"]["unsupported"],
           "citation_precision": out["checks"]["citations"]["citation_precision"],
           "citations": out["checks"]["citations"]["citations"],
           "_compare": {"ids": ids, "gold": q["gold"]}}
    if mode == "full":
        choice = out["inference"].get("better_choice")
        row["chosen"] = int(choice) if str(choice).isdigit() and int(choice) in ids else None
        row["confidence"] = out["inference"].get("confidence")
    _judge(row, "judge", "quality", out["question"],
           {"products": out["facts"], "computed_verdict": out.get("verdict"), "reviews": out["evidence"]},
           out["answer"], "یک خریدار")
    if mode == "full" or not DEFER:
        _compare_outcome(row)
    return row


def _compare_outcome(row: dict) -> None:
    info, j = row["_compare"], row.get("judge") or {}
    ids, gold = info["ids"], info["gold"]
    if row["mode"] == "baseline":  # the judge reads which product the free text chose
        c = j.get("chosen") if isinstance(j, dict) else None
        row["chosen"] = ids[c - 1] if isinstance(c, int) and 1 <= c <= len(ids) else None
    chosen = row.get("chosen")
    if row["type"] == "clear":
        row["winner_ok"] = chosen == gold["winner"]
    elif row["type"] == "close":
        row["no_overclaim"] = chosen is None or row.get("confidence") in ("low", "medium")
    elif row["type"] == "sparse":
        row["flags_weak_data"] = bool(re.search(
            r"⚠|کم بودن|تعداد کم|نظرهای کم|نظر کمی|داده‌ی کم|داده کم|کافی نیست|محدود|قابل اتکا نیست",
            row["answer"])) or row.get("confidence") == "low"


# ------------------------------------------------------------------- manager

_TREND = {"up": ["افزایش", "بهبود", "بیشتر شده", "بالا رفته", "رشد", "بهتر شده"],
          "down": ["کاهش", "افت", "بدتر شده", "پایین آمده", "کمتر شده"],
          "flat": ["ثابت", "تغییر چندانی", "پایدار", "تقریباً یکسان", "نوسان"]}


_GENERIC_TITLE = set(tokens("ادو تویلت پرفیوم ادکلن عطر مردانه زنانه مدل کد حجم میلی لیتر گرم عددی بسته "
                            "سایز رنگ طرح مناسب انواع پوست مو"))


def key_fact_ok(q: dict, answer: str) -> bool:
    g = q["gold"]
    if q["intent"] in ("complaints", "praises"):
        return _mentions(answer, [g["top_aspects"][0].split()[0]])
    if q["intent"] == "brands":
        return bool(g["best_brand"]) and _mentions(answer, [g["best_brand"]])
    if q["intent"] == "trend":
        return _mentions(answer, _TREND[g["direction"]])
    # A product counts as named when two of its distinctive title words appear
    # (answers shorten "ادو تویلت مردانه ژاک بوگارت مدل Silver Scent" to "ژاک بوگارت Silver Scent").
    said = set(tokens(answer))
    for title in g["top_titles"]:
        words = [w for w in tokens(title) if w not in _GENERIC_TITLE and not w.isdigit()]
        if len([w for w in words if w in said]) >= min(2, len(words)):
            return True
    return False


def eval_manager(q: dict, mode: str) -> dict:
    out = M.ask(q["question"], mode=mode, category=q["category"] if mode == "baseline" else None)
    row = {"id": q["id"], "mode": mode, "intent": q["intent"], "question": q["question"],
           "answer": out["answer"], "latency_s": out["latency_s"], **_gen_usage(out["usage"])}
    if out.get("checks"):
        row["number_precision"] = out["checks"]["numbers"]["number_precision"]
        row["unsupported_numbers"] = out["checks"]["numbers"]["unsupported"]
    if mode == "full":
        r = out["routing"]
        row.update(intent_ok=r["intent"] == q["intent"], router=r.get("router"),
                   category_ok=(r["category"] == q["category"]) if q["intent"] != "unsupported" else None)
    if q["intent"] == "unsupported":
        row["refused_ok"] = out.get("results") is None if mode == "full" else None
        return row
    row["key_fact_ok"] = key_fact_ok(q, out["answer"]) and (mode == "baseline" or
                                                           (row["intent_ok"] and row["category_ok"]))
    _judge(row, "judge", "quality", q["question"], M.analyse(q["intent"], q["category"]),
           out["answer"], "یک مدیر دسته‌ی محصول")
    return row


# -------------------------------------------------------------------- router

def eval_router(q: dict, mode: str) -> dict:
    llm.reset()
    r = R.route(q["message"], use_llm=(mode == "full"))
    return {"id": q["id"], "mode": mode, "gold": q["task"], "pred": r["task"], "router": r["router"],
            "ok": r["task"] == q["task"], **_gen_usage(llm.usage())}


# ---------------------------------------------------------------------- run

PARTS = {
    "discover": ("discover", eval_discover, ["baseline", "full"]),
    "search": ("discover", eval_search, ["bm25", "dense", "hybrid"]),
    "qa": ("qa", eval_qa, ["baseline", "full"]),
    "retrieval": ("qa", eval_retrieval, ["bm25", "dense", "hybrid"]),
    "compare": ("compare", eval_compare, ["baseline", "full"]),
    "manager": ("manager", eval_manager, ["baseline", "full"]),
    "router": ("router", eval_router, ["rules", "full"]),
}


def run(part: str, mode: str, limit: int | None = None, workers: int = 4) -> None:
    set_name, fn, _ = PARTS[part]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{part}_{mode}.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(l)["id"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [q for q in _load(set_name)[:limit] if q["id"] not in done]

    def one(q):
        llm.reset()
        return fn(q, mode)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one, q): q for q in todo}
        for fut in as_completed(futures):
            q = futures[fut]
            try:
                row = fut.result()
            except Exception as exc:
                print(f"{part}/{mode} {q['id']}: FAILED {str(exc)[:160]}", flush=True)
                continue
            with _write, path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            print(f"{part}/{mode} {q['id']}: ok", flush=True)


def judge_pending(workers: int = 2) -> None:
    """Run every stored judge call, then rewrite the files."""
    for path in sorted(OUT.glob("*.jsonl")):
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        todo = [r for r in rows if r.get("_pending")]
        if not todo:
            continue

        def one(row):
            for call in row["_pending"]:
                try:
                    value = getattr(judge, call["fn"])(*call["args"], **call["kwargs"])
                except Exception as exc:
                    value = {"error": str(exc)[:200]}
                _apply(row, call["field"], value)
            row.pop("_pending")
            return row

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(one, todo))
        path.write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows),
                        encoding="utf-8")
        print(f"judged {len(todo)} rows in {path.name}", flush=True)


def main() -> None:
    global DEFER
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="*", help=" ".join(PARTS))
    ap.add_argument("--mode")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--defer-judge", action="store_true")
    ap.add_argument("--judge-pending", action="store_true")
    args = ap.parse_args()
    llm.enable_cache(False)
    if args.judge_pending:
        judge_pending(args.workers)
        return
    unknown = [p for p in args.parts if p not in PARTS]
    if unknown:
        ap.error(f"unknown parts {unknown}; choose from {list(PARTS)}")
    DEFER = args.defer_judge
    stats.comments()  # load once before the threads start
    catalog()
    for part in args.parts:
        for mode in ([args.mode] if args.mode else PARTS[part][2]):
            run(part, mode, args.limit, args.workers)


if __name__ == "__main__":
    main()
