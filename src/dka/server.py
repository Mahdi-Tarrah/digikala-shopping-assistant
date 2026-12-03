"""Web app: JSON API + the single-page interface in web/.

Run: python -m dka.server   then open http://127.0.0.1:8000

Every tool endpoint accepts optional headers that switch the language model
for that request only, so anyone can use the tools with their own API:

    X-LLM-Base-URL: https://api.openai.com/v1   (any OpenAI-compatible endpoint)
    X-LLM-Key:      sk-...                      (never logged or stored)
    X-LLM-Model:    gpt-4o-mini
    X-LLM-RPM:      requests per minute allowed by that endpoint (optional)
"""

from __future__ import annotations

import json
import threading
import time

import numpy as np
import pandas as pd
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from openai import OpenAI
from pydantic import BaseModel

from . import compare, discover, llm, manager, qa, router, stats
from .catalog import catalog
from .config import RESULTS_DIR, ROOT

WEB = ROOT / "web"
app = FastAPI(title="Digikala shopping assistant",
              description="Discover, review QA, comparison, manager analytics and recommendation "
                          "prediction over 6.1M Persian reviews.")
llm.enable_cache(True)
_ready = {"data": False, "search": False}


def _clean(obj):
    """Make numpy / pandas values JSON-safe."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, pd.DataFrame):
        return _clean(obj.to_dict(orient="records"))
    if obj is pd.NA or (isinstance(obj, float) and obj != obj):
        return None
    return obj


def _warm() -> None:
    stats.comments(); stats.products(); catalog()
    _ready["data"] = True
    from . import search
    search.bm25()
    if search.VEC_PATH.exists():
        search.vectors()
        from . import embed
        embed.model()
    _ready["search"] = True


threading.Thread(target=_warm, daemon=True).start()


class Discover(BaseModel):
    query: str
    k: int | None = None


class Ask(BaseModel):
    product_id: int
    question: str


class Compare(BaseModel):
    product_ids: list[int]
    question: str = ""


class Manager(BaseModel):
    question: str


class Predict(BaseModel):
    text: str


class Chat(BaseModel):
    message: str
    product_ids: list[int] = []


class LLMTest(BaseModel):
    base_url: str
    api_key: str = ""
    model: str = ""


def _run(headers: dict, fn, *args, **kwargs):
    if not _ready["data"]:
        raise HTTPException(503, "loading data, try again in a few seconds")
    rpm = headers.get("rpm")
    try:
        with llm.use(headers.get("url") or None, headers.get("key") or None,
                     headers.get("model") or None, int(rpm) if rpm and str(rpm).isdigit() else 0):
            out = fn(*args, **kwargs)
        if headers.get("url") or headers.get("model"):
            out["llm"] = {"base_url": headers.get("url") or "server default",
                          "model": headers.get("model") or llm.CHAT_MODEL}
        return JSONResponse(_clean(out))
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:  # e.g. a wrong key or model on the user's endpoint
        raise HTTPException(502, f"{type(exc).__name__}: {str(exc)[:300]}") from exc


def _h(url, key, model, rpm) -> dict:
    return {"url": url, "key": key, "model": model, "rpm": rpm}


@app.get("/api/status")
def status():
    return {**_ready, "model": llm.CHAT_MODEL}


@app.get("/api/products")
def products(q: str, limit: int = 8):
    if not _ready["data"]:
        raise HTTPException(503, "loading")
    hits = stats.find_products(q, limit=limit)
    return _clean([{"product_id": int(pid), "title": r["title_fa"], "brand": r["Brand"],
                    "n_reviews": int(r["n_comments"]),
                    "price_toman": None if pd.isna(r["Price"]) else int(r["Price"] // 10)}
                   for pid, r in hits.iterrows()])


@app.post("/api/discover")
def api_discover(body: Discover, x_llm_base_url: str | None = Header(None),
                 x_llm_key: str | None = Header(None), x_llm_model: str | None = Header(None),
                 x_llm_rpm: str | None = Header(None)):
    return _run(_h(x_llm_base_url, x_llm_key, x_llm_model, x_llm_rpm),
                discover.recommend, body.query, k=body.k)


@app.post("/api/qa")
def api_qa(body: Ask, x_llm_base_url: str | None = Header(None),
           x_llm_key: str | None = Header(None), x_llm_model: str | None = Header(None),
           x_llm_rpm: str | None = Header(None)):
    return _run(_h(x_llm_base_url, x_llm_key, x_llm_model, x_llm_rpm),
                qa.answer, body.product_id, body.question)


@app.post("/api/compare")
def api_compare(body: Compare, x_llm_base_url: str | None = Header(None),
                x_llm_key: str | None = Header(None), x_llm_model: str | None = Header(None),
                x_llm_rpm: str | None = Header(None)):
    return _run(_h(x_llm_base_url, x_llm_key, x_llm_model, x_llm_rpm),
                compare.compare, body.product_ids[:3], body.question)


@app.post("/api/manager")
def api_manager(body: Manager, x_llm_base_url: str | None = Header(None),
                x_llm_key: str | None = Header(None), x_llm_model: str | None = Header(None),
                x_llm_rpm: str | None = Header(None)):
    return _run(_h(x_llm_base_url, x_llm_key, x_llm_model, x_llm_rpm), manager.ask, body.question)


@app.post("/api/chat")
def api_chat(body: Chat, x_llm_base_url: str | None = Header(None),
             x_llm_key: str | None = Header(None), x_llm_model: str | None = Header(None),
             x_llm_rpm: str | None = Header(None)):
    return _run(_h(x_llm_base_url, x_llm_key, x_llm_model, x_llm_rpm),
                router.ask, body.message, body.product_ids)


@app.post("/api/predict")
def api_predict(body: Predict):
    from .recommend.predict import predict
    return _run({}, predict, body.text)


@app.post("/api/llm/test")
def llm_test(body: LLMTest):
    """Check a user's endpoint: list its models and send one tiny request."""
    c = OpenAI(base_url=body.base_url.rstrip("/"), api_key=body.api_key or "not-needed",
               timeout=60, max_retries=0)
    out: dict = {"models": []}
    try:
        out["models"] = sorted(m.id for m in c.models.list().data)[:300]
    except Exception as exc:
        out["models_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    model = body.model or (out["models"][0] if out["models"] else "")
    if not model:
        raise HTTPException(400, out.get("models_error") or "no model given and none listed")
    t = time.perf_counter()
    try:
        r = c.chat.completions.create(model=model, max_tokens=300, temperature=0,
                                      messages=[{"role": "user", "content": "فقط بنویس: سلام"}])
    except Exception as exc:
        raise HTTPException(502, f"{type(exc).__name__}: {str(exc)[:300]}") from exc
    out.update(ok=True, model=model, latency_s=round(time.perf_counter() - t, 2),
               reply=(r.choices[0].message.content or "").strip())
    return out


@app.get("/api/results")
def results():
    path = RESULTS_DIR / "summary.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


if (WEB / "assets").exists():
    app.mount("/assets", StaticFiles(directory=WEB / "assets"), name="assets")


def main() -> None:
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")


if __name__ == "__main__":
    main()
