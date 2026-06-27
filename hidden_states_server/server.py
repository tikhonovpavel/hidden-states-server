"""
hidden-states-server — thin resident-model server for activation extraction.

The model loads ONCE into a ModelHolder and stays in GPU memory. The extraction
LOGIC lives in extract_logic and is referenced via the module object, so POST
/reload (importlib.reload) swaps the logic after a bug fix WITHOUT reloading the
model. Only changing the model itself (name/dtype/device) needs a full restart.

Run:  uvicorn hidden_states_server.server:app --host 127.0.0.1 --port 8077
"""
import importlib
import json
import os
import threading

import numpy as np
from fastapi import FastAPI, HTTPException
from safetensors.numpy import save_file

from . import config
from . import model as model_mod
from . import extract_logic
from .schemas import ExtractReq, TokenizeReq

app = FastAPI(title="hidden-states-server")

_HOLDER = None
_STATE = {"status": "loading", "error": None}
_LOCK = threading.Lock()          # one model -> serialize forward passes


def _load():
    global _HOLDER
    try:
        _HOLDER = model_mod.ModelHolder()
        _STATE["status"] = "ready"
    except Exception as e:
        _STATE["status"] = "error"
        _STATE["error"] = repr(e)
        raise


@app.on_event("startup")
def _startup():
    threading.Thread(target=_load, daemon=True).start()


def _require_ready():
    if _STATE["status"] != "ready":
        raise HTTPException(503, f"model {_STATE['status']}: {_STATE['error']}")


@app.get("/health")
def health():
    return _STATE


@app.post("/reload")
def reload_logic():
    """Hot-reload extract_logic after a code fix; the loaded model is untouched."""
    importlib.reload(extract_logic)
    return {"reloaded": "extract_logic", "model_status": _STATE["status"]}


@app.get("/info")
def info():
    _require_ready()
    return extract_logic.info(_HOLDER)


@app.post("/tokenize")
def tokenize(req: TokenizeReq):
    _require_ready()
    with _LOCK:
        return extract_logic.tokenize(_HOLDER, req.texts, req.add_special_tokens)


@app.post("/extract")
def extract(req: ExtractReq):
    _require_ready()
    inputs = [i.model_dump() for i in req.inputs]
    max_tokens = req.max_tokens or config.MAX_TOKENS
    with _LOCK:
        tensors, index, meta = extract_logic.extract(
            _HOLDER, inputs, req.add_special_tokens, req.points, req.layers,
            req.positions, req.reduce, req.dtype, max_tokens)

    shapes = {k: list(v.shape) for k, v in tensors.items()}
    n_elem = sum(int(np.prod(v.shape)) for v in tensors.values())
    mode = req.return_
    if mode == "auto":
        mode = "inline" if n_elem < 200_000 else "file"

    resp = {"shapes": shapes, "meta": meta, "index": index, "mode": mode}
    if mode == "inline":
        resp["tensors"] = {k: v.tolist() for k, v in tensors.items()}
        return resp
    if not req.out_dir:
        raise HTTPException(400, "out_dir required for file return")
    os.makedirs(req.out_dir, exist_ok=True)
    path = os.path.join(req.out_dir, "acts.safetensors")
    idx_path = os.path.join(req.out_dir, "index.json")
    save_file(tensors, path, metadata={"meta": json.dumps(meta)})
    with open(idx_path, "w") as f:
        json.dump({"meta": meta, "index": index, "shapes": shapes}, f)
    resp.update(path=path, index_path=idx_path)
    return resp


@app.post("/shutdown")
def shutdown():
    os._exit(0)
