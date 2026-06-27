"""
Thin client for hidden-states-server. Other projects import this (or just hit the HTTP API).

    from client import ActClient
    c = ActClient()                       # http://127.0.0.1:8077
    c.wait_ready()
    out = c.extract(
        inputs=[{"text": "Let X be a Hausdorff space ...",
                 "positions": {"char_span": [10, 24]}}],
        points=["resid"], layers="all", reduce=["mean", "last"],
        out_dir="data/acts/run1")
    acts = c.load(out)                     # {name: np.ndarray}  (memmap)
"""
import json
import time
import requests
from safetensors import safe_open


class ActClient:
    def __init__(self, base="http://127.0.0.1:8077", timeout=600):
        self.base = base.rstrip("/")
        self.timeout = timeout
        self.s = requests.Session()
        self.s.trust_env = False          # ignore HTTP(S)_PROXY for localhost

    def health(self):
        return self.s.get(f"{self.base}/health", timeout=10).json()

    def wait_ready(self, poll=10, max_wait=4000):
        t0 = time.time()
        while time.time() - t0 < max_wait:
            try:
                h = self.health()
                if h["status"] == "ready":
                    return h
                if h["status"] == "error":
                    raise RuntimeError(h["error"])
            except requests.RequestException:
                pass
            time.sleep(poll)
        raise TimeoutError("model not ready in time")

    def info(self):
        return self.s.get(f"{self.base}/info", timeout=30).json()

    def tokenize(self, texts, add_special_tokens=False):
        return self.s.post(f"{self.base}/tokenize",
                             json={"texts": texts,
                                   "add_special_tokens": add_special_tokens},
                             timeout=self.timeout).json()

    def extract(self, inputs, points=("resid",), layers="all", positions="all",
                reduce=("mean",), dtype="float16", add_special_tokens=False,
                out_dir=None, ret="auto", max_tokens=None):
        body = {"inputs": inputs, "points": list(points), "layers": layers,
                "positions": positions, "reduce": list(reduce), "dtype": dtype,
                "add_special_tokens": add_special_tokens, "return": ret,
                "out_dir": out_dir, "max_tokens": max_tokens}
        r = self.s.post(f"{self.base}/extract", json=body, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    @staticmethod
    def load(resp):
        """Load tensors from an extract response (file or inline)."""
        if resp["mode"] == "inline":
            import numpy as np
            return {k: np.array(v) for k, v in resp["tensors"].items()}
        out = {}
        with safe_open(resp["path"], framework="numpy") as f:
            for k in f.keys():
                out[k] = f.get_tensor(k)
        return out
