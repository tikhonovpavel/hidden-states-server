"""hidden-states-server config. Override via env vars (HSS_MODEL, HSS_DTYPE, ...)."""
import os

# If your weights live outside HF's default cache, set HSS_HF_CACHE (e.g. via a
# gitignored .env). Otherwise the standard HuggingFace cache is used.
_cache = os.environ.get("HSS_HF_CACHE")
if _cache:
    os.environ.setdefault("HF_HUB_CACHE", _cache)

MODEL = os.environ.get("HSS_MODEL", "Qwen/Qwen2.5-Math-72B")
DTYPE = os.environ.get("HSS_DTYPE", "bfloat16")          # model compute dtype
DEVICE_MAP = os.environ.get("HSS_DEVICE_MAP", "auto")
ATTN_IMPL = os.environ.get("HSS_ATTN", "sdpa")
MAX_TOKENS = int(os.environ.get("HSS_MAX_TOKENS", "1024"))   # per-input window cap
HOST = os.environ.get("HSS_HOST", "127.0.0.1")
PORT = int(os.environ.get("HSS_PORT", "8077"))
