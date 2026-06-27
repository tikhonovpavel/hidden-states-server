# hidden-states-server

A thin, resident-model HTTP server for **extracting a model's internal
activations** (residual stream / hidden states). Load a large model **once**
(72B is ~40 min to load), keep it in GPU memory, and reuse it across requests and
across projects.

It is deliberately **not** a generation server (vLLM/TGI). Those hide exactly
what we need: per-layer hidden states and the raw tokenizer offsets. Here the
extraction runs in-process on the plain HF model, so the tokenization you see via
`/tokenize` is **identical** to the one used for extraction.

## Run

```bash
pip install -r requirements.txt
./run.sh                       # starts uvicorn in tmux session 'hss' on :8077
curl localhost:8077/health     # {"status":"loading"} -> {"status":"ready"}
```

Config via env: `HSS_MODEL`, `HSS_DTYPE`, `HSS_DEVICE_MAP`, `HSS_MAX_TOKENS`,
`HSS_PORT` (see `hidden_states_server/config.py`).

## Endpoints

- `GET /health` — `{"status": loading|ready|error}`.
- `GET /info` — model name, #blocks, hidden size, dtype, available points.
- `POST /tokenize` — `{texts, add_special_tokens}` → per text `{input_ids,
  offset_mapping, tokens}`. Compute char→token spans on the *same* tokenization,
  then optionally send back `input_ids` to remove any ambiguity.
- `POST /extract` — the workhorse (below).

### `/extract`

```json
{
  "inputs": [ {"text": "Let X be a Hausdorff space ...",
               "positions": {"char_span": [10, 24]}} ],
  "add_special_tokens": false,
  "points": ["resid"],            // resid | mlp | attn | <dotted.module.name>
  "layers": "all",                // "all" | [0,40,80] | {"from":0,"to":80,"step":4}
  "positions": "all",             // default; per-input override above
  "reduce": ["mean","last"],      // over selected positions: mean|last|max|none
  "dtype": "float16",
  "return": "auto",               // file | inline | auto
  "out_dir": "data/acts/run1"     // required when a file is written
}
```

**points** — which stream to read:
- `resid` residual stream = block outputs (via `hidden_states`); layer 0 =
  embeddings, 1..L after each block. This is "the representation".
- `mlp` / `attn` — output of `layers[i].mlp` / `layers[i].self_attn` (block 0..L-1).
- any dotted module name, e.g. `model.layers.40.mlp.down_proj` (single capture).

**positions** (per input): `"all"` | `"last"` | `[idx,...]` | `{"char_span":[s,e]}`.

**reduce**: aggregations over the selected positions →
- `mean|last|max` give regular tensors `[N, n_layers, H]`;
- `none` keeps per-token, padded to `[N, n_layers, max_pos, H]` (+ `n_positions`
  per row in the index).

Returns: `shapes`, `meta`, `index` (per-row token counts / positions / errors),
and either inline `tensors` or a `path` to a `.safetensors` file (named tensors
`"<point>::<reduce>"`) plus `index.json`.

## Client

```python
from client import ActClient
c = ActClient(); c.wait_ready()
out = c.extract(
    inputs=[{"text": "...", "positions": {"char_span": [10, 24]}}],
    points=["resid"], layers="all", reduce=["mean", "last"],
    out_dir="data/acts/run1")
acts = ActClient.load(out)       # {"resid::mean": ndarray[N, n_layers, H], ...}
```

A caller's storage (sqlite/jsonl/...) stays on the caller side: read your rows,
send `text` (+ `char_span`), get tensors back. The server knows nothing about it.
