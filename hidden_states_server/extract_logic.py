"""
Extraction LOGIC — hot-reloadable. The server holds a ModelHolder `h` (with the
loaded model) and calls these functions; `importlib.reload` on this module swaps
the logic without reloading the model.

Points (which activation stream to read):
  "resid"  residual stream = output of each block (via hidden_states).
           layer 0 = embeddings, 1..L after block i.
  "mlp"    output of layers[i].mlp           (block index 0..L-1)
  "attn"   output of layers[i].self_attn     (block index 0..L-1)
  "<dotted.module.name>"  exact submodule output (single capture; layers ignored)

Aggregation in float32, then cast to the requested storage dtype.
"""
import numpy as np
import torch

NP_DTYPES = {"float16": np.float16, "float32": np.float32}


def info(h):
    return {
        "model": h.name, "n_blocks": h.n_layers,
        "n_resid_layers": h.n_layers + 1,        # incl. embeddings (index 0)
        "hidden_size": h.hidden, "dtype": str(next(h.model.parameters()).dtype),
        "points": ["resid", "mlp", "attn", "<dotted.module.name>"],
    }


def tokenize(h, texts, add_special_tokens=False):
    out = []
    for t in texts:
        enc = h.tok(t, return_offsets_mapping=True, add_special_tokens=add_special_tokens)
        out.append({
            "input_ids": enc["input_ids"],
            "offset_mapping": enc["offset_mapping"],
            "tokens": h.tok.convert_ids_to_tokens(enc["input_ids"]),
        })
    return out


def resolve_layers(spec, n):
    if spec == "all" or spec is None:
        return list(range(n))
    if isinstance(spec, dict):
        return list(range(spec.get("from", 0), spec.get("to", n), spec.get("step", 1)))
    return list(spec)


def _positions(spec, offsets, seq_len):
    if spec in (None, "all"):
        return list(range(seq_len))
    if spec == "last":
        return [seq_len - 1]
    if isinstance(spec, dict) and "char_span" in spec:
        if offsets is None:
            raise ValueError("char_span requires text input (offsets), not input_ids")
        s, e = spec["char_span"]
        return [i for i, (a, b) in enumerate(offsets) if a < e and b > s]
    if isinstance(spec, list):
        return [i for i in spec if 0 <= i < seq_len]
    raise ValueError(f"bad positions spec: {spec!r}")


def _window(ids, pos, max_tokens):
    if len(ids) <= max_tokens:
        return ids, pos, False
    if pos:
        c = (pos[0] + pos[-1]) // 2
        lo = max(0, c - max_tokens // 2)
        hi = min(len(ids), lo + max_tokens)
        lo = max(0, hi - max_tokens)
    else:
        lo, hi = 0, max_tokens
    return ids[lo:hi], [i - lo for i in pos if lo <= i < hi], True


def _resolve_modules(h, point, layers):
    """Return list of (layer_key, module) to hook for a non-resid point."""
    if point == "mlp":
        return [(i, h.decoder[i].mlp) for i in layers if i < h.n_layers]
    if point == "attn":
        return [(i, h.decoder[i].self_attn) for i in layers if i < h.n_layers]
    mod = h.model
    for part in point.split("."):
        mod = getattr(mod, part)
    return [(0, mod)]


@torch.inference_mode()
def extract(h, inputs, add_special_tokens, points, layers_spec,
            positions_default, reduce, store_dtype, max_tokens):
    npdt = NP_DTYPES[store_dtype]
    need_resid = "resid" in points
    hook_points = [p for p in points if p != "resid"]

    per_input, index = [], []
    for row, item in enumerate(inputs):
        rec = {"row": row}
        offsets = None
        if item.get("text") is not None:
            enc = h.tok(item["text"], return_offsets_mapping=True,
                        add_special_tokens=add_special_tokens)
            ids, offsets = enc["input_ids"], enc["offset_mapping"]
        else:
            ids = item["input_ids"]
        try:
            pos = _positions(item.get("positions", positions_default), offsets, len(ids))
        except ValueError as ex:
            rec["error"] = str(ex); index.append(rec); per_input.append(None); continue
        ids, pos, trunc = _window(ids, pos, max_tokens)
        if not pos:
            rec["error"] = "no positions"; index.append(rec); per_input.append(None); continue

        layers = resolve_layers(layers_spec, h.n_layers + 1)
        inp = torch.tensor([ids], device=h.device)

        captured = {}
        handles = []
        for p in hook_points:
            captured[p] = {}
            for key, mod in _resolve_modules(h, p, layers):
                def mk(pp, kk):
                    def hook(m, i, o):
                        t = o[0] if isinstance(o, tuple) else o
                        captured[pp][kk] = t[0].float().cpu()
                    return hook
                handles.append(mod.register_forward_hook(mk(p, key)))

        out = h.model(inp, output_hidden_states=need_resid)
        for hd in handles:
            hd.remove()

        point_layers = {}
        if need_resid:
            hs = out.hidden_states
            point_layers["resid"] = [hs[L][0].float().cpu() for L in layers if L < len(hs)]
        for p in hook_points:
            point_layers[p] = [captured[p][L] for L in layers if L in captured[p]]

        d = {}
        for p, mats in point_layers.items():
            M = torch.stack(mats, 0)                 # [n_layers, T, H]
            span = M[:, pos, :]                      # [n_layers, n_pos, H]
            for r in reduce:
                if r == "mean":
                    v = span.mean(1)
                elif r == "last":
                    v = span[:, -1, :]
                elif r == "max":
                    v = span.max(1).values
                elif r == "none":
                    v = span
                else:
                    raise ValueError(f"bad reduce {r}")
                d[(p, r)] = v.numpy().astype(npdt)
        per_input.append(d)
        rec.update(error=None, n_tokens=len(ids), n_positions=len(pos),
                   positions=pos, truncated=trunc)
        index.append(rec)

    tensors = _assemble(per_input, points, reduce, npdt)
    meta = {"model": h.name, "points": points, "reduce": reduce,
            "layers": resolve_layers(layers_spec, h.n_layers + 1), "dtype": store_dtype}
    return tensors, index, meta


def _assemble(per_input, points, reduce, npdt):
    """Aggregated reduces -> [N, n_layers, H]; 'none' -> padded [N, n_layers, max_pos, H]."""
    N = len(per_input)
    tensors = {}
    for p in points:
        for r in reduce:
            vals = [d[(p, r)] if d is not None and (p, r) in d else None for d in per_input]
            present = [v for v in vals if v is not None]
            if not present:
                continue
            if r == "none":
                nl, _, H = present[0].shape
                mx = max(v.shape[1] for v in present)
                arr = np.zeros((N, nl, mx, H), dtype=npdt)
                for i, v in enumerate(vals):
                    if v is not None:
                        arr[i, :, :v.shape[1], :] = v
            else:
                nl, H = present[0].shape
                arr = np.zeros((N, nl, H), dtype=npdt)
                for i, v in enumerate(vals):
                    if v is not None:
                        arr[i] = v
            tensors[f"{p}::{r}"] = arr
    return tensors
