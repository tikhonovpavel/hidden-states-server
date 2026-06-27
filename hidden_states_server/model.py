"""
ModelHolder — the HEAVY, never-reloaded part: just loads model + tokenizer once
and exposes them. All extraction LOGIC lives in extract_logic.py, which the server
can hot-reload (importlib.reload) without touching this loaded model.
"""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from . import config

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


class ModelHolder:
    def __init__(self):
        self.name = config.MODEL
        self.tok = AutoTokenizer.from_pretrained(self.name)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.name, torch_dtype=DTYPES[config.DTYPE],
            device_map=config.DEVICE_MAP, attn_implementation=config.ATTN_IMPL)
        self.model.eval()
        self.n_layers = self.model.config.num_hidden_layers      # transformer blocks
        self.hidden = self.model.config.hidden_size
        self.decoder = self.model.model.layers                   # ModuleList of blocks
        self.device = next(self.model.parameters()).device
