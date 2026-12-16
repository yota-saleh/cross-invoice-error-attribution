"""Local generator (Qwen2.5-1.5B-Instruct, CPU, greedy) used by the top-k RAG baselines S1/S2."""
from __future__ import annotations
import time
import torch
from .config import LLM_MODEL

_tok = _model = None


def load():
    global _tok, _model
    if _model is None:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        torch.set_num_threads(4)
        _tok = AutoTokenizer.from_pretrained(LLM_MODEL)
        try:
            _model = AutoModelForCausalLM.from_pretrained(LLM_MODEL, dtype=torch.float32).eval()
        except TypeError:
            _model = AutoModelForCausalLM.from_pretrained(LLM_MODEL, torch_dtype=torch.float32).eval()
    return _tok, _model


@torch.no_grad()
def generate(system: str, user: str, max_new_tokens=64):
    tok, model = load()
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    t0 = time.time()
    out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
    text = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
    return text, {"prompt_tokens": int(ids["input_ids"].shape[1]), "seconds": time.time() - t0}
