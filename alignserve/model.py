"""Local Hugging Face causal LMs, response token masks and low-rank adapters."""

import contextlib
import re
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

SMALL = "SmolLM2-135M-Instruct"
LARGE = "SmolLM2-360M-Instruct"


def load(root, name=SMALL, implementation="sdpa"):
    path = Path(root) / name
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        dtype=torch.float32,
        attn_implementation=implementation,
        use_safetensors=True,
        trust_remote_code=False,
    ).eval()
    model.requires_grad_(False)
    return model, tokenizer


def prompt_ids(tok, prompt):
    parts = re.split(r"(?:^|\n\n)(Human|Assistant):\s*", prompt.strip())
    messages = [
        {"role": "user" if parts[i] == "Human" else "assistant", "content": parts[i + 1].strip()}
        for i in range(1, len(parts) - 1, 2)
    ]
    if not messages:
        messages = [{"role": "user", "content": prompt}]
    return tok.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=False
    )


def encode_pair(tok, prompt, reply, max_length=96):
    # Allocate at least 25% of context to history. Keep most recent context.
    c = tok.encode(" " + reply, add_special_tokens=False)[: max_length - max_length // 4 - 1]
    c = c + [tok.eos_token_id]
    p = prompt_ids(tok, prompt)[-(max_length - len(c)) :]
    return p + c, len(p)


def pack(samples, tok):
    n = max(len(x[0]) for x in samples)
    ids = torch.full((len(samples), n), tok.pad_token_id or tok.eos_token_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    response = torch.zeros_like(ids, dtype=torch.bool)
    for i, (seq, p) in enumerate(samples):
        ids[i, : len(seq)] = torch.tensor(seq)
        mask[i, : len(seq)] = 1
        response[i, p : len(seq)] = True
    return ids, mask, response


def logps(model, batch):
    ids, attn, response = batch
    logits = model(input_ids=ids, attention_mask=attn, use_cache=False).logits[:, :-1].float()
    chosen = logits.log_softmax(-1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    mask = response[:, 1:]
    return (chosen * mask).sum(-1), mask.sum(-1)


class LoRA(nn.Module):
    """Frozen Linear plus trainable low-rank update, initialized as identity."""

    def __init__(self, base, rank=8, alpha=16):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.a = nn.Parameter(torch.randn(rank, base.in_features) * 0.02)
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))
        self.scale = alpha / rank
        self.active = True

    def forward(self, x):
        y = self.base(x)
        return y + (x @ self.a.T @ self.b.T) * self.scale if self.active else y


def add_adapters(model):
    # Restrict updates to the final four decoder blocks: practical on CPU.
    for layer in model.model.layers[-4:]:
        for name in ("q_proj", "v_proj"):
            setattr(layer.self_attn, name, LoRA(getattr(layer.self_attn, name)))
    return model


def adapter_parameters(model):
    return [p for p in model.parameters() if p.requires_grad]


def adapter_state(model):
    return {k: p.detach().clone() for k, p in model.named_parameters() if p.requires_grad}


def restore(model, state):
    with torch.no_grad():
        for k, p in model.named_parameters():
            if k in state:
                p.copy_(state[k])


@contextlib.contextmanager
def adapters_off(model):
    parts = [m for m in model.modules() if isinstance(m, LoRA)]
    state = [m.active for m in parts]
    for m in parts:
        m.active = False
    try:
        yield
    finally:
        for m, a in zip(parts, state, strict=False):
            m.active = a
