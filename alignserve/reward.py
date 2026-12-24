"""Train a neural pairwise reward head over frozen pretrained LM features."""

import numpy as np
import torch
from torch import nn

from .model import adapters_off, encode_pair, pack


class NeuralReward(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 64), nn.GELU(), nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


@torch.no_grad()
def embeddings(backbone, tok, items, batch_size=8, max_length=96):
    out = []
    with adapters_off(backbone):
        for start in range(0, len(items), batch_size):
            batch = [
                encode_pair(tok, p, r, max_length) for p, r in items[start : start + batch_size]
            ]
            ids, mask, response = pack(batch, tok)
            h = backbone.model(
                input_ids=ids, attention_mask=mask, use_cache=False
            ).last_hidden_state
            # Mean over completion positions, excluding padding; includes EOS.
            out.append((h * response.unsqueeze(-1)).sum(1) / response.sum(1, keepdim=True))
    return torch.cat(out).detach()


def pair_embeddings(model, tok, rows):
    e = embeddings(model, tok, [(p, r) for p, c, b in rows for r in (c, b)])
    return e[::2], e[1::2]


def pair_loss(rw, rl):
    return -torch.nn.functional.logsigmoid(rw - rl).mean()


def evaluate(head, x, y):
    with torch.no_grad():
        delta = head(x) - head(y)
    return float(((delta > 0).float() + 0.5 * (delta == 0).float()).mean())


def fit(model, tok, train, val, test, seed=31, epochs=12):
    torch.manual_seed(seed)
    tr = pair_embeddings(model, tok, train)
    va = pair_embeddings(model, tok, val)
    te = pair_embeddings(model, tok, test)
    print("Reward embeddings complete", flush=True)
    head = NeuralReward(tr[0].shape[-1])
    opt = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=0.03)
    best = (-1, None)
    losses = []
    for epoch in range(epochs):
        for idx in torch.randperm(len(train)).split(16):
            opt.zero_grad()
            loss = pair_loss(head(tr[0][idx]), head(tr[1][idx]))
            loss.backward()
            opt.step()
        score = evaluate(head, *va)
        losses.append(
            {
                "epoch": epoch + 1,
                "validation_accuracy": score,
                "training_loss": float(pair_loss(head(tr[0]), head(tr[1])).detach()),
            }
        )
        if score > best[0]:
            best = (score, {k: v.detach().clone() for k, v in head.state_dict().items()})
    head.load_state_dict(best[1])
    head.eval().requires_grad_(False)
    with torch.no_grad():
        delta = (head(te[0]) - head(te[1])).numpy()
    match = np.where(delta > 0, 1.0, np.where(delta == 0, 0.5, 0.0))
    return head, {
        "train_pairs": len(train),
        "val_pairs": len(val),
        "test_pairs": len(test),
        "best_validation_accuracy": best[0],
        "heldout_accuracy": float(match.mean()),
        "history": losses,
        "individual_correctness": match.tolist(),
    }


def score(model, tok, head, prompt, responses):
    with torch.no_grad():
        return head(embeddings(model, tok, [(prompt, r) for r in responses])).tolist()
