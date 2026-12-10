"""Train-only contrastive views and projection head."""
import torch
from torch import nn
from torch.nn import functional as F

from .sgw import sample_transform, whiten


def positive_loss(logits):
    targets = torch.arange(logits.shape[-1], device=logits.device).repeat(logits.shape[0])
    return F.cross_entropy(logits.flatten(0, 1), targets)


class ContrastiveModel(nn.Module):
    def __init__(self, encoder, args):
        super().__init__()
        self.encoder = encoder
        self.args = args
        hidden = encoder.config.hidden_size
        if args.method == "wcse":
            assert args.num_groups > 0 and hidden % args.num_groups == 0, "invalid num_groups"
        self.mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh())

    def encode_views(self, batch, diagnostics=False):
        a = self.args
        count = 2 if a.method == "simcse" else a.m + 1
        passes = 1 if a.method == "wcse" and a.bert_passes == "1" else count
        # Independent dropout masks, with a single batched encoder call.
        expanded = {key: value.repeat(passes, 1) for key, value in batch.items()}
        cls = self.encoder(**expanded).last_hidden_state[:, 0]
        views = list(cls.chunk(passes)) if passes > 1 else [cls] * count
        if a.method != "wcse":
            return views, None
        transforms = [sample_transform(cls, a.rotation, a.perm)
                      for _ in range(count if a.perm == "per_view" else 1)]
        if len(transforms) == 1:
            transforms *= count
        outputs, errors = zip(*(whiten(z, t, a.num_groups, a.whiten, a.ns_iters,
                                       a.eps, a.stop_grad_w, diagnostics)
                                for z, t in zip(views, transforms)))
        return outputs, torch.stack(errors).mean() if diagnostics else None

    def forward(self, batch, diagnostics=False):
        views, error = self.encode_views(batch, diagnostics)
        normalized = F.normalize(self.mlp(torch.stack(tuple(views))).float(), dim=-1)
        logits = (normalized[0] @ normalized[1:].mT).float() / 0.05
        return positive_loss(logits), error
