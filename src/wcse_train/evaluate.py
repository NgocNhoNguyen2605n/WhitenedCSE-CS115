"""Select on STS-B dev and evaluate the saved encoder on STS test tasks."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from wcse_eval import run_senteval
from wcse_eval.dump_embeddings import load_stsb
from wcse_eval.encoder import Encoder, pool


class DevEncoder:
    def __init__(self, model, tokenizer):
        self.model, self.tokenizer = model, tokenizer

    @torch.no_grad()
    def encode(self, sentences):
        batch = self.tokenizer(sentences, padding=True, truncation=True,
                               max_length=512, return_tensors="pt").to(self.model.device)
        return pool(self.model(**batch), batch.attention_mask, "cls_before_pooler").cpu().numpy()


def dev_score(model, tokenizer, args):
    if args.skip_eval:
        return None
    if args.senteval_dir not in sys.path:
        sys.path.insert(0, args.senteval_dir)
    run_senteval._compat()
    from senteval.sts import STSBenchmarkEval

    class DevOnly(STSBenchmarkEval):
        def __init__(self, path):
            self.samples = []
            self.datasets = ["dev"]
            self.data = {"dev": self.loadFile(path)}

    path = Path(args.task_path) / "downstream/STS/STSBenchmark/sts-dev.csv"
    task = DevOnly(path)
    params = SimpleNamespace(batch_size=64, **run_senteval._params(args.task_path, fast=True))
    encoder = DevEncoder(model, tokenizer)
    model.eval()
    try:
        task.do_prepare(vars(params), lambda *_: None)
        scores = task.run(params, lambda _, batch: encoder.encode([" ".join(s) for s in batch]))
        return float(scores["dev"]["spearman"][0]) * 100
    finally:
        model.train()


def evaluate(checkpoint, out, args, device):
    encoder = Encoder(str(checkpoint), "cls_before_pooler", device=device)
    if args.skip_eval:
        return {}
    scores = run_senteval.run(encoder, args.senteval_dir, args.task_path, transfer_tasks=())["sts"]
    s1, s2, score, split = load_stsb(args.task_path)
    np.savez(out / "stsb_embeddings.npz", s1=encoder.encode(s1).astype(np.float16),
             s2=encoder.encode(s2).astype(np.float16), score=score, split=split)
    return scores
