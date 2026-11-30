"""Chấm SentEval giống evaluation.py của SimCSE (mode test)."""
import os
import sys

import numpy as np

SIMCSE_COMMIT = "102d4506f1c7b516948698c392954756e6269492"   # princeton-nlp/SimCSE main, 27/10/2026
STS_TASKS = ["STS12", "STS13", "STS14", "STS15", "STS16", "STSBenchmark", "SICKRelatedness"]
TRANSFER_TASKS = ["MR", "CR", "SUBJ", "MPQA", "SST2", "TREC", "MRPC"]


def _params(task_path, fast):
    p = {"task_path": task_path, "usepytorch": True, "kfold": 10, "seed": 1111}
    p["classifier"] = {"nhid": 0, "optim": "adam", "batch_size": 64, "tenacity": 5, "epoch_size": 4}
    if fast:   # chỉ cho test CPU: bộ phân loại PyTorch của SentEval gọi .cuda() cứng → dùng sklearn
        p["usepytorch"] = False
        p["kfold"] = 2
        p["classifier"] = {"nhid": 0, "optim": "adam", "batch_size": 16, "tenacity": 1, "epoch_size": 1}
    return p


def run(encoder, senteval_dir, task_path, sts_tasks=STS_TASKS, transfer_tasks=TRANSFER_TASKS, fast=False):
    """senteval_dir: thư mục SentEval/ của SimCSE; task_path: thư mục chứa downstream/."""
    if senteval_dir not in sys.path:
        sys.path.insert(0, senteval_dir)
    import senteval  # noqa: E402

    def prepare(params, samples):
        return

    def batcher(params, batch, max_length=None):
        if len(batch) >= 1 and len(batch[0]) >= 1 and isinstance(batch[0][0], bytes):
            batch = [[w.decode("utf-8") for w in s] for s in batch]
        sentences = [" ".join(s) for s in batch]
        return encoder.encode(sentences)

    params = _params(task_path, fast)
    out = {"sts": {}, "transfer": {}}
    for t in sts_tasks:
        r = senteval.engine.SE(params, batcher, prepare).eval(t)
        if t in ("STS12", "STS13", "STS14", "STS15", "STS16"):
            v = r["all"]["spearman"]["all"]
        else:
            v = r["test"]["spearman"][0]
        out["sts"][t] = round(float(v) * 100, 2)
    for t in transfer_tasks:
        r = senteval.engine.SE(params, batcher, prepare).eval(t)
        out["transfer"][t] = round(float(r["acc"]), 2)
    for k in ("sts", "transfer"):
        if out[k]:
            out[k]["avg"] = round(float(np.mean([v for kk, v in out[k].items() if kk != "avg"])), 2)
    return out


if __name__ == "__main__":
    print(SIMCSE_COMMIT if len(sys.argv) > 1 and sys.argv[1] == "commit" else __doc__)
    os._exit(0)
