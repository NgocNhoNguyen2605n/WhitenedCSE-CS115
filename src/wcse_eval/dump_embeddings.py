"""Câu dùng cho phân tích hình học: 20k câu wiki (chung mọi biến thể) và các cặp STS-B dev+test."""
import io
import json
import random
from pathlib import Path

import numpy as np

WIKI_URL = "https://huggingface.co/datasets/princeton-nlp/datasets-for-simcse/resolve/main/wiki1m_for_simcse.txt"


def load_wiki(path, n=20000, seed=2023):
    lines = [ln.strip() for ln in io.open(path, encoding="utf8")]
    lines = [ln for ln in lines if ln]
    idx = sorted(random.Random(seed).sample(range(len(lines)), min(n, len(lines))))
    return [lines[i] for i in idx], np.asarray(idx, dtype=np.int64)


def load_stsb(task_path):
    """Đọc như SentEval STSBenchmarkEval: cột 4 = điểm, 5 và 6 = hai câu (đã tách token theo khoảng trắng)."""
    s1, s2, score, split = [], [], [], []
    for sp in ("dev", "test"):
        fp = Path(task_path) / "downstream" / "STS" / "STSBenchmark" / f"sts-{sp}.csv"
        for line in io.open(fp, encoding="utf8"):
            t = line.strip().split("\t")
            s1.append(" ".join(t[5].split()))
            s2.append(" ".join(t[6].split()))
            score.append(float(t[4]))
            split.append(sp)
    return s1, s2, score, split


def dump(encoder, out_dir, wiki_sents, wiki_idx, stsb, save_cls_raw):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    emb, raw = encoder.encode_raw(wiki_sents, return_cls_raw=True)
    np.save(out / "emb_wiki.npy", encoder.transform(emb).astype(np.float16))
    if save_cls_raw:
        np.save(out / "emb_wiki_cls_raw.npy", raw.astype(np.float16))
    np.save(out / "wiki_idx.npy", wiki_idx)
    s1, s2, score, split = stsb
    np.save(out / "emb_stsb_s1.npy", encoder.encode(s1).astype(np.float16))
    np.save(out / "emb_stsb_s2.npy", encoder.encode(s2).astype(np.float16))
    (out / "stsb_meta.json").write_text(json.dumps(dict(score=score, split=split, n=len(score)), ensure_ascii=False))
