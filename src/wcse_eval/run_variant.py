"""Chạy trọn một biến thể: (làm trắng) → SentEval → MTEB → embedding → meta.json.

python -m wcse_eval.run_variant --variant simcse --out OUT/simcse --senteval-dir SimCSE/SentEval \
    --task-path SimCSE/SentEval/data --wiki-file wiki1m_for_simcse.txt [--smoke] [--skip-mteb]
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from wcse_eval import dump_embeddings, run_senteval
from wcse_eval.encoder import Encoder, resolve
from wcse_eval.variants import REFERENCE_MODEL, VARIANTS


def _revision(model_id):
    if os.environ.get("WCSE_MODEL_OVERRIDE"):
        return "local-override"
    try:
        from huggingface_hub import model_info
        return model_info(model_id).sha
    except Exception as e:  # noqa: BLE001
        return f"unknown ({type(e).__name__})"


def _checkpoint_diag(encoder):
    sd = encoder.model.state_dict()
    keys = [k for k in sd if any(s in k for s in ("pooler", "mlp", "dbn", "whiten"))]
    diag = {"keys": keys}
    if "pooler.dense.weight" in sd and resolve(encoder.model_id) != resolve(REFERENCE_MODEL) \
            and encoder.model_id != REFERENCE_MODEL:
        from transformers import AutoModel
        ref = AutoModel.from_pretrained(resolve(REFERENCE_MODEL)).state_dict()
        for k in ("pooler.dense.weight", "pooler.dense.bias"):
            d = (sd[k].float().cpu() - ref[k].float()).abs()
            diag[k] = {"max_abs_diff": float(d.max()), "fro_diff": float(d.pow(2).sum().sqrt()),
                       "fro_ref": float(ref[k].float().pow(2).sum().sqrt())}
    return diag


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=list(VARIANTS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--senteval-dir", required=True)
    ap.add_argument("--task-path", required=True)
    ap.add_argument("--wiki-file", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-mteb", action="store_true")
    ap.add_argument("--fast", action="store_true", help="SentEval kfold=2 (chỉ cho test CPU)")
    ap.add_argument("--sts-tasks", default=None)
    ap.add_argument("--transfer-tasks", default=None)
    ap.add_argument("--wiki-n", type=int, default=None)
    a = ap.parse_args(argv)

    torch.manual_seed(1111)
    np.random.seed(1111)
    v = VARIANTS[a.variant]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    timing = {}
    enc = Encoder(v["model_id"], v["pooling"], subfolder=v.get("subfolder"), revision=v.get("revision"),
                  tokenizer_id=v.get("tokenizer_id"), pooler_from_mlp=v.get("pooler_from_mlp", False))
    print(f"STEP | {a.variant} | thiết bị {enc.device} | "
          f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'không có GPU'}", flush=True)
    meta = dict(variant=a.variant, **v, smoke=a.smoke)
    meta["revision"] = v.get("revision") or _revision(v["model_id"])
    meta["pooler_source"] = enc.pooler_source

    wiki_n = a.wiki_n or (500 if a.smoke else 20000)
    wiki_sents, wiki_idx = dump_embeddings.load_wiki(a.wiki_file, n=wiki_n)
    if v["whiten"]:
        mu, W = enc.fit_whitening(wiki_sents)
        np.savez(out / "whitening.npz", mu=mu, W=W)
        meta["whitening_fit"] = f"{len(wiki_sents)} câu wiki (cùng tập với emb_wiki)"
    timing["load_fit"] = round(time.time() - t0, 1)
    print(f"STEP | {a.variant} | tải mô hình + fit: {timing['load_fit']} s", flush=True)

    sts = a.sts_tasks.split(",") if a.sts_tasks else (["STSBenchmark"] if a.smoke else run_senteval.STS_TASKS)
    tr = a.transfer_tasks.split(",") if a.transfer_tasks is not None else ([] if a.smoke else run_senteval.TRANSFER_TASKS)
    tr = [t for t in tr if t]
    t1 = time.time()
    se = run_senteval.run(enc, a.senteval_dir, a.task_path, sts, tr, fast=a.fast)
    (out / "senteval.json").write_text(json.dumps(se, ensure_ascii=False, indent=1))
    timing["senteval"] = round(time.time() - t1, 1)
    print(f"STEP | {a.variant} | SentEval: {timing['senteval']} s", flush=True)
    print(f"RESULT | {a.variant} | STS {se['sts']} | transfer {se['transfer']}", flush=True)

    if not a.skip_mteb:
        from wcse_eval import run_mteb
        t1 = time.time()
        tasks = ["STSBenchmark"] if a.smoke else run_mteb.MTEB_TASKS
        mt = run_mteb.run(enc, a.variant, out, tasks=tasks, revision=meta["revision"])
        (out / "mteb.json").write_text(json.dumps(mt, ensure_ascii=False, indent=1))
        timing["mteb"] = round(time.time() - t1, 1)
        print(f"STEP | {a.variant} | MTEB: {timing['mteb']} s", flush=True)
        print(f"RESULT | {a.variant} | MTEB {mt}", flush=True)

    t1 = time.time()
    stsb = dump_embeddings.load_stsb(a.task_path)
    save_raw = v["whiten"] or v["pooling"] != "cls_before_pooler"
    dump_embeddings.dump(enc, out, wiki_sents, wiki_idx, stsb, save_cls_raw=save_raw)
    timing["dump"] = round(time.time() - t1, 1)
    print(f"STEP | {a.variant} | embedding: {timing['dump']} s", flush=True)

    meta["checkpoint"] = _checkpoint_diag(enc)
    if getattr(enc, "raw_keys", None):
        meta["checkpoint"]["raw_keys_ngoai_encoder"] = enc.raw_keys
    meta["timing_sec"] = timing
    meta["env"] = dict(python=platform.python_version(), torch=torch.__version__,
                       transformers=__import__("transformers").__version__,
                       gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    try:
        import mteb
        meta["env"]["mteb"] = mteb.__version__
    except Exception:  # noqa: BLE001
        pass
    meta["simcse_commit"] = run_senteval.SIMCSE_COMMIT
    meta["repo_commit"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                         cwd=Path(__file__).resolve().parent).stdout.strip()
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(f"DONE | {a.variant} | {round(time.time() - t0, 1)} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
