"""Train one contrastive encoder and evaluate its best checkpoint."""
import argparse
import itertools
import json
import math
import subprocess
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, BertModel, get_linear_schedule_with_warmup, set_seed

from .evaluate import dev_score, evaluate
from .model import ContrastiveModel


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=("simcse", "wcse", "wcse_nosgw"), required=True)
    p.add_argument("--bert-passes", choices=("1", "m+1"), default="1")
    p.add_argument("--m", type=int, default=3)
    p.add_argument("--perm", choices=("per_view", "shared", "none"), default="per_view")
    p.add_argument("--rotation", choices=("perm", "orth"), default="perm")
    p.add_argument("--whiten", choices=("eigh", "pca", "ns"), default="eigh")
    p.add_argument("--ns-iters", type=int, default=5)
    p.add_argument("--num-groups", type=int, default=128)
    p.add_argument("--eps", type=float, default=1e-5)
    p.add_argument("--stop-grad-w", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--model", default="bert-base-uncased")
    p.add_argument("--wiki-file", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--senteval-dir")
    p.add_argument("--task-path")
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--max-len", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-train-lines", type=int)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--eval-steps", type=int, default=125)
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args(argv)
    if min(a.m, a.ns_iters, a.eval_steps, a.max_len, a.lr, a.eps) <= 0 or a.batch_size < 2:
        p.error("expected positive training parameters and batch size >= 2")
    if any(v is not None and v <= 0 for v in (a.max_train_lines, a.max_steps)):
        p.error("training limits must be positive")
    if not a.skip_eval and not (a.senteval_dir and a.task_path):
        p.error("SentEval directory and task path are required")
    return a


def train(a):
    start = time.monotonic()
    set_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fp16 = device == "cuda"
    tokenizer = AutoTokenizer.from_pretrained(a.model)
    model = ContrastiveModel(BertModel.from_pretrained(a.model, add_pooling_layer=False), a).to(device)
    model.train()
    with open(a.wiki_file, encoding="utf8") as source:
        sentences = [line.strip() for line in itertools.islice(source, a.max_train_lines) if line.strip()]
    # Keep the final partial batch unless it has no negatives.
    loader = DataLoader(sentences, batch_size=a.batch_size, shuffle=True,
                        drop_last=len(sentences) % a.batch_size == 1,
                        collate_fn=lambda rows: tokenizer(rows, max_length=a.max_len, padding=True,
                                                         truncation=True, return_tensors="pt"))
    steps = min(len(loader), a.max_steps or len(loader))
    if steps < 1:
        raise ValueError("training requires at least two sentences")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    checkpoint = out / "best"
    # Follow the SimCSE Trainer recipe: zero weight decay and AdamW epsilon 1e-8.
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    schedule = get_linear_schedule_with_warmup(optimizer, 0, steps)
    scaler = torch.amp.GradScaler(device, enabled=fp16)
    best_step, best_score = None, None
    score = None
    last_error = None
    print(f"TRAIN lines={len(sentences)} steps={steps} device={device}", flush=True)
    with (out / "train_log.jsonl").open("w") as log:
        for step, batch in enumerate(itertools.islice(loader, steps), 1):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=fp16):
                loss, error = model(batch.to(device), diagnostics=step == steps)
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise FloatingPointError(f"Nonfinite loss at step {step}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale:
                schedule.step()
            row = {"step": step, "loss": loss_value}
            if step % a.eval_steps == 0 or step == steps:
                score = dev_score(model.encoder, tokenizer, a)
                row["stsb_dev"] = score
                print(f"EVAL step={step} stsb_dev={score}", flush=True)
                if score is not None and not math.isfinite(score):
                    raise FloatingPointError(f"Nonfinite STS-B dev score at step {step}")
                if score is None or best_score is None or score > best_score:
                    best_step, best_score = step, score
                    model.encoder.save_pretrained(checkpoint)
                    tokenizer.save_pretrained(checkpoint)
            if error is not None:
                last_error = float(error)
                row["whiten_error"] = last_error
            log.write(json.dumps(row) + "\n")
            log.flush()

    del model, optimizer, schedule
    test = evaluate(checkpoint, out, a, device)
    summary = {"args": vars(a), "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               "seed": a.seed, "best_step": best_step, "stsb_dev": best_score, "sts": test,
               "avg": test.get("avg"), "seconds": round(time.monotonic() - start, 2),
               "gpu": torch.cuda.get_device_name(0) if fp16 else None, "whiten_error": last_error,
               "train_lines": len(sentences), "steps": steps}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"DONE best_step={best_step} avg={summary['avg']}", flush=True)
    return summary


if __name__ == "__main__":
    train(parse_args())
