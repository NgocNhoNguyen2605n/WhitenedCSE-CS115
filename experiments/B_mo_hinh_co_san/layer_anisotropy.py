"""Đo mức độ dị hướng qua từng tầng (0 -> 12) của BERT-base và SimCSE trên 3.000 câu STS-B dev.

Chỉ số ở mỗi tầng l (trên vector [CLS]):
  - cosine_mean    : trung bình cosine của 50.000 cặp câu ngẫu nhiên (seed 42)
  - lambda1_ratio  : tỉ lệ phương sai trị riêng lớn nhất lambda_1 / sum(lambda)
  - effective_rank : hạng hiệu dụng exp(-sum p_i log p_i)
"""
import argparse
import gzip
import json
import urllib.request
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


STSB_URL = "https://sbert.net/datasets/stsbenchmark.tsv.gz"
MODELS = {
    "bert_base": "bert-base-uncased",
    "simcse": "princeton-nlp/unsup-simcse-bert-base-uncased",
}


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_stsb_dev_sentences(cache_path: Path) -> list[str]:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if not cache_path.exists():
        req = urllib.request.Request(STSB_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as resp:
            cache_path.write_bytes(resp.read())
    sents = []
    with gzip.open(cache_path, "rt", encoding="utf-8") as f:
        next(f, None)
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 7 and parts[0] == "dev":
                sents.append(parts[5])
                sents.append(parts[6])
    if len(sents) < 100:
        raise RuntimeError(f"Không đọc được câu STS-B dev từ {cache_path} ({len(sents)} câu)")
    return sents


def layer_metrics(H: np.ndarray, n_pairs: int = 50_000, seed: int = 42) -> dict:
    H64 = H.astype(np.float64)
    norms = np.linalg.norm(H64, axis=1, keepdims=True)
    U = H64 / np.maximum(norms, 1e-12)
    rng = np.random.default_rng(seed)
    n = U.shape[0]
    i = rng.integers(0, n, size=n_pairs)
    j = rng.integers(0, n - 1, size=n_pairs)
    j = np.where(j >= i, j + 1, j)
    cos_mean = float(np.mean(np.sum(U[i] * U[j], axis=1)))

    Hc = H64 - H64.mean(axis=0, keepdims=True)
    cov = (Hc.T @ Hc) / n
    eigvals = np.maximum(np.linalg.eigvalsh(cov), 0.0)
    total = float(eigvals.sum())
    if total <= 0.0:
        lam1_ratio, eff_rank = 0.0, 0.0
    else:
        p = eigvals / total
        lam1_ratio = float(p.max())
        p_pos = p[p > 1e-15]
        eff_rank = float(np.exp(-np.sum(p_pos * np.log(p_pos))))

    return {
        "cosine_mean": round(cos_mean, 4),
        "lambda1_ratio": round(lam1_ratio, 4),
        "effective_rank": round(eff_rank, 1),
    }


@torch.no_grad()
def analyze_model(hf_id: str, sentences: list[str], device: str, batch_size: int = 128,
                  max_length: int = 64, n_pairs: int = 50_000) -> dict:
    tok = AutoTokenizer.from_pretrained(hf_id)
    mod = AutoModel.from_pretrained(hf_id).eval().to(device)
    n_layers = mod.config.num_hidden_layers + 1
    cls_buckets = [[] for _ in range(n_layers)]
    tok_buckets = [[] for _ in range(n_layers)]
    rng = np.random.default_rng(42)

    for start in range(0, len(sentences), batch_size):
        batch = sentences[start:start + batch_size]
        enc = tok(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        lengths = enc["attention_mask"].sum(dim=1).numpy()
        # Chọn 1 token nội dung ngẫu nhiên (bỏ [CLS] ở vị trí 0 và [SEP] ở cuối) giống Ethayarajh (2019)
        pick = [int(rng.integers(1, max(2, int(L) - 1))) for L in lengths]
        row_idx = torch.arange(len(batch), device=device)
        pick_t = torch.tensor(pick, device=device)

        enc = {k: v.to(device) for k, v in enc.items()}
        out = mod(**enc, output_hidden_states=True)
        for idx, h in enumerate(out.hidden_states):
            cls_buckets[idx].append(h[:, 0, :].detach().cpu().numpy())
            tok_buckets[idx].append(h[row_idx, pick_t, :].detach().cpu().numpy())

    del mod
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()

    res = {"cls": [], "token": []}
    for name, buckets in (("cls", cls_buckets), ("token", tok_buckets)):
        for idx in range(n_layers):
            H = np.concatenate(buckets[idx], axis=0)
            m = layer_metrics(H, n_pairs=n_pairs)
            m["layer"] = idx
            res[name].append(m)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "layer_anisotropy.json")
    ap.add_argument("--cache", type=Path, default=Path("/tmp/stsbenchmark.tsv.gz"))
    ap.add_argument("--batch-size", type=int, default=128)
    args = ap.parse_args()

    device = pick_device()
    sents = load_stsb_dev_sentences(args.cache)
    print(f"Device: {device} | Sentences: {len(sents)}")

    payload = {"device": device, "n_sentences": len(sents), "n_pairs": 50_000, "models": {}}
    for key, hf_id in MODELS.items():
        print(f"Running {key} ({hf_id}) ...")
        payload["models"][key] = analyze_model(hf_id, sents, device=device, batch_size=args.batch_size)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved: {args.out}")
    for key, modes in payload["models"].items():
        for mode, rows in modes.items():
            print(f"\n=== {key} ({mode}) ===")
            for r in rows:
                print(f"  L{r['layer']:2d} | cos={r['cosine_mean']:.4f} | lam1={r['lambda1_ratio']*100:5.2f}% | eff_rank={r['effective_rank']:5.1f}")


if __name__ == "__main__":
    main()
