"""Tự kiểm chứng các chiến lược làm trắng (PCA, ZCA, Group-whitening, SGW) trên embedding BERT thật (Giai đoạn B).

Dữ liệu: outputs/b_eval/{bert_cls,bert_avgfl,simcse,wcse_cbp} (20.000 câu Wiki + 1.500 cặp STS-B dev).
Đo trực tiếp trên CPU:
  1) Điểm Spearman x100 trên STS-B dev khi ước lượng làm trắng trên 20k Wiki vs mini-batch N=64.
  2) Độ ổn định trục giữa các batch (cosine trung bình của cùng 1 câu qua 2 batch N=64 khác nhau) -> chứng minh PCA bị axis swapping còn ZCA thì ổn định.
"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[2]
B_DIR = ROOT / "outputs" / "b_eval"


def load_emb(variant: str):
    d = B_DIR / variant
    wiki = np.load(d / "emb_wiki.npy").astype(np.float64)
    s1 = np.load(d / "emb_stsb_s1.npy").astype(np.float64)
    s2 = np.load(d / "emb_stsb_s2.npy").astype(np.float64)
    scores = np.array(json.loads((d / "stsb_meta.json").read_text())["score"], dtype=np.float64)
    return wiki, s1, s2, scores


def stsb_spearman(s1: np.ndarray, s2: np.ndarray, scores: np.ndarray) -> float:
    n1 = np.linalg.norm(s1, axis=1, keepdims=True)
    n2 = np.linalg.norm(s2, axis=1, keepdims=True)
    cos = np.sum((s1 / np.maximum(n1, 1e-12)) * (s2 / np.maximum(n2, 1e-12)), axis=1)
    return float(spearmanr(cos, scores).statistic * 100.0)


def fit_whitening(X: np.ndarray, mode: str, g: int = 6, eps: float = 1e-5, perm=None):
    mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu
    N, D = Xc.shape
    if mode in ("pca", "zca"):
        cov = (Xc.T @ Xc) / N
        w, u = np.linalg.eigh(cov)
        w = np.maximum(w, 0.0) + eps
        inv_sqrt = w ** -0.5
        if mode == "pca":
            W = u * inv_sqrt
        else:
            W = (u * inv_sqrt) @ u.T
        return mu, W, None
    elif mode in ("group", "sgw"):
        if perm is None:
            perm = np.arange(D)
        Xp = Xc[:, perm]
        blocks = []
        for i in range(0, D, g):
            Xi = Xp[:, i:i + g]
            ci = (Xi.T @ Xi) / N
            w, u = np.linalg.eigh(ci)
            w = np.maximum(w, 0.0) + eps
            Wi = (u * (w ** -0.5)) @ u.T
            blocks.append(Wi)
        return mu, blocks, perm
    raise ValueError(mode)


def apply_whitening(X: np.ndarray, mu, W_or_blocks, perm=None, g: int = 6):
    Xc = X - mu
    if perm is None:
        return Xc @ W_or_blocks
    Xp = Xc[:, perm]
    out = np.empty_like(Xp)
    for k, Wi in enumerate(W_or_blocks):
        i = k * g
        out[:, i:i + g] = Xp[:, i:i + g] @ Wi
    inv_perm = np.argsort(perm)
    return out[:, inv_perm]


def batch_axis_stability(wiki: np.ndarray, probe: np.ndarray, mode: str, g: int = 6,
                         batch_size: int = 64, n_trials: int = 20, seed: int = 42) -> float:
    """Đo cosine trung bình giữa biểu diễn cùng 1 câu khi dùng 2 batch N=64 khác nhau."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_trials):
        idx1 = rng.choice(len(wiki), size=batch_size, replace=False)
        idx2 = rng.choice(len(wiki), size=batch_size, replace=False)
        m1 = fit_whitening(wiki[idx1], mode, g=g)
        m2 = fit_whitening(wiki[idx2], mode, g=g)
        h1 = apply_whitening(probe, *m1, g=g)
        h2 = apply_whitening(probe, *m2, g=g)
        u1 = h1 / np.maximum(np.linalg.norm(h1, axis=1, keepdims=True), 1e-12)
        u2 = h2 / np.maximum(np.linalg.norm(h2, axis=1, keepdims=True), 1e-12)
        vals.append(float(np.mean(np.sum(u1 * u2, axis=1))))
    return float(np.mean(vals))


def main():
    rng = np.random.default_rng(42)
    out = {}
    for var in ("bert_cls", "bert_avgfl", "simcse", "wcse_cbp"):
        wiki, s1, s2, scores = load_emb(var)
        raw = stsb_spearman(s1, s2, scores)
        res = {"raw_stsb_dev": round(raw, 2)}

        # Làm trắng hậu kỳ ước lượng trên 20.000 câu Wiki
        for mode, g in [("pca", 768), ("zca", 768), ("group", 6), ("group", 64)]:
            m = fit_whitening(wiki, mode, g=g)
            sp = stsb_spearman(apply_whitening(s1, *m, g=g), apply_whitening(s2, *m, g=g), scores)
            res[f"{mode}_g{g}_wiki20k"] = round(sp, 2)

        # SGW hậu kỳ (g=6, trung bình 5 hoán vị) trên 20k Wiki
        sgw_scores = []
        for _ in range(5):
            perm = rng.permutation(wiki.shape[1])
            m = fit_whitening(wiki, "sgw", g=6, perm=perm)
            sgw_scores.append(stsb_spearman(apply_whitening(s1, *m, g=6), apply_whitening(s2, *m, g=6), scores))
        res["sgw_g6_wiki20k"] = round(float(np.mean(sgw_scores)), 2)

        # Làm trắng trên mini-batch N=64 (trung bình 10 batch)
        for mode, g in [("pca", 768), ("zca", 768), ("group", 6)]:
            sps = []
            for _ in range(10):
                idx = rng.choice(len(wiki), size=64, replace=False)
                m = fit_whitening(wiki[idx], mode, g=g)
                sps.append(stsb_spearman(apply_whitening(s1, *m, g=g), apply_whitening(s2, *m, g=g), scores))
            res[f"{mode}_g{g}_batch64"] = round(float(np.mean(sps)), 2)

        # Độ ổn định trục giữa 2 batch N=64 (axis swapping)
        probe = s1[:300]
        res["axis_stability_pca_b64"] = round(batch_axis_stability(wiki, probe, "pca"), 4)
        res["axis_stability_zca_b64"] = round(batch_axis_stability(wiki, probe, "zca"), 4)
        res["axis_stability_group6_b64"] = round(batch_axis_stability(wiki, probe, "group", g=6), 4)

        out[var] = res

    out_path = Path(__file__).resolve().parent / "verify_whitening_table.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
