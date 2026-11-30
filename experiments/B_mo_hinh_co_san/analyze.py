#!/usr/bin/env python3
"""Giai đoạn B — phân tích hình học embedding của các biến thể (CPU, numpy + matplotlib).

python experiments/B_mo_hinh_co_san/analyze.py <thư mục chứa các <variant>/ đã giải nén> [--out <thư mục ghi>]
Ghi ket_qua_b.json và figures/B_pho_tri_rieng.png.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

ORDER = ["bert_cls", "bert_avgfl", "bert_whiten", "simcse", "wcse_cbp", "wcse_cls"]
GS = [2, 6, 24, 96, 384, 768]


def l2n(X):
    return X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)


def align(a, b):
    return float(np.mean(np.sum((l2n(a) - l2n(b)) ** 2, axis=1)))


def uniform_and_cos(X):
    Xn = l2n(X)
    S = Xn @ Xn.T
    iu = np.triu_indices(len(X), 1)
    sq = np.clip(2 - 2 * S[iu], 0, None)
    return float(np.log(np.mean(np.exp(-2 * sq)))), float(np.mean(S[iu]))


def cov(X):
    Xc = X - X.mean(0)
    return Xc.T @ Xc / len(X)


def spectrum_stats(C):
    w = np.clip(np.linalg.eigvalsh(C)[::-1], 0, None)
    p = w / w.sum()
    nz = p[p > 0]
    return w, dict(hang_hieu_dung=float(np.exp(-(nz * np.log(nz)).sum())),
                   ti_le_top1=float(p[0]), ti_le_top10=float(p[:10].sum()))


def corr_structure(C, rng):
    sd = np.sqrt(np.clip(np.diag(C), 1e-12, None))
    R = np.abs(C / np.outer(sd, sd))
    d = len(R)
    out = dict(ke_nhau=float(np.mean(np.diag(R, 1))), moi_cap=float((R.sum() - np.trace(R)) / (d * (d - 1))))
    for g in (2, 6, 24, 96):
        blocks = [R[i:i + g, i:i + g] for i in range(0, d - d % g, g)]
        inside = float(np.mean([(b.sum() - np.trace(b)) / (g * (g - 1)) for b in blocks]))
        rand = []
        for _ in range(5):
            p = rng.permutation(d)
            Rp = R[np.ix_(p, p)]
            rand.append(np.mean([(Rp[i:i + g, i:i + g].sum() - g) / (g * (g - 1)) for i in range(0, d - d % g, g)]))
        out[f"trong_khoi_g{g}"] = inside
        out[f"ngau_nhien_g{g}"] = float(np.mean(rand))
    return out


def inv_sqrt(C, eps=1e-6):
    w, U = np.linalg.eigh(C)
    w = np.clip(w, 0, None) + eps
    return (U * w ** -0.5) @ U.T


def block_err(C, g, perm=None):
    S = C if perm is None else C[np.ix_(perm, perm)]
    d = len(S)
    W = np.zeros_like(S)
    for i in range(0, d, g):
        W[i:i + g, i:i + g] = inv_sqrt(S[i:i + g, i:i + g])
    return float(np.linalg.norm(W.T @ S @ W - np.eye(d)) / math.sqrt(d))


def block_errors(C, rng):
    d = len(C)
    res = {"khong_lam_trang": float(np.linalg.norm(C / np.mean(np.diag(C)) - np.eye(d)) / math.sqrt(d))}
    for g in GS:
        if d % g:
            continue
        res[f"g{g}_khong_hoan_vi"] = block_err(C, g)
        res[f"g{g}_co_hoan_vi"] = float(np.mean([block_err(C, g, rng.permutation(d)) for _ in range(5)]))
    return res


def load_json(p):
    return json.loads(p.read_text()) if p.exists() else None


def analyze_variant(vdir, rng):
    r = {"senteval": load_json(vdir / "senteval.json"), "mteb": load_json(vdir / "mteb.json"),
         "meta": load_json(vdir / "meta.json")}
    if not (vdir / "emb_wiki.npy").exists():
        return r, None
    wiki = np.load(vdir / "emb_wiki.npy").astype(np.float64)
    s1 = np.load(vdir / "emb_stsb_s1.npy").astype(np.float64)
    s2 = np.load(vdir / "emb_stsb_s2.npy").astype(np.float64)
    m = json.loads((vdir / "stsb_meta.json").read_text())
    pos = np.asarray(m["score"]) >= 4.0
    u, c = uniform_and_cos(wiki[:5000])
    C = cov(wiki)
    w, spec = spectrum_stats(C)
    r["hinh_hoc"] = dict(align=align(s1[pos], s2[pos]), so_cap_duong=int(pos.sum()), uniform=u, cos_tb=c, **spec)
    r["tuong_quan_kenh"] = corr_structure(C, rng)
    r["lam_trang_khoi"] = block_errors(C, rng)
    raw = vdir / "emb_wiki_cls_raw.npy"
    if raw.exists():
        Cr = cov(np.load(raw).astype(np.float64))
        r["tuong_quan_kenh_cls_raw"] = corr_structure(Cr, rng)
        r["lam_trang_khoi_cls_raw"] = block_errors(Cr, rng)
    return r, w


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent))
    a = ap.parse_args(argv)
    root, out = Path(a.root), Path(a.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    names = [n for n in ORDER if (root / n).is_dir()] + sorted(
        p.name for p in root.iterdir() if p.is_dir() and p.name not in ORDER)
    res, specs = {}, {}
    for n in names:
        res[n], w = analyze_variant(root / n, rng)
        if w is not None:
            specs[n] = w
    (out / "ket_qua_b.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    if specs:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for n, w in specs.items():
            ax.loglog(np.arange(1, len(w) + 1), np.clip(w / w.sum(), 1e-12, None), label=n)
        ax.set_xlabel("chỉ số trị riêng i")
        ax.set_ylabel("λ_i / Σλ")
        ax.set_title("Phổ trị riêng hiệp phương sai embedding (20k câu wiki)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "figures" / "B_pho_tri_rieng.png", dpi=150)
        plt.close(fig)
    print(f"Xong: {len(names)} biến thể → {out / 'ket_qua_b.json'}")
    return res


if __name__ == "__main__":
    main()
