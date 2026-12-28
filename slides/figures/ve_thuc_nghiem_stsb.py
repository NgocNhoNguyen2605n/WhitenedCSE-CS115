"""Vẽ hình minh họa phân bố 2D (PCA, hệt phong cách Slide 7) trên tập dữ liệu thực nghiệm STS-B test
cho 3 mô hình trong bảng kết quả (BERT [CLS], SimCSE, WhitenedCSE).

Sản phẩm:
    slides/figures/thuc_nghiem_stsb_3_mo_hinh.png

Chạy lại:
    python3 -W ignore slides/figures/ve_thuc_nghiem_stsb.py
"""
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "outputs" / "b_eval"
OUT_PATH = Path(__file__).with_name("thuc_nghiem_stsb_3_mo_hinh.png")

VARIANTS = [
    ("bert_cls", "(a) BERT [CLS]"),
    ("simcse", "(b) SimCSE"),
    ("wcse_cbp", "(c) WhitenedCSE"),
]


def pca_2d(emb: np.ndarray, idx: np.ndarray):
    xc = emb - emb.mean(axis=0)
    cov = (xc.T @ xc) / len(emb)
    eigvals, evecs = np.linalg.eigh(cov)
    v1, v2 = evecs[:, -1], evecs[:, -2]
    x = np.einsum("ij,j->i", xc[idx], v1)
    y = np.einsum("ij,j->i", xc[idx], v2)
    ratio = float(np.sqrt(max(eigvals[-1], 1e-12) / max(eigvals[-2], 1e-12)))
    return x, y, ratio


def main():
    meta = json.loads((DATA_ROOT / "bert_cls" / "stsb_meta.json").read_text(encoding="utf-8"))
    splits = np.asarray(meta["split"])
    test_mask = splits == "test"

    rng = np.random.default_rng(42)
    # Lấy 500 câu từ tập STS-B test (2 758 câu lẻ)
    n_test_sents = int(test_mask.sum()) * 2
    idx_plot = rng.choice(n_test_sents, size=500, replace=False)

    plt.rcParams.update({"font.family": "sans-serif"})
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.65), dpi=240)
    fig.patch.set_facecolor("white")

    for ax, (variant, label) in zip(axes, VARIANTS):
        s1 = np.load(DATA_ROOT / variant / "emb_stsb_s1.npy").astype(np.float64)[test_mask]
        s2 = np.load(DATA_ROOT / variant / "emb_stsb_s2.npy").astype(np.float64)[test_mask]
        emb = np.vstack([s1, s2])
        x, y, ratio = pca_2d(emb, idx_plot)

        lim = float(np.percentile(np.abs(np.concatenate([x, y])), 99.5)) * 1.12
        ax.scatter(x, y, s=11, alpha=0.72, color="tab:blue", linewidths=0)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(labelsize=9.5, colors="0.3")
        ax.set_xlabel(label, fontsize=12.0, fontweight="bold", labelpad=8)
        for spine in ax.spines.values():
            spine.set_color("0.35")
            spine.set_linewidth(0.9)
        print(f"  {variant:10s} | {label:18s} | σ1/σ2 = {ratio:.2f}")

    fig.tight_layout(w_pad=1.6)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=240, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Đã lưu: {OUT_PATH}")


if __name__ == "__main__":
    main()
