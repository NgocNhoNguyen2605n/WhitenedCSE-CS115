"""Vẽ 3 ô 2D tối giản so sánh phân bố vector câu từ dữ liệu chạy thật (release `b-eval`):
    (a) BERT gốc (bert_cls)
    (b) Học tương phản (simcse)
    (c) Làm trắng (bert_whiten)

Sản phẩm:
    slides/figures/so_sanh_3_huong.png

Chạy lại:
    python3 slides/figures/ve_so_sanh_3_huong.py
    python3 slides/figures/ve_so_sanh_3_huong.py --download
"""
import argparse
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

RELEASE_BASE = (
    "https://github.com/NgocNhoNguyen2605n/WhitenedCSE-CS115/"
    "releases/download/b-eval"
)
DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "outputs" / "b_eval"
VARIANTS = [
    ("bert_cls", "(a) BERT gốc"),
    ("simcse", "(b) Học tương phản (SimCSE)"),
    ("bert_whiten", "(c) Làm trắng (BERT-whitening)"),
]


def ensure_variant(root: Path, variant: str, download: bool) -> Path:
    emb_path = root / variant / "emb_wiki.npy"
    if emb_path.exists():
        return emb_path
    if not download:
        raise FileNotFoundError(
            f"Thiếu {emb_path}. Chạy thêm cờ --download để tự tải từ release `b-eval`."
        )
    root.mkdir(parents=True, exist_ok=True)
    tar_path = root / f"{variant}.tar.gz"
    url = f"{RELEASE_BASE}/{variant}.tar.gz"
    print(f"Đang tải {url} ...")
    urllib.request.urlretrieve(url, tar_path)
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(root)
    tar_path.unlink(missing_ok=True)
    return emb_path


def pca_2d(emb: np.ndarray, idx: np.ndarray):
    """Chiếu PCA 2D từ hiệp phương sai trên toàn bộ 20 000 câu."""
    xc = emb - emb.mean(axis=0)
    cov = (xc.T @ xc) / len(emb)
    eigvals, evecs = np.linalg.eigh(cov)
    v1, v2 = evecs[:, -1], evecs[:, -2]
    x = np.einsum("ij,j->i", xc[idx], v1)
    y = np.einsum("ij,j->i", xc[idx], v2)
    ratio = float(np.sqrt(max(eigvals[-1], 1e-12) / max(eigvals[-2], 1e-12)))
    return x, y, ratio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("so_sanh_3_huong.png"))
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()

    rng = np.random.default_rng(42)
    idx_plot = rng.choice(20000, size=500, replace=False)

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.5), dpi=220)
    fig.patch.set_facecolor("white")

    for ax, (variant, label) in zip(axes, VARIANTS):
        emb = np.load(ensure_variant(args.root, variant, args.download)).astype(np.float64)
        x, y, ratio = pca_2d(emb, idx_plot)

        lim = float(np.percentile(np.abs(np.concatenate([x, y])), 99.5)) * 1.12
        ax.scatter(x, y, s=8, alpha=0.75, color="tab:blue", linewidths=0)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(labelsize=8, colors="0.3")
        ax.set_xlabel(label, fontsize=10.5, fontweight="bold", labelpad=8)
        for spine in ax.spines.values():
            spine.set_color("0.35")
            spine.set_linewidth(0.8)

        print(f"  {variant:12s} | {label:32s} | σ1/σ2 = {ratio:.2f}")

    fig.tight_layout(w_pad=1.6)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Đã lưu: {args.out}")


if __name__ == "__main__":
    main()
