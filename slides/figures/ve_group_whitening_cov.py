"""Vẽ 3 bản đồ nhiệt ma trận tương quan |R| trên dữ liệu BERT thật (24 kênh đầu, k=4 nhóm, g=6):
    (a) Trước làm trắng
    (b) Sau làm trắng nhóm (khối đường chéo 6x6 thành I)
    (c) Sau làm trắng toàn phần (toàn ma trận thành I)

Sản phẩm:
    slides/figures/group_whitening_cov.png

Chạy lại:
    python3 slides/figures/ve_group_whitening_cov.py
    python3 slides/figures/ve_group_whitening_cov.py --download
"""
import argparse
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

RELEASE_URL = (
    "https://github.com/NgocNhoNguyen2605n/WhitenedCSE-CS115/"
    "releases/download/b-eval/bert_cls.tar.gz"
)
DEFAULT_DATA = Path(__file__).resolve().parents[2] / "outputs" / "b_eval" / "bert_cls"


def ensure_data(data_dir: Path, download: bool) -> Path:
    p = data_dir / "emb_wiki.npy"
    if p.exists():
        return p
    if not download:
        raise FileNotFoundError(f"Thiếu {p}. Chạy thêm cờ --download.")
    data_dir.parent.mkdir(parents=True, exist_ok=True)
    tar_path = data_dir.parent / "bert_cls.tar.gz"
    urllib.request.urlretrieve(RELEASE_URL, tar_path)
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(data_dir.parent)
    tar_path.unlink(missing_ok=True)
    return p


def zca_inv_sqrt(cov: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    w, u = np.linalg.eigh(cov)
    w = np.clip(w, 0.0, None) + eps
    return (u * (w ** -0.5)) @ u.T


def abs_corr(x: np.ndarray) -> np.ndarray:
    xc = x - x.mean(axis=0)
    cov = (xc.T @ xc) / len(x)
    sd = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
    return np.abs(cov / np.outer(sd, sd))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("group_whitening_cov.png"))
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()

    emb = np.load(ensure_data(args.data, args.download)).astype(np.float64)
    # Lấy 24 kênh đầu trên 20 000 câu Wikipedia thật; chia k = 4 nhóm (g = 6)
    d, g = 24, 6
    z = emb[:, :d]
    z = z - z.mean(axis=0)

    # (a) Trước làm trắng
    r_raw = abs_corr(z)

    # (b) Làm trắng nhóm (ZCA từng khối 6x6)
    h_group = np.zeros_like(z)
    for i in range(0, d, g):
        zi = z[:, i:i + g]
        ci = (zi.T @ zi) / len(zi)
        h_group[:, i:i + g] = zi @ zca_inv_sqrt(ci)
    r_group = abs_corr(h_group)

    # (c) Làm trắng toàn phần (ZCA trên cả 24 kênh)
    c_full = (z.T @ z) / len(z)
    h_full = z @ zca_inv_sqrt(c_full)
    r_full = abs_corr(h_full)

    fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.0), dpi=220)
    fig.patch.set_facecolor("white")

    panels = [
        (r_raw, "(a) Trước làm trắng", False),
        (r_group, "(b) Làm trắng nhóm (k=4, g=6)", True),
        (r_full, "(c) Làm trắng toàn phần", False),
    ]

    im = None
    for ax, (mat, title, draw_blocks) in zip(axes, panels):
        im = ax.imshow(mat, cmap="Blues", vmin=0.0, vmax=1.0, interpolation="nearest")
        if draw_blocks:
            for i in range(0, d, g):
                rect = Rectangle((i - 0.5, i - 0.5), g, g,
                                 fill=False, edgecolor="#C62828", lw=1.1, ls="--")
                ax.add_patch(rect)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("0.4")
            spine.set_linewidth(0.8)
        ax.set_xlabel(title, fontsize=10.0, fontweight="bold", labelpad=7)

    fig.subplots_adjust(left=0.02, right=0.90, top=0.96, bottom=0.14, wspace=0.10)
    cax = fig.add_axes([0.92, 0.17, 0.016, 0.76])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("|Tương quan|", fontsize=9)
    cbar.ax.tick_params(labelsize=8.5)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Đã lưu: {args.out}")


if __name__ == "__main__":
    main()
