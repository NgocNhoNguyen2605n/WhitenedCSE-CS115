"""Minh hoạ trực quan sự khác biệt giữa làm trắng PCA và ZCA trên dữ liệu BERT thật (Wikipedia).

Trích 2 chiều tương quan mạnh nhất (chiều 273 và 752, r = 0,923) từ 20 000 câu Wikipedia
của `bert-base-uncased` ([CLS], release `b-eval`), rồi áp dụng PCA và ZCA whitening.

Sản phẩm:
    slides/figures/pca_vs_zca.png

Chạy lại:
    python3 slides/figures/ve_pca_vs_zca.py
    python3 slides/figures/ve_pca_vs_zca.py --download
"""
import argparse
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

RELEASE_URL = (
    "https://github.com/NgocNhoNguyen2605n/WhitenedCSE-CS115/"
    "releases/download/b-eval/bert_cls.tar.gz"
)
DEFAULT_DATA = Path(__file__).resolve().parents[2] / "outputs" / "b_eval" / "bert_cls"
CHANNELS = (273, 752)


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("pca_vs_zca.png"))
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()

    emb = np.load(ensure_data(args.data, args.download)).astype(np.float64)
    x_all = emb[:, list(CHANNELS)]
    x_all = x_all - x_all.mean(axis=0)

    # Ước lượng hiệp phương sai và phân rã trị riêng trên toàn bộ 20 000 câu
    cov = (x_all.T @ x_all) / len(x_all)
    corr = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])
    eigvals, u = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals, u = eigvals[order], u[:, order]
    if u[0, 0] < 0:
        u[:, 0] = -u[:, 0]

    w_pca = u @ np.diag(eigvals ** -0.5)
    w_zca = w_pca @ u.T

    # Lấy mẫu 500 câu thật để vẽ cho rõ nét
    rng = np.random.default_rng(42)
    idx_sub = rng.choice(len(x_all), size=500, replace=False)
    x = x_all[idx_sub]
    x_pca = x @ w_pca
    x_zca = x @ w_zca

    # Chọn 2 câu mốc thật ở góc trên bên phải (nằm trong phần phân bố chính, không quá ngoại lai)
    q1 = (x[:, 0] > 0) & (x[:, 1] > 0) & (np.linalg.norm(x_zca, axis=1) < 2.6)
    cand = np.where(q1)[0]
    # A: câu nghiêng về trục ngang/phải; B: câu nghiêng về trục dọc/trên
    ang_zca = np.arctan2(x_zca[cand, 1], x_zca[cand, 0])
    idx_a = int(cand[np.argmax((ang_zca < 0.7) * np.linalg.norm(x_zca[cand], axis=1))])
    idx_b = int(cand[np.argmax((ang_zca > 1.0) * np.linalg.norm(x_zca[cand], axis=1))])

    lim_raw = float(np.percentile(np.abs(x), 99.0)) * 1.15
    lim_w = 3.4

    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.2), dpi=220)
    fig.patch.set_facecolor("white")

    panels = [
        (x, "(a) Dữ liệu gốc (elip)", lim_raw),
        (x_pca, "(b) Làm trắng PCA (bị xoay)", lim_w),
        (x_zca, "(c) Làm trắng ZCA (giữ hướng)", lim_w),
    ]

    for ax, (pts, title, lim) in zip(axes, panels):
        ax.axhline(0, color="0.85", lw=0.8, zorder=0)
        ax.axvline(0, color="0.85", lw=0.8, zorder=0)
        ax.scatter(pts[:, 0], pts[:, 1], s=10, alpha=0.45, color="tab:blue", linewidths=0, zorder=2)

        for idx, col, lbl in [(idx_a, "#C62828", "A"), (idx_b, "#2E7D32", "B")]:
            px, py = pts[idx, 0], pts[idx, 1]
            ax.annotate("", xy=(px, py), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="-|>,head_length=0.4,head_width=0.22",
                                        color=col, lw=1.4), zorder=4)
            ax.scatter([px], [py], s=42, color=col, edgecolor="white", lw=0.7, zorder=5)
            norm = max(np.hypot(px, py), 1e-6)
            ox, oy = px + 0.11 * lim * (px / norm), py + 0.11 * lim * (py / norm)
            ax.text(ox, oy, lbl, color=col, fontsize=9.5,
                    fontweight="bold", ha="center", va="center", zorder=6)

        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("0.4")
            spine.set_linewidth(0.8)
        ax.set_xlabel(title, fontsize=10.2, fontweight="bold", labelpad=7)

    fig.tight_layout(w_pad=1.4)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Đã lưu: {args.out} (kênh {CHANNELS}, r = {corr:.3f})")


if __name__ == "__main__":
    main()
