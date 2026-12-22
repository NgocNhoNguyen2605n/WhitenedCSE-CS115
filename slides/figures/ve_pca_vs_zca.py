"""Minh hoạ trực quan sự khác biệt giữa làm trắng PCA và ZCA trên dữ liệu 2D.

Sản phẩm:
    slides/figures/pca_vs_zca.png

Chạy lại:
    python3 slides/figures/ve_pca_vs_zca.py
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def main():
    rng = np.random.default_rng(7)
    n = 350

    # Sinh dữ liệu Gauss 2D dạng elip nghiêng 35 độ
    raw = rng.normal(size=(n, 2))
    theta = np.radians(35.0)
    rot = np.array([[np.cos(theta), -np.sin(theta)],
                    [np.sin(theta),  np.cos(theta)]])
    scale = np.diag([2.4, 0.75])
    x = raw @ scale @ rot.T
    x = x - x.mean(axis=0)

    # Phân rã trị riêng ma trận hiệp phương sai
    cov = (x.T @ x) / n
    eigvals, u = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals, u = eigvals[order], u[:, order]
    # Đảm bảo trục chính đầu hướng về phía dương x để hình dễ quan sát
    if u[0, 0] < 0:
        u[:, 0] = -u[:, 0]

    w_pca = u @ np.diag(eigvals ** -0.5)
    w_zca = w_pca @ u.T

    x_pca = x @ w_pca
    x_zca = x @ w_zca

    # Chọn 2 điểm mốc cố định (đầu mũi nhọn phải trên và mép trên trái) để theo dõi hướng xoay
    idx_a = int(np.argmax(x[:, 0] + 0.5 * x[:, 1]))
    idx_b = int(np.argmax(-0.5 * x[:, 0] + x[:, 1]))

    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.2), dpi=220)
    fig.patch.set_facecolor("white")

    panels = [
        (x, "(a) Dữ liệu gốc (elip)", 6.5),
        (x_pca, "(b) Làm trắng PCA (bị xoay)", 4.0),
        (x_zca, "(c) Làm trắng ZCA (giữ hướng)", 4.0),
    ]

    for ax, (pts, title, lim) in zip(axes, panels):
        ax.axhline(0, color="0.85", lw=0.8, zorder=0)
        ax.axvline(0, color="0.85", lw=0.8, zorder=0)
        ax.scatter(pts[:, 0], pts[:, 1], s=10, alpha=0.45, color="tab:blue", linewidths=0, zorder=2)

        # Vẽ 2 điểm mốc và mũi tên từ gốc O để thấy rõ hướng xoay / giữ hướng
        for idx, col, lbl in [(idx_a, "#C62828", "A"), (idx_b, "#2E7D32", "B")]:
            px, py = pts[idx, 0], pts[idx, 1]
            ax.annotate("", xy=(px, py), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="-|>,head_length=0.4,head_width=0.22",
                                        color=col, lw=1.4), zorder=4)
            ax.scatter([px], [py], s=42, color=col, edgecolor="white", lw=0.7, zorder=5)
            ax.text(px * 1.13, py * 1.13, lbl, color=col, fontsize=9.5,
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
    out_path = Path(__file__).with_name("pca_vs_zca.png")
    fig.savefig(out_path, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Đã lưu: {out_path}")


if __name__ == "__main__":
    main()
