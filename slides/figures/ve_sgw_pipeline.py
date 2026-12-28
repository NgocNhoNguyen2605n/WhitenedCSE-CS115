"""Vẽ sơ đồ pipeline tối giản, chữ lớn dễ đọc trên máy chiếu cho quy trình SGW (Slide 17):
  Đầu vào Z̄ (N×d) -> 1. Xáo cột (P) & chia k nhóm -> 2. Làm trắng ZCA từng nhóm -> 3. Xáo ngược (Pᵀ) -> Đầu ra H (N×d).

Sản phẩm:
    slides/figures/sgw_pipeline.png

Chạy lại:
    python3 slides/figures/ve_sgw_pipeline.py
"""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

OUT_PATH = Path(__file__).with_name("sgw_pipeline.png")


def draw_matrix(ax, x0, y0, col_labels, col_fills, col_edges, title, subtitle="",
                n_rows=4, cw=0.34, rh=0.29, split_after=None, split_gap=0.24,
                group_boxes=None, bold_labels=False):
    xs = []
    cur_x = x0
    for idx in range(len(col_labels)):
        xs.append(cur_x)
        cur_x += cw
        if split_after is not None and idx == split_after:
            cur_x += split_gap
    total_w = cur_x - x0
    total_h = n_rows * rh

    for c_idx, cx in enumerate(xs):
        fill = col_fills[c_idx]
        edge = col_edges[c_idx]
        for r in range(n_rows):
            ry = y0 + (n_rows - 1 - r) * rh
            rect = Rectangle((cx, ry), cw, rh, facecolor=fill, edgecolor=edge, lw=0.95, zorder=2)
            ax.add_patch(rect)
        ax.text(
            cx + cw / 2, y0 + total_h + 0.17, col_labels[c_idx],
            ha="center", va="center", fontsize=12.5,
            fontweight="bold",
            color="#1E293B", zorder=4,
        )

    if group_boxes:
        for (c_start, c_end, g_edge, g_label) in group_boxes:
            gx = xs[c_start] - 0.055
            gw = (xs[c_end] + cw) - xs[c_start] + 0.11
            box = FancyBboxPatch(
                (gx, y0 - 0.055), gw, total_h + 0.11,
                boxstyle="round,pad=0.02,rounding_size=0.06",
                facecolor="none", edgecolor=g_edge, lw=1.7, ls="--", zorder=5,
            )
            ax.add_patch(box)
            ax.text(
                gx + gw / 2, y0 - 0.27, g_label,
                ha="center", va="top", fontsize=11.5, fontweight="bold", color=g_edge,
            )

    cx_mid = x0 + total_w / 2
    ax.text(
        cx_mid, y0 + total_h + 0.50, title,
        ha="center", va="bottom", fontsize=14.2, fontweight="bold", color="#1A237E",
    )
    if subtitle:
        ax.text(
            cx_mid, y0 - (0.64 if group_boxes else 0.28), subtitle,
            ha="center", va="top", fontsize=11.4, color="#37474F",
        )
    return x0, x0 + total_w, y0 + total_h / 2


def draw_arrow(ax, x1, x2, y, top_label, bot_label=""):
    arr = FancyArrowPatch(
        (x1, y), (x2, y),
        arrowstyle="-|>,head_length=7.0,head_width=4.5",
        color="#263238", lw=2.0, zorder=4,
    )
    ax.add_patch(arr)
    xm = (x1 + x2) / 2
    ax.text(xm, y + 0.19, top_label, ha="center", va="bottom",
            fontsize=12.2, fontweight="bold", color="#1E293B")
    if bot_label:
        ax.text(xm, y - 0.19, bot_label, ha="center", va="top",
                fontsize=11.0, color="#37474F")


def main():
    plt.rcParams.update({"font.family": "sans-serif"})
    fig, ax = plt.subplots(figsize=(14.4, 3.65), dpi=260)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    C_NEU_BG, C_NEU_ED = "#F5F7FA", "#78909C"
    C_G1_BG, C_G1_ED = "#E3F2FD", "#1565C0"
    C_G1_W_BG = "#BBDEFB"
    C_G2_BG, C_G2_ED = "#ECEFF1", "#455A64"
    C_G2_W_BG = "#CFD8DC"
    C_OUT_BG, C_OUT_ED = "#E8F5E9", "#2E7D32"

    y0 = 1.02
    cw, rh = 0.36, 0.30

    # 1) Đầu vào Z̄ (N × d)
    _, r1, ym = draw_matrix(
        ax, x0=0.45, y0=y0,
        col_labels=["1", "2", "3", "4", "5", "6"],
        col_fills=[C_NEU_BG] * 6,
        col_edges=[C_NEU_ED] * 6,
        title=r"Đầu vào $\bar{\mathbf{Z}}$",
        subtitle=r"$N$ câu $\times$ $d$ chiều",
        cw=cw, rh=rh,
    )
    ax.annotate(
        "", xy=(0.24, y0), xytext=(0.24, y0 + 4 * rh),
        arrowprops=dict(arrowstyle="<->", color="#546E7A", lw=1.4),
    )
    ax.text(0.05, ym, r"$N$", ha="center", va="center", fontsize=12.2, color="#37474F", fontweight="bold")

    # 2) Xáo cột (P) -> Chia k nhóm
    x2 = r1 + 2.15
    draw_arrow(ax, r1 + 0.18, x2 - 0.18, ym, "1. Xáo cột", r"$\times \mathbf{P}$, chia $k$ nhóm")

    _, r2, _ = draw_matrix(
        ax, x0=x2, y0=y0,
        col_labels=["4", "1", "6", "2", "5", "3"],
        col_fills=[C_G1_BG] * 3 + [C_G2_BG] * 3,
        col_edges=[C_G1_ED] * 3 + [C_G2_ED] * 3,
        title=r"Chia $k$ nhóm ($\bar{\mathbf{Z}}\mathbf{P}$)",
        subtitle=r"mỗi nhóm $g = d/k$ chiều",
        cw=cw, rh=rh,
        split_after=2, split_gap=0.24,
        group_boxes=[
            (0, 2, C_G1_ED, "Nhóm 0"),
            (3, 5, C_G2_ED, "Nhóm 1"),
        ],
    )

    # 3) ZCA từng nhóm
    x3 = r2 + 2.45
    draw_arrow(ax, r2 + 0.20, x3 - 0.20, ym, "2. Làm trắng ZCA", "riêng từng nhóm")

    _, r3, _ = draw_matrix(
        ax, x0=x3, y0=y0,
        col_labels=["4'", "1'", "6'", "2'", "5'", "3'"],
        col_fills=[C_G1_W_BG] * 3 + [C_G2_W_BG] * 3,
        col_edges=[C_G1_ED] * 3 + [C_G2_ED] * 3,
        title=r"Sau $\operatorname{GW}(\bar{\mathbf{Z}}\mathbf{P})$",
        subtitle=r"$\operatorname{Cov} = I$ trong từng nhóm",
        cw=cw, rh=rh,
        split_after=2, split_gap=0.24,
        group_boxes=[
            (0, 2, C_G1_ED, r"$\times \Sigma_0^{-1/2}$"),
            (3, 5, C_G2_ED, r"$\times \Sigma_1^{-1/2}$"),
        ],
        bold_labels=True,
    )

    # 4) Xáo ngược (Pᵀ) -> Đầu ra H
    x4 = r3 + 2.15
    draw_arrow(ax, r3 + 0.20, x4 - 0.18, ym, "3. Xáo ngược", r"$\times \mathbf{P}^\top$, ghép lại")

    _, r4, _ = draw_matrix(
        ax, x0=x4, y0=y0,
        col_labels=["1'", "2'", "3'", "4'", "5'", "6'"],
        col_fills=[C_OUT_BG] * 6,
        col_edges=[C_OUT_ED] * 6,
        title=r"Đầu ra $\mathbf{H}$",
        subtitle=r"về đúng thứ tự cột $1 \dots d$",
        cw=cw, rh=rh,
        bold_labels=True,
    )

    ax.set_xlim(-0.12, r4 + 0.25)
    ax.set_ylim(0.05, 3.10)
    ax.set_aspect("equal")
    ax.axis("off")

    fig.tight_layout(pad=0.10)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=260, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Đã lưu: {OUT_PATH}")


if __name__ == "__main__":
    main()
