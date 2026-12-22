"""Xuất ảnh PNG 300 DPI tách riêng 2 hình minh họa cho Slide 3 (không chứa chữ tiêu đề bullet) và Slide 4."""
import math
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Polygon, Circle, FancyArrow


OUT_DIR = Path(__file__).resolve().parent.parent / "figures"

C_DARK = "#111111"
C_SENT = "#9E1B1B"
C_ARROW = "#CCCCCC"
C_ENC_LINE = "#525299"
C_ENC_FILL = "#F5F5FD"
C_VEC_LINE = "#555555"
C_ORANGE = "#FDCFA2"
C_BLUE = "#B2B2FF"
C_GREEN = "#88B88E"
C_CONN = "#1A3A8A"
C_HIGH = "#147A14"
C_LOW = "#A61414"


def _gray_arrow(ax, x, cy, w=0.58, h=0.14, hw=0.30, hl=0.20):
    ax.add_patch(FancyArrow(
        x, cy, w - hl, 0, width=h, head_width=hw, head_length=hl,
        facecolor=C_ARROW, edgecolor="none", length_includes_head=False
    ))


def _encoder(ax, left, top, w, h, inset=0.22):
    pts = [
        (left, top),
        (left + w, top + inset),
        (left + w, top + h - inset),
        (left, top + h),
    ]
    ax.add_patch(Polygon(pts, closed=True, facecolor=C_ENC_FILL,
                         edgecolor=C_ENC_LINE, linewidth=1.6))
    ax.text(left + w / 2, top + h / 2, "Encoder", ha="center", va="center",
            fontsize=17, color=C_DARK, family="sans-serif")


def _vec_box(ax, left, cy, w=2.05, h=0.44, col=C_ORANGE):
    top = cy - h / 2
    ax.add_patch(FancyBboxPatch(
        (left, top), w, h, boxstyle="round,pad=0,rounding_size=0.11",
        facecolor="white", edgecolor=C_VEC_LINE, linewidth=1.3
    ))
    cw, ch = 0.22, 0.28
    for dx in (0.11, 0.41, 1.42, 1.72):
        ax.add_patch(patches.Rectangle(
            (left + dx, cy - ch / 2), cw, ch, facecolor=col, edgecolor="none"
        ))
    ax.text(left + 1.025, cy, "• • •", ha="center", va="center",
            fontsize=13, fontweight="bold", color=C_DARK)


def draw_ma_hoa_1(out_path: Path):
    """Chỉ hình phần 1 (1 câu -> Encoder -> vector), cùng hệ tọa độ ngang với hình 2."""
    fig, ax = plt.subplots(figsize=(13.1, 1.45), dpi=300)
    ax.set_xlim(0.2, 13.3)
    ax.set_ylim(1.45, 0.0)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    y0 = 0.725
    ax.text(5.98, y0, "“Hãy ôn thi Toán cho Khoa học Máy tính.”",
            ha="right", va="center", fontsize=17.5, color=C_SENT)
    _gray_arrow(ax, 6.20, y0)
    _encoder(ax, 6.95, y0 - 0.56, 1.35, 1.12, inset=0.16)
    _gray_arrow(ax, 8.45, y0)
    _vec_box(ax, 9.20, y0, col=C_ORANGE)

    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


def draw_ma_hoa_2(out_path: Path):
    """Chỉ hình phần 2 (3 câu -> Encoder -> 3 vector -> sim Cao/Thấp), cùng hệ tọa độ ngang với hình 1."""
    fig, ax = plt.subplots(figsize=(13.1, 2.75), dpi=300)
    ax.set_xlim(0.2, 13.3)
    ax.set_ylim(2.75, 0.0)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    rows = [
        (0.52, "“Hãy ôn thi Toán cho Khoa học Máy tính.”", C_ORANGE),
        (1.37, "“Môn Toán cho Khoa học Máy tính thật khó”", C_BLUE),
        (2.22, "“Trường đại học Công nghệ Thông tin.”", C_GREEN),
    ]
    for y, text, col in rows:
        ax.text(5.98, y, text, ha="right", va="center", fontsize=17.5, color=C_SENT)
        _gray_arrow(ax, 6.20, y)
        _gray_arrow(ax, 8.45, y)
        _vec_box(ax, 9.20, y, col=col)

    _encoder(ax, 6.95, 0.12, 1.35, 2.50, inset=0.28)

    sim_x, y_s1, y_s2, r = 11.95, 0.945, 1.795, 0.27
    for (x1, y1, x2, y2) in [
        (11.27, 0.52, sim_x - r - 0.02, y_s1 - 0.08),
        (11.27, 1.37, sim_x - r - 0.02, y_s1 + 0.08),
        (11.27, 1.37, sim_x - r - 0.02, y_s2 - 0.08),
        (11.27, 2.22, sim_x - r - 0.02, y_s2 + 0.08),
    ]:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=C_CONN, lw=1.3))

    for cy in (y_s1, y_s2):
        ax.add_patch(Circle((sim_x, cy), r, facecolor="white", edgecolor="#333333", lw=1.3))
        ax.text(sim_x, cy, "sim", ha="center", va="center", fontsize=13, color=C_DARK)

    ax.text(12.35, y_s1, "Cao", ha="left", va="center", fontsize=18.5, fontweight="bold", color=C_HIGH)
    ax.text(12.35, y_s2, "Thấp", ha="left", va="center", fontsize=18.5, fontweight="bold", color=C_LOW)

    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    draw_ma_hoa_1(OUT_DIR / "H0_ma_hoa_1.png")
    draw_ma_hoa_2(OUT_DIR / "H0_ma_hoa_2.png")
