"""Tạo tệp PowerPoint (.pptx) và ảnh PNG tối giản cho hình Uniformity & Alignment (Slide 4)."""
import math
from pathlib import Path
try:
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
    from pptx.util import Inches, Pt
    HAS_PPTX = True
except ImportError:
    HAS_PPTX = False

import matplotlib.pyplot as plt
from matplotlib.patches import Circle


C_BORDER_HEX = "#333333"
C_BLUE_HEX = "#5B7EA8"
C_AMBER_HEX = "#D4944C"
C_TEXT_HEX = "#1A1A1A"
FONT = "Arial"

PTS_UNIFORM = [
    (8, 1.15), (32, 1.07), (56, 1.18), (80, 1.11), (104, 1.16), (128, 1.08),
    (152, 1.17), (176, 1.10), (200, 1.16), (224, 1.07), (248, 1.18),
    (272, 1.11), (296, 1.15), (320, 1.08), (344, 1.16),
]
PTS_ALIGN_AMBER = [(-0.84, -0.75), (-0.68, -0.86), (-0.75, -0.64)]
PTS_ALIGN_BLUE = [
    (0.71, -0.73), (0.86, -0.62), (0.64, -0.57),
    (0.66, 0.66), (0.82, 0.55), (0.60, 0.79),
    (-0.68, 0.64), (-0.84, 0.53), (-0.60, 0.77),
]


def build_pptx(out_path: Path):
    if not HAS_PPTX:
        return
    c_border = RGBColor(0x33, 0x33, 0x33)
    c_blue = RGBColor(0x5B, 0x7E, 0xA8)
    c_amber = RGBColor(0xD4, 0x94, 0x4C)
    c_text = RGBColor(0x1A, 0x1A, 0x1A)

    def add_circle_outline(slide, cx, cy, r):
        shp = slide.shapes.add_shape(
            MSO_SHAPE.OVAL,
            Inches(cx - r), Inches(cy - r), Inches(2 * r), Inches(2 * r),
        )
        shp.fill.solid()
        shp.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        shp.line.color.rgb = c_border
        shp.line.width = Pt(1.2)

    def add_dot(slide, x, y, r=0.075, color=c_blue):
        shp = slide.shapes.add_shape(
            MSO_SHAPE.OVAL,
            Inches(x - r), Inches(y - r), Inches(2 * r), Inches(2 * r),
        )
        shp.fill.solid()
        shp.fill.fore_color.rgb = color
        shp.line.fill.background()

    def add_label(slide, cx, y, text, width=3.4):
        tb = slide.shapes.add_textbox(
            Inches(cx - width / 2), Inches(y), Inches(width), Inches(0.45),
        )
        tf = tb.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run = p.add_run()
        run.text = text
        run.font.name = FONT
        run.font.size = Pt(18)
        run.font.bold = True
        run.font.color.rgb = c_text

    prs = Presentation()
    prs.slide_width = Inches(9.6)
    prs.slide_height = Inches(4.2)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    cy, R = 1.85, 1.45
    cx_l, cx_r = 2.55, 7.05

    add_circle_outline(slide, cx_l, cy, R)
    for ang, rad in PTS_UNIFORM:
        th = math.radians(ang)
        add_dot(slide, cx_l + rad * math.cos(th), cy - rad * math.sin(th), color=c_blue)
    add_label(slide, cx_l, 3.52, "Uniformity")

    add_circle_outline(slide, cx_r, cy, R)
    for dx, dy in PTS_ALIGN_AMBER:
        add_dot(slide, cx_r + dx, cy + dy, color=c_amber)
    for dx, dy in PTS_ALIGN_BLUE:
        add_dot(slide, cx_r + dx, cy + dy, color=c_blue)
    add_label(slide, cx_r, 3.52, "Alignment")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    print(f"Saved: {out_path}")


def build_png(out_path: Path):
    fig, ax = plt.subplots(figsize=(9.6, 4.2), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0.0, 9.6)
    ax.set_ylim(4.2, 0.0)
    ax.set_aspect("equal")
    ax.axis("off")

    cy, R, r_dot = 1.85, 1.45, 0.075
    cx_l, cx_r = 2.55, 7.05

    ax.add_patch(Circle((cx_l, cy), R, facecolor="white", edgecolor=C_BORDER_HEX, lw=1.4))
    for ang, rad in PTS_UNIFORM:
        th = math.radians(ang)
        ax.add_patch(Circle((cx_l + rad * math.cos(th), cy - rad * math.sin(th)),
                            r_dot, facecolor=C_BLUE_HEX, edgecolor="none"))
    ax.text(cx_l, 3.74, "Uniformity", ha="center", va="center",
            fontsize=22, fontweight="bold", color=C_TEXT_HEX, family="sans-serif")

    ax.add_patch(Circle((cx_r, cy), R, facecolor="white", edgecolor=C_BORDER_HEX, lw=1.4))
    for dx, dy in PTS_ALIGN_AMBER:
        ax.add_patch(Circle((cx_r + dx, cy + dy), r_dot, facecolor=C_AMBER_HEX, edgecolor="none"))
    for dx, dy in PTS_ALIGN_BLUE:
        ax.add_patch(Circle((cx_r + dx, cy + dy), r_dot, facecolor=C_BLUE_HEX, edgecolor="none"))
    ax.text(cx_r, 3.74, "Alignment", ha="center", va="center",
            fontsize=22, fontweight="bold", color=C_TEXT_HEX, family="sans-serif")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    build_pptx(here / "H0_dong_deu_can_chinh.pptx")
    build_png(here.parent / "figures" / "H0_dong_deu_can_chinh.png")
