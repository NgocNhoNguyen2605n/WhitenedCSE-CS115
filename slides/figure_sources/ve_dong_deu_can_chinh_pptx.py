"""Tạo tệp PowerPoint (.pptx) tối giản cho hình Tính đồng đều & Tính căn chỉnh (Slide 4)."""
import math
from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


C_BORDER = RGBColor(0x33, 0x33, 0x33)
C_BLUE = RGBColor(0x5B, 0x7E, 0xA8)
C_AMBER = RGBColor(0xD4, 0x94, 0x4C)
C_TEXT = RGBColor(0x1A, 0x1A, 0x1A)
FONT = "Arial"


def add_circle_outline(slide, cx, cy, r):
    shp = slide.shapes.add_shape(
        MSO_SHAPE.OVAL,
        Inches(cx - r), Inches(cy - r), Inches(2 * r), Inches(2 * r),
    )
    shp.fill.solid()
    shp.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    shp.line.color.rgb = C_BORDER
    shp.line.width = Pt(1.2)


def add_dot(slide, x, y, r=0.075, color=C_BLUE):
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
    run.font.color.rgb = C_TEXT


def build_pptx(out_path: Path):
    prs = Presentation()
    prs.slide_width = Inches(9.6)
    prs.slide_height = Inches(4.2)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    cy = 1.85
    R = 1.45

    # --- Trái: Tính đồng đều ---
    cx_l = 2.55
    add_circle_outline(slide, cx_l, cy, R)
    pts_uniform = [
        (8, 1.15), (32, 1.07), (56, 1.18), (80, 1.11), (104, 1.16), (128, 1.08),
        (152, 1.17), (176, 1.10), (200, 1.16), (224, 1.07), (248, 1.18),
        (272, 1.11), (296, 1.15), (320, 1.08), (344, 1.16),
    ]
    for ang, rad in pts_uniform:
        th = math.radians(ang)
        add_dot(slide, cx_l + rad * math.cos(th), cy - rad * math.sin(th), color=C_BLUE)
    add_label(slide, cx_l, 3.52, "Tính đồng đều")

    # --- Phải: Tính căn chỉnh ---
    cx_r = 7.05
    add_circle_outline(slide, cx_r, cy, R)
    # Cụm 1 (vàng nhạt - cặp dương nổi bật)
    for dx, dy in [(-0.84, -0.75), (-0.68, -0.86), (-0.75, -0.64)]:
        add_dot(slide, cx_r + dx, cy + dy, color=C_AMBER)
    # Cụm 2, 3, 4 (xanh dịu)
    for dx, dy in [
        (0.71, -0.73), (0.86, -0.62), (0.64, -0.57),
        (0.66, 0.66), (0.82, 0.55), (0.60, 0.79),
        (-0.68, 0.64), (-0.84, 0.53), (-0.60, 0.77),
    ]:
        add_dot(slide, cx_r + dx, cy + dy, color=C_BLUE)
    add_label(slide, cx_r, 3.52, "Tính căn chỉnh")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    build_pptx(Path(__file__).resolve().parent / "H0_dong_deu_can_chinh.pptx")
