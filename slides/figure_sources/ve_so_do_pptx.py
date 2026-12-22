"""Tạo tệp PowerPoint (.pptx) chỉnh sửa trực tiếp cho sơ đồ Mã hóa câu & Độ tương đồng (Slide 3)."""
from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt
from pptx.oxml.ns import qn
from pptx.oxml import parse_xml


# Bảng màu đồng bộ với hình mẫu
C_TEXT_DARK = RGBColor(0x11, 0x11, 0x11)
C_SENT = RGBColor(0x9E, 0x1B, 0x1B)
C_ARROW_FILL = RGBColor(0xCC, 0xCC, 0xCC)
C_ENC_LINE = RGBColor(0x52, 0x52, 0x99)
C_ENC_FILL = RGBColor(0xF5, 0xF5, 0xFD)
C_VEC_LINE = RGBColor(0x55, 0x55, 0x55)
C_ORANGE = RGBColor(0xFD, 0xCF, 0xA2)
C_BLUE = RGBColor(0xB2, 0xB2, 0xFF)
C_GREEN = RGBColor(0x88, 0xB8, 0x8E)
C_SIM_LINE = RGBColor(0x33, 0x33, 0x33)
C_CONN = RGBColor(0x1A, 0x3A, 0x8A)
C_HIGH = RGBColor(0x14, 0x7A, 0x14)
C_LOW = RGBColor(0xA6, 0x14, 0x14)

FONT = "Arial"


def add_textbox(slide, left, top, width, height, text, size=18, bold=False,
                color=C_TEXT_DARK, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = False
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return tb


def add_gray_arrow(slide, left, center_y, width=0.58, height=0.26):
    shp = slide.shapes.add_shape(
        MSO_SHAPE.RIGHT_ARROW,
        Inches(left), Inches(center_y - height / 2),
        Inches(width), Inches(height),
    )
    shp.fill.solid()
    shp.fill.fore_color.rgb = C_ARROW_FILL
    shp.line.fill.background()
    return shp


def add_encoder(slide, left, top, width, height):
    # Hình thang xoay 90 độ: cạnh trái dài hơn cạnh phải
    # Khi xoay 90 độ quanh tâm (cx, cy), kích thước trước xoay là (height, width)
    cx = left + width / 2
    cy = top + height / 2
    shp = slide.shapes.add_shape(
        MSO_SHAPE.TRAPEZOID,
        Inches(cx - height / 2), Inches(cy - width / 2),
        Inches(height), Inches(width),
    )
    shp.rotation = 90.0
    shp.adjustments[0] = 0.14
    shp.fill.solid()
    shp.fill.fore_color.rgb = C_ENC_FILL
    shp.line.color.rgb = C_ENC_LINE
    shp.line.width = Pt(1.5)
    # Nhãn ngang đặt chồng lên giữa hình thang
    add_textbox(slide, left, top, width, height, "Encoder", size=18,
                bold=False, color=C_TEXT_DARK, align=PP_ALIGN.CENTER)


def add_vector_box(slide, left, center_y, width=2.05, height=0.44, cell_color=C_ORANGE):
    top = center_y - height / 2
    box = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left), Inches(top), Inches(width), Inches(height),
    )
    box.adjustments[0] = 0.25
    box.fill.solid()
    box.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    box.line.color.rgb = C_VEC_LINE
    box.line.width = Pt(1.25)

    # 4 ô màu nhỏ + dấu ba chấm ở giữa
    cell_w, cell_h = 0.22, 0.28
    cell_top = center_y - cell_h / 2
    for dx in (0.11, 0.41, 1.42, 1.72):
        sq = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE,
            Inches(left + dx), Inches(cell_top), Inches(cell_w), Inches(cell_h),
        )
        sq.fill.solid()
        sq.fill.fore_color.rgb = cell_color
        sq.line.fill.background()

    add_textbox(slide, left + 0.65, top, 0.75, height, "• • •", size=14,
                bold=True, color=C_TEXT_DARK, align=PP_ALIGN.CENTER)


def add_arrow_connector(slide, x1, y1, x2, y2):
    conn = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT,
        Inches(x1), Inches(y1), Inches(x2), Inches(y2),
    )
    conn.line.color.rgb = C_CONN
    conn.line.width = Pt(1.25)
    ln = conn.line._get_or_add_ln()
    ln.append(parse_xml(
        f'<a:tailEnd xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" type="triangle" w="med" len="med"/>'
    ))
    return conn


def add_sim_circle(slide, cx, cy, r=0.27):
    shp = slide.shapes.add_shape(
        MSO_SHAPE.OVAL,
        Inches(cx - r), Inches(cy - r), Inches(2 * r), Inches(2 * r),
    )
    shp.fill.solid()
    shp.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    shp.line.color.rgb = C_SIM_LINE
    shp.line.width = Pt(1.25)
    tf = shp.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = "sim"
    run.font.name = FONT
    run.font.size = Pt(13)
    run.font.color.rgb = C_TEXT_DARK


def build_pptx(out_path: Path):
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(5.8)
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # Blank layout

    # --- Phần 1: Mã hóa câu thành vector ---
    add_textbox(slide, 0.45, 0.35, 11.5, 0.45,
                "•  Mã hóa câu thành vector", size=20, bold=True)

    y0 = 1.45
    add_textbox(slide, 0.35, y0 - 0.25, 5.65, 0.50,
                "“Hãy ôn thi Toán cho Khoa học Máy tính.”",
                size=18, color=C_SENT, align=PP_ALIGN.RIGHT)
    add_gray_arrow(slide, 6.20, y0)
    add_encoder(slide, 6.95, y0 - 0.58, 1.35, 1.16)
    add_gray_arrow(slide, 8.45, y0)
    add_vector_box(slide, 9.20, y0, cell_color=C_ORANGE)

    # --- Phần 2: So sánh độ tương đồng ---
    add_textbox(slide, 0.45, 2.40, 12.2, 0.45,
                "•  Câu gần nghĩa có độ tương đồng cao, câu khác nghĩa có độ tương đồng thấp",
                size=20, bold=True)

    rows = [
        (3.30, "“Hãy ôn thi Toán cho Khoa học Máy tính.”", C_ORANGE),
        (4.15, "“Môn Toán cho Khoa học Máy tính thật khó”", C_BLUE),
        (5.00, "“Trường đại học Công nghệ Thông tin.”", C_GREEN),
    ]
    for y, text, col in rows:
        add_textbox(slide, 0.35, y - 0.25, 5.65, 0.50,
                    text, size=18, color=C_SENT, align=PP_ALIGN.RIGHT)
        add_gray_arrow(slide, 6.20, y)
        add_gray_arrow(slide, 8.45, y)
        add_vector_box(slide, 9.20, y, cell_color=col)

    add_encoder(slide, 6.95, 2.90, 1.35, 2.50)

    # Hai nút sim + nhãn Cao / Thấp
    sim_x = 11.95
    y_sim1 = 3.725
    y_sim2 = 4.575
    add_arrow_connector(slide, 11.27, 3.30, sim_x - 0.27, y_sim1 - 0.08)
    add_arrow_connector(slide, 11.27, 4.15, sim_x - 0.27, y_sim1 + 0.08)
    add_arrow_connector(slide, 11.27, 4.15, sim_x - 0.27, y_sim2 - 0.08)
    add_arrow_connector(slide, 11.27, 5.00, sim_x - 0.27, y_sim2 + 0.08)

    add_sim_circle(slide, sim_x, y_sim1)
    add_sim_circle(slide, sim_x, y_sim2)

    add_textbox(slide, 12.35, y_sim1 - 0.22, 0.90, 0.44, "Cao",
                size=19, bold=True, color=C_HIGH, align=PP_ALIGN.LEFT)
    add_textbox(slide, 12.35, y_sim2 - 0.22, 0.90, 0.44, "Thấp",
                size=19, bold=True, color=C_LOW, align=PP_ALIGN.LEFT)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    build_pptx(Path(__file__).resolve().parent / "H0_ma_hoa_cau.pptx")
