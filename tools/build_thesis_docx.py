"""
Script: tools/build_thesis_docx.py
Mục đích: Biên soạn tự động Báo cáo Khoa học Đồ án Môn học CS406 (Xử lý ảnh và Ứng dụng)
          ra định dạng Microsoft Word (.docx) chuẩn bài báo / khóa luận khoa học tiếng Việt.
Đầu ra: d:/burn_analysis/Bao_Cao_Khoa_Hoc_CS406.docx
"""

import os
import sys
from typing import List, Sequence

if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

from docx import Document
from docx.shared import Pt, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn


def set_cell_background(cell, hex_color: str):
    shading_elm = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading_elm)


def set_cell_margins(cell, top=85, bottom=85, left=120, right=120):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("w:top", top), ("w:bottom", bottom), ("w:left", left), ("w:right", right)]:
        node = OxmlElement(m)
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, color="94A3B8", sz="4", val="single"):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>\n'
        f'  <w:top w:val="{val}" w:sz="8" w:space="0" w:color="1E293B"/>\n'
        f'  <w:bottom w:val="{val}" w:sz="8" w:space="0" w:color="1E293B"/>\n'
        f'  <w:left w:val="none"/>\n'
        f'  <w:right w:val="none"/>\n'
        f'  <w:insideH w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>\n'
        f'  <w:insideV w:val="none"/>\n'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_academic_note_box(doc: Document, text: str, title: str = "Ghi chú phương pháp"):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tbl.columns[0].width = Cm(16.0)

    cell = tbl.cell(0, 0)
    set_cell_background(cell, "F8FAFC")
    set_cell_margins(cell, top=115, bottom=115, left=175, right=145)

    tcPr = cell._tc.get_or_add_tcPr()
    borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>\n'
        f'  <w:top w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>\n'
        f'  <w:left w:val="single" w:sz="20" w:space="0" w:color="1E3A8A"/>\n'
        f'  <w:bottom w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>\n'
        f'  <w:right w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>\n'
        f'</w:tcBorders>'
    )
    tcPr.append(borders)

    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    r_title = p.add_run(f"{title}: ")
    r_title.font.name = "Times New Roman"
    r_title.font.size = Pt(11.5)
    r_title.font.bold = True
    r_title.font.color.rgb = RGBColor(30, 58, 138)

    r_body = p.add_run(text)
    r_body.font.name = "Times New Roman"
    r_body.font.size = Pt(11.5)
    r_body.font.color.rgb = RGBColor(30, 41, 59)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def build_styled_table(
    doc: Document,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths_cm: Sequence[float],
    bold_rows: Sequence[int] = (),
    section_rows: Sequence[int] = (),
    left_align_cols: Sequence[int] = (0,),
):
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    set_table_borders(tbl)

    for c_i, w_cm in enumerate(col_widths_cm):
        tbl.columns[c_i].width = Cm(w_cm)

    for c_i, h_text in enumerate(headers):
        cell = tbl.cell(0, c_i)
        cell.width = Cm(col_widths_cm[c_i])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_background(cell, "1E3A8A")
        set_cell_margins(cell, 85, 85, 85, 85)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_i in left_align_cols else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(1)
        r = p.add_run(h_text)
        r.bold = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(10.8)
        r.font.color.rgb = RGBColor(255, 255, 255)

    for r_i, row_vals in enumerate(rows):
        is_sec = r_i in section_rows
        is_bold = r_i in bold_rows
        bg_hex = "E2E8F0" if is_sec else ("EFF6FF" if is_bold else ("FFFFFF" if r_i % 2 == 0 else "F8FAFC"))
        for c_i, val in enumerate(row_vals):
            cell = tbl.cell(r_i + 1, c_i)
            cell.width = Cm(col_widths_cm[c_i])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_background(cell, bg_hex)
            set_cell_margins(cell, 70, 70, 85, 85)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if (c_i in left_align_cols or is_sec) else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            r = p.add_run(str(val))
            r.bold = is_bold or is_sec
            r.italic = is_sec
            r.font.name = "Times New Roman"
            r.font.size = Pt(10.8)
            r.font.color.rgb = RGBColor(15, 23, 42)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(6)
    return tbl


def add_page_number_footer(section):
    section.different_first_page_header_footer = True
    footer = section.footer
    p = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)

    def _append_field(run, field_name: str):
        fld_begin = OxmlElement("w:fldChar")
        fld_begin.set(qn("w:fldCharType"), "begin")
        instr = OxmlElement("w:instrText")
        instr.set(qn("xml:space"), "preserve")
        instr.text = f" {field_name} "
        fld_sep = OxmlElement("w:fldChar")
        fld_sep.set(qn("w:fldCharType"), "separate")
        fld_end = OxmlElement("w:fldChar")
        fld_end.set(qn("w:fldCharType"), "end")
        run._r.append(fld_begin)
        run._r.append(instr)
        run._r.append(fld_sep)
        run._r.append(fld_end)

    for text_part, field_code in [("Trang ", None), ("", "PAGE"), (" / ", None), ("", "NUMPAGES")]:
        r = p.add_run(text_part)
        r.font.name = "Times New Roman"
        r.font.size = Pt(10.5)
        r.font.color.rgb = RGBColor(71, 85, 105)
        if field_code:
            _append_field(r, field_code)


def create_scientific_report(output_path: str):
    doc = Document()

    for section in doc.sections:
        section.top_margin = Cm(2.0)
        section.bottom_margin = Cm(2.0)
        section.left_margin = Cm(3.0)
        section.right_margin = Cm(2.0)
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        add_page_number_footer(section)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(12)
    normal_style.font.color.rgb = RGBColor(15, 23, 42)
    normal_style.paragraph_format.line_spacing = 1.3
    normal_style.paragraph_format.space_after = Pt(6)
    normal_style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    for s_name, f_size, rgb in [
        ("Heading 1", 14, (30, 58, 138)),
        ("Heading 2", 12.5, (15, 60, 120)),
        ("Heading 3", 12, (30, 41, 59)),
    ]:
        st = doc.styles[s_name]
        st.font.name = "Times New Roman"
        st.font.size = Pt(f_size)
        st.font.bold = True
        st.font.color.rgb = RGBColor(*rgb)

    fig_counter = [0]

    def add_p(text: str, bold_prefix: str = "", italic: bool = False, space_after: float = 6, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.line_spacing = 1.3
        p.paragraph_format.alignment = align
        if bold_prefix:
            rp = p.add_run(bold_prefix)
            rp.bold = True
            rp.font.name = "Times New Roman"
            rp.font.size = Pt(12)
        rt = p.add_run(text)
        rt.italic = italic
        rt.font.name = "Times New Roman"
        rt.font.size = Pt(12)
        return p

    def add_bullet(bold_lead: str, text: str):
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.28
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        if bold_lead:
            rb = p.add_run(bold_lead)
            rb.bold = True
            rb.font.name = "Times New Roman"
            rb.font.size = Pt(12)
        rt = p.add_run(text)
        rt.font.name = "Times New Roman"
        rt.font.size = Pt(12)
        return p

    def add_formula(formula_text: str):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(formula_text)
        r.italic = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(11.5)
        r.font.color.rgb = RGBColor(30, 41, 59)
        return p

    def add_h1(text: str):
        p = doc.add_paragraph(style="Heading 1")
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run(text)
        r.bold = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(14)
        r.font.color.rgb = RGBColor(30, 58, 138)
        return p

    def add_h2(text: str):
        p = doc.add_paragraph(style="Heading 2")
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run(text)
        r.bold = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(12.5)
        r.font.color.rgb = RGBColor(15, 60, 120)
        return p

    def add_h3(text: str):
        p = doc.add_paragraph(style="Heading 3")
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run(text)
        r.bold = True
        r.italic = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(12)
        r.font.color.rgb = RGBColor(30, 41, 59)
        return p

    def add_caption(text: str, is_table: bool = False):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(4 if is_table else 8)
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if is_table:
            p.paragraph_format.keep_with_next = True
        r = p.add_run(text)
        r.bold = True
        r.italic = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(11)
        r.font.color.rgb = RGBColor(51, 65, 85)
        return p

    def add_figure_if_exists(rel_path: str, caption_body: str, width_cm: float = 15.6):
        full_p = os.path.join(PROJECT_ROOT, rel_path)
        if os.path.exists(full_p):
            fig_counter[0] += 1
            p_img = doc.add_paragraph()
            p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_img.paragraph_format.space_before = Pt(6)
            p_img.paragraph_format.space_after = Pt(2)
            p_img.paragraph_format.keep_with_next = True
            p_img.add_run().add_picture(full_p, width=Cm(width_cm))
            add_caption(f"Hình {fig_counter[0]}. {caption_body}", is_table=False)

    # ==========================================================================
    # TRANG BÌA (COVER PAGE)
    # ==========================================================================
    p_uni = doc.add_paragraph()
    p_uni.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_uni.paragraph_format.space_after = Pt(4)
    r_uni = p_uni.add_run(
        "ĐẠI HỌC QUỐC GIA THÀNH PHỐ HỒ CHÍ MINH\n"
        "TRƯỜNG ĐẠI HỌC CÔNG NGHỆ THÔNG TIN\n"
        "KHOA KHOA HỌC MÁY TÍNH"
    )
    r_uni.bold = True
    r_uni.font.name = "Times New Roman"
    r_uni.font.size = Pt(12.5)

    p_sep = doc.add_paragraph()
    p_sep.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sep.paragraph_format.space_after = Pt(34)
    r_sep = p_sep.add_run("───────────────────────")
    r_sep.font.name = "Times New Roman"
    r_sep.font.size = Pt(11)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(18)
    r_sub = p_sub.add_run("BÁO CÁO ĐỒ ÁN MÔN HỌC CS406\nXỬ LÝ ẢNH VÀ ỨNG DỤNG")
    r_sub.bold = True
    r_sub.font.name = "Times New Roman"
    r_sub.font.size = Pt(14)
    r_sub.font.color.rgb = RGBColor(30, 58, 138)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_after = Pt(32)
    p_title.paragraph_format.line_spacing = 1.35
    r_title = p_title.add_run(
        "HỆ THỐNG PHÂN TÍCH VẾT BỎNG DA HAI GIAI ĐOẠN\n"
        "NHẬN THỨC ĐỘ BẤT ĐỊNH KÉP VÀ CHUẨN HÓA GIẢI PHẪU LÂM SÀNG\n"
        "(DUAL-UNCERTAINTY & ANATOMICALLY NORMALIZED SKIN BURN ANALYSIS SYSTEM)"
    )
    r_title.bold = True
    r_title.font.name = "Times New Roman"
    r_title.font.size = Pt(15)
    r_title.font.color.rgb = RGBColor(153, 27, 27)

    p_info = doc.add_paragraph()
    p_info.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_info.paragraph_format.left_indent = Cm(3.2)
    p_info.paragraph_format.space_before = Pt(36)
    p_info.paragraph_format.space_after = Pt(56)
    p_info.paragraph_format.line_spacing = 1.45
    r_info = p_info.add_run(
        "Giảng viên hướng dẫn: Giảng viên phụ trách môn học CS406\n"
        "Nhóm sinh viên thực hiện: [Điền họ tên & MSSV thành viên nhóm]\n"
        "Mã lớp học phần: CS406\n"
        "Năm học: 2026 – 2027"
    )
    r_info.font.name = "Times New Roman"
    r_info.font.size = Pt(12)

    p_foot = doc.add_paragraph()
    p_foot.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_foot = p_foot.add_run("THÀNH PHỐ HỒ CHÍ MINH, NĂM 2026")
    r_foot.bold = True
    r_foot.font.name = "Times New Roman"
    r_foot.font.size = Pt(12)

    doc.add_page_break()

    # ==========================================================================
    # LỜI CAM ĐOAN, TÓM TẮT & DANH MỤC VIẾT TẮT
    # ==========================================================================
    add_h1("LỜI CAM ĐOAN")
    add_p(
        "Nhóm thực hiện cam đoan toàn bộ nội dung báo cáo, mã nguồn xử lý và số liệu thực nghiệm trong đồ án này "
        "được thực hiện trung thực và có thể tái lập hoàn toàn thông qua hạt giống ngẫu nhiên cố định (seed = 42). "
        "Các bộ dữ liệu công khai, mô hình tiền huấn luyện và công trình nghiên cứu liên quan được kế thừa đều "
        "được giải thích rõ cơ chế hoạt động và trích dẫn đầy đủ trong phần Tài liệu tham khảo."
    )

    add_h1("TÓM TẮT (ABSTRACT)")
    add_p(
        "Ước lượng tỷ lệ diện tích tổn thương cơ thể (% TBSA) và phân loại độ sâu vết bỏng từ ảnh màu RGB là hai bài toán "
        "quyết định trực tiếp phác đồ hồi sức dịch truyền Parkland trong cấp cứu ngoại khoa. Các tiếp cận thị giác máy tính "
        "hiện có thường bộc lộ ba hạn chế: (1) tính diện tích trực tiếp theo khung chữ nhật (bounding box) hoặc đồng nhất tỷ lệ "
        "pixel trên khung ảnh với % TBSA cơ thể; (2) phân loại bằng hàm Softmax truyền thống có sai số hiệu chuẩn xác suất lớn, "
        "dễ đưa ra kết luận tự tin thái quá trước ca ranh giới hoặc ảnh ngoài miền phân phối (OOD); và (3) bỏ qua độ bất định "
        "không gian tại vùng rìa ban đỏ có độ tương phản thấp. Nghiên cứu này đề xuất hệ thống phân tích vết bỏng hai giai đoạn "
        "nhận thức độ bất định kép (Dual-Uncertainty) kết hợp chuẩn hóa giải phẫu lâm sàng: (i) chuyển đổi nhãn yếu từ khung chữ nhật "
        "YOLO sang mặt nạ từng pixel bằng MobileSAM trên 1,225 ảnh, huấn luyện mô hình phân đoạn 5-Fold U-Net (ResNet-34) với ComboLoss "
        "và 4x Flip TTA đạt 63.80% Dice, đồng thời lượng hóa độ bất định biên từng pixel (Spearman rho = 0.5190, p = 2.760e-14) để xác định "
        "khoảng tin cậy % TBSA và khoảng dịch truyền Parkland; (ii) tách tự động vùng da bộ phận chụp được (YCrCb + HSV + Peri-lesional Ring) "
        "kết hợp lọc hình thái học để chuẩn hóa % TBSA theo Luật số 9 Wallace, quy tắc bàn tay 1% và bảng Lund-Browder nhi khoa; "
        "(iii) trích xuất vùng quan tâm ROI bảo toàn tỷ lệ hình học (đệm ngữ cảnh 15%, đệm vuông 224x224) đưa qua mô hình 5-Fold Asymmetric "
        "Class-Balanced R-EDL kết hợp hậu hiệu chuẩn chi phí Bayes ngoài mẫu (OOF Bayes) và giải thích trực quan Grad-CAM. "
        "Trên 187 ảnh kiểm thử độc lập, 5-Fold R-EDL Ensemble đạt 80.21% Accuracy, 79.82% Macro F1 và giảm sai số hiệu chuẩn ECE xuống 3.89% "
        "(cao hơn +3.74% Accuracy và thấp hơn 3 lần ECE so với 5-Fold Weighted CE), phân tách ca đúng/sai có ý nghĩa thống kê (p = 4.617e-05), "
        "đạt 83.65% Accuracy ở chế độ phân luồng 85% Coverage, và nâng tỷ lệ chặn an toàn trên 184 mẫu ngoài miền (ISIC + da lành) thêm +16.31%.",
        bold_prefix="Tóm tắt: ",
    )
    add_p(
        "Phân đoạn vết bỏng, Phân loại độ sâu bỏng, U-Net, ResNet-34, Evidential Deep Learning (R-EDL), "
        "Độ bất định kép, Chuẩn hóa giải phẫu % TBSA, Phác đồ Parkland, Grad-CAM.",
        bold_prefix="Từ khóa: ",
        italic=True,
    )

    add_h2("DANH MỤC KÝ HIỆU VÀ CHỮ VIẾT TẮT")
    abbr_rows = [
        ("TBSA", "Total Body Surface Area", "Tỷ lệ diện tích bề mặt cơ thể bị bỏng (%)"),
        ("BSA", "Body Surface Area", "Tổng diện tích bề mặt da cơ thể tính theo công thức Mosteller (cm² / m²)"),
        ("ROI", "Region of Interest", "Vùng quan tâm cắt quanh vết bỏng kèm đệm da lành 15% và đệm vuông"),
        ("EDL / R-EDL", "Relaxed Evidential Deep Learning", "Học sâu dựa trên bằng chứng Dirichlet sử dụng hàm mũ Log-Evidence"),
        ("ECE", "Expected Calibration Error", "Sai số hiệu chuẩn kỳ vọng đo độ khớp giữa xác suất dự đoán và thực tế"),
        ("OOD", "Out-of-Distribution", "Dữ liệu ngoài miền phân phối huấn luyện (da lành, bệnh da liễu khác)"),
        ("OOF", "Out-Of-Fold Validation", "Dự đoán tập kiểm định ngoài mẫu tổng hợp từ 5 Fold không chạm tập Test"),
        ("TTA", "Test-Time Augmentation", "Tăng cường dữ liệu tại thời điểm suy luận (trung bình 4 hướng lật gương)"),
        ("BALD / MI", "Bayesian Active Learning by Disagreement", "Thông tin tương hỗ đo mức độ bất đồng nhận thức giữa các mô hình"),
        ("AURC", "Area Under Risk-Coverage Curve", "Diện tích dưới đường cong Rủi ro – Độ bao phủ trong dự đoán có chọn lọc"),
        ("Grad-CAM", "Gradient-weighted Class Activation Mapping", "Bản đồ kích hoạt lớp có trọng số đạo hàm giải thích vùng chú ý thị giác"),
    ]
    build_styled_table(
        doc,
        headers=["Viết tắt", "Thuật ngữ tiếng Anh", "Ý nghĩa chuyên môn"],
        rows=abbr_rows,
        col_widths_cm=[2.8, 5.7, 7.5],
        left_align_cols=(0, 1, 2),
    )

    doc.add_page_break()

    # ==========================================================================
    # CHƯƠNG 1: GIỚI THIỆU BÀI TOÁN
    # ==========================================================================
    add_h1("1. GIỚI THIỆU BÀI TOÁN VÀ ĐỘNG LỰC NGHIÊN CỨU (INTRODUCTION)")
    add_p(
        "Chấn thương do bỏng là một cấp cứu ngoại khoa phổ biến, trong đó hai thông số quyết định trực tiếp phác đồ "
        "xử trí ban đầu là tỷ lệ diện tích bề mặt cơ thể bị bỏng (% TBSA — Total Body Surface Area) và độ sâu tổn thương "
        "giải phẫu (Độ 1 — Superficial: thượng bì; Độ 2 — Partial-Thickness: trung bì nông và sâu; Độ 3 — Full-Thickness: "
        "toàn bộ bề dày da) [1]. Thực tế lâm sàng ghi nhận sai số ước lượng % TBSA tại tuyến sơ cứu dao động từ 20% đến 30%, "
        "dẫn tới nguy cơ truyền thiếu dịch gây sốc giảm thể tích hoặc truyền quá tải gây phù phổi cấp khi áp dụng công thức "
        "bù dịch Parkland [1, 10]."
    )
    add_p("Xây dựng hệ thống đánh giá tự động vết bỏng từ ảnh chụp RGB đặt ra ba thách thức kỹ thuật cốt lõi của thị giác máy tính y khoa:")
    add_bullet(
        "1. Sai số phình diện tích của khung chữ nhật và nhiễu phông nền ngoại cảnh: ",
        "Phần lớn bộ dữ liệu bỏng công khai chỉ cung cấp khung chữ nhật (bounding box) định dạng YOLO. Việc lấy diện tích khung chữ nhật "
        "làm diện tích vết bỏng làm phình tỷ lệ tổn thương trung bình lên 19.93% so với 16.45% diện tích mô thực tế. Đồng thời, tỷ lệ pixel "
        "vết bỏng trên tổng diện tích bức ảnh không phản ánh % TBSA cơ thể nếu chưa loại bỏ phông nền ngoại cảnh (quần áo, ga giường, tường) "
        "và chưa quy chiếu theo tỷ trọng giải phẫu của bộ phận được chụp [10].",
    )
    add_bullet(
        "2. Độ bất định không gian tại vùng rìa ban đỏ: ",
        "Ranh giới giữa vùng ban đỏ (erythema) và da lành có độ tương phản thấp, nhạy với góc chiếu sáng nên các mô hình phân đoạn "
        "phát sinh bất đồng dọc theo đường viền [9]. Xuất một giá trị diện tích điểm duy nhất không phản ánh được rủi ro khi diện tích "
        "ước lượng nằm sát ngưỡng chỉ định truyền dịch tĩnh mạch (10% TBSA).",
    )
    add_bullet(
        "3. Mất cân bằng lớp nghiêm trọng và hạn chế của Softmax truyền thống: ",
        "Lớp bỏng nặng Độ 3 chỉ chiếm 17.80% tổng số mẫu nhưng việc bỏ sót (False Negative) gây hậu quả lâm sàng nặng nề nhất. "
        "Các mạng phân loại dùng hàm Softmax thường có sai số hiệu chuẩn cao (ECE lớn) và vẫn xuất xác suất tự tin cao ngay cả khi "
        "gặp ảnh chụp rung mờ hoặc tổn thương da liễu không phải bỏng (Out-of-Distribution — OOD) [2, 3].",
    )

    add_h2("1.1. Phát biểu bài toán tường minh")
    add_p("Theo chuẩn thiết kế hệ thống xử lý ảnh Input → Processing/Model → Output → Evaluation, bài toán được định nghĩa như sau:")
    add_bullet("Đầu vào (Input): ", "Ảnh màu RGB chụp vùng nghi ngờ bỏng ở độ phân giải bất kỳ, kết hợp thông số lâm sàng của bệnh nhân (vùng cơ thể giải phẫu, tuổi, cân nặng, chiều cao, thời gian tính từ lúc bị bỏng).")
    add_bullet(
        "Quy trình xử lý (Processing/Model): ",
        "(i) Phân đoạn từng pixel vùng bỏng bằng tổ hợp 5-Fold U-Net (ResNet-34) kết hợp 4x Flip TTA, trích xuất bản đồ độ bất định không gian biên; "
        "(ii) Lọc nhiễu hình thái học, tách tự động vùng da bộ phận chụp được (YCrCb + HSV + Peri-lesional Ring) để chuẩn hóa % TBSA giải phẫu, đồng thời "
        "cắt vùng quan tâm ROI (224x224) bảo toàn tỷ lệ hình học; (iii) Phân loại 3 cấp độ bỏng trên ảnh ROI bằng 5-Fold Asymmetric Class-Balanced R-EDL "
        "kết hợp hiệu chuẩn OOF Bayes, phân luồng ca bất định cao (Selective Triage) và giải thích trực quan Grad-CAM.",
    )
    add_bullet("Đầu ra (Output): ", "Mặt nạ nhị phân vết bỏng, bản đồ nhiệt độ bất định biên, khoảng tin cậy [TBSA_low, TBSA_high], cấp độ bỏng dự đoán kèm xác suất và độ bất định nhận thức u, trạng thái an toàn (ACCEPT / ABSTAIN), phác đồ truyền dịch Parkland có chốt chặn lâm sàng và ảnh giải thích Grad-CAM.")
    add_bullet("Đánh giá (Evaluation): ", "Kiểm định định lượng trên tập Test độc lập (187 ảnh) bằng Dice, IoU, tương quan hạng Spearman rho (Giai đoạn 1); Accuracy, Macro F1, Recall Độ 3, ECE, kiểm định Mann-Whitney U, AUROC, AURC (Giai đoạn 2); kết hợp kiểm chứng ngoại viện BIP_US, chặn ảnh ngoài miền ISIC và thử nghiệm độ bền dưới nhiễu chụp điện thoại.")

    add_h2("1.2. Mục tiêu và Đóng góp chính của đề tài")
    add_p("Trên nền các kiến trúc trích xuất đặc trưng chuẩn mực (U-Net ResNet-34, MobileSAM), đề tài đóng góp bốn cải tiến kỹ thuật và thực nghiệm:")
    add_bullet(
        "1. Quy trình chuẩn hóa nhãn yếu Box-to-Pixel và kiểm soát rò rỉ dữ liệu 3 lớp: ",
        "Chuyển đổi tự động 1,225 nhãn khung chữ nhật YOLO sang mặt nạ từng pixel bằng MobileSAM (giảm độ phình diện tích từ 19.93% về 16.45%), "
        "đồng bộ danh sách ảnh giữa hai giai đoạn qua Synchronized Stratified 5-Fold với tập Test khóa cứng.",
    )
    add_bullet(
        "2. Định lượng độ bất định không gian biên gắn kết phác đồ Parkland: ",
        "Khai thác phương sai và Entropy liên Fold của 5-Fold U-Net + 4x TTA (63.80% Dice) để sinh khoảng tin cậy diện tích "
        "(Spearman rho = 0.5190, p = 2.760e-14) và cảnh báo tự động khi khoảng bất định cắt ngang ngưỡng sốc 10% TBSA.",
    )
    add_bullet(
        "3. Thuật toán tách nền da chuẩn hóa % TBSA giải phẫu và chốt chặn an toàn lâm sàng: ",
        "Lọc vùng da bộ phận chụp được trong không gian YCrCb + HSV kết hợp vành đai thích nghi quanh vết bỏng, quy chiếu theo Luật số 9 Wallace, "
        "quy tắc bàn tay 1% và bảng Lund-Browder nhi khoa, đồng thời khóa rủi ro truyền dịch dồn đối với bệnh nhân nhập viện muộn >= 8 giờ.",
    )
    add_bullet(
        "4. Hàm mất mát Asymmetric Class-Balanced R-EDL và phân luồng lâm sàng có chọn lọc: ",
        "Cân bằng bất đối xứng thành phần điều chuẩn KL theo tần suất lớp kết hợp Evidential 5-Fold Fusion và OOF Bayes, nâng Accuracy lên 80.21%, "
        "giảm ECE xuống 3.89%, đạt 83.65% Accuracy tại 85% Coverage và tăng +16.31% tỷ lệ chặn ảnh lạ ngoài miền.",
    )

    # ==========================================================================
    # CHƯƠNG 2: CÁC CÔNG TRÌNH LIÊN QUAN & KHOẢNG TRỐNG NGHIÊN CỨU
    # ==========================================================================
    add_h1("2. CÁC CÔNG TRÌNH LIÊN QUAN (RELATED WORK)")
    add_h2("2.1. Phân đoạn vết bỏng và ước lượng diện tích % TBSA")
    add_p(
        "Các nghiên cứu thị giác máy tính trong đánh giá vết bỏng phát triển theo hai hướng chính: phát hiện khung bao đối tượng "
        "bằng họ mô hình YOLO (YOLOv5/v7/v8) và phân đoạn ngữ nghĩa từng pixel bằng mạng Encoder–Decoder như U-Net hoặc Mask R-CNN [1, 4]. "
        "Trong phân đoạn ảnh y sinh, khuôn khổ nnU-Net của Isensee và cộng sự [5] đã chứng minh rằng một kiến trúc U-Net chuẩn mực "
        "khi kết hợp hàm mất mát tổng hợp (Dice + Cross-Entropy), kiểm chứng chéo 5-Fold Cross-Validation, hợp nhất 5-Fold Self-Ensemble "
        "và suy luận lật gương (Mirroring TTA) thường đạt hiệu năng ổn định hơn các biến thể gắn thêm cơ chế chú ý phức tạp trên tập dữ liệu cỡ vừa. "
        "Đối với bài toán ước lượng % TBSA thực tế, Chang và cộng sự [10] chỉ ra rằng không thể dùng trực tiếp tỷ lệ pixel vết bỏng trên bức ảnh, "
        "mà đề xuất quy trình hai bước phân đoạn vết bỏng song song với phân đoạn bàn tay tham chiếu theo quy tắc 0.8%–1% TBSA."
    )

    add_h2("2.2. Học sâu dựa trên Bằng chứng (EDL) và Định lượng Độ bất định")
    add_p(
        "Nhằm khắc phục hiện tượng tự tin thái quá của hàm Softmax, Sensoy và cộng sự [2] giới thiệu Evidential Deep Learning (EDL), "
        "ánh xạ đầu ra mạng nơ-ron thành tham số tập trung của phân phối bậc cao Dirichlet thông qua Lý thuyết Bằng chứng Chủ quan (Subjective Logic). "
        "Han và cộng sự [6] phát triển tiếp rủi ro Bayes hàm Digamma và phép hợp nhất bằng chứng đa nguồn (Evidential Fusion) giúp cải thiện "
        "đồng thời độ chính xác và tính hiệu chuẩn của xác suất dự đoán."
    )
    add_p(
        "Các phân tích lý thuyết gần đây của Deng và cộng sự [7] cùng Chen và cộng sự [8] (R-EDL) phát hiện rằng hàm kích hoạt softplus "
        "trong EDL cổ điển làm suy giảm đạo hàm bậc hai khi bằng chứng nhỏ, đồng thời thành phần phạt KL đối xứng dễ kìm hãm quá mức các lớp khó học; "
        "việc chuyển sang hàm mũ Log-Evidence giúp khôi phục động học hội tụ tương đương Cross-Entropy. Trong lĩnh vực da liễu mất cân bằng lớp, "
        "Fu và cộng sự [3] (D-EDL) chứng minh việc điều chỉnh cơ chế phạt bằng chứng giúp cải thiện ECE và phát hiện mẫu ngoài miền (OOD). "
        "Đối với bài toán phân đoạn, Kirscher và cộng sự [9] chỉ ra rằng sự bất đồng dự đoán giữa 5 mô hình từ 5-Fold CV phản ánh trực tiếp "
        "vùng ranh giới tổn thương mơ hồ."
    )

    add_h2("2.3. Khoảng trống nghiên cứu hiện nay (Research Gaps) và Định vị đề tài")
    add_p("Đối chiếu các công trình trên với yêu cầu thực tiễn cấp cứu bỏng cho thấy tồn tại bốn khoảng trống nghiên cứu chưa được giải quyết đồng bộ (Bảng 1):")
    add_bullet(
        "1. Khoảng trống về nhãn và quy chiếu giải phẫu không cần ảnh phụ: ",
        "Các nghiên cứu trên dữ liệu bỏng Kaggle phần lớn dừng ở phát hiện khung chữ nhật hoặc dùng tỷ lệ khung ảnh làm % TBSA, trong khi phương pháp "
        "của Chang và cộng sự [10] đòi hỏi chụp riêng ảnh bàn tay tham chiếu — khó đáp ứng với các ảnh sơ cứu sẵn có.",
    )
    add_bullet(
        "2. Khoảng trống về truyền sai số diện tích sang phác đồ điều trị: ",
        "Chưa có công trình nào trên bài toán bỏng truyền trực tiếp phương sai phân đoạn liên Fold thành khoảng tin cậy % TBSA và khoảng thể tích "
        "dịch truyền Parkland kèm cảnh báo an toàn tại mốc sốc 10% TBSA.",
    )
    add_bullet(
        "3. Khoảng trống về mất cân bằng lớp trong R-EDL: ",
        "Khi áp dụng trực tiếp hàm mũ Log-Evidence [8] lên dữ liệu bỏng mất cân bằng (Độ 3 chỉ chiếm 17.80%), lớp Độ 3 bị phạt KL như lớp âm tính "
        "trên 82.20% số mẫu còn lại, gây suy giảm độ nhạy ca nặng nếu thiếu điều chuẩn bất đối xứng.",
    )
    add_bullet(
        "4. Khoảng trống về tích hợp an toàn lâm sàng đầu-cuối: ",
        "Thiếu một kiến trúc kết hợp khép kín từ kiểm chứng 5-Fold công bằng, phân luồng Selective Triage, chặn ảnh lạ OOD, giải thích Grad-CAM "
        "đến các chốt chặn lâm sàng cho ca nhập viện muộn >= 8 giờ và bệnh nhi < 15 tuổi.",
    )

    add_caption("Bảng 1. Đối sánh các hướng tiếp cận tiêu biểu và Hệ thống đề xuất trong nghiên cứu này.", is_table=True)
    build_styled_table(
        doc,
        headers=["Tiêu chí kỹ thuật & lâm sàng", "YOLO / CNN 1 bước [1]", "Chang et al. (2021) [10]", "Fu et al. D-EDL [3]", "Hệ thống đề xuất"],
        rows=[
            ["Phân đoạn pixel từ nhãn yếu Box", "Không", "Có (Nhãn thủ công)", "Không xét", "Có (MobileSAM)"],
            ["Chuẩn hóa % TBSA không cần ảnh phụ", "Không", "Cần ảnh bàn tay riêng", "Không xét", "Có (YCrCb+HSV+Ring)"],
            ["Bất định biên & Khoảng dịch Parkland", "Không", "Không", "Không", "Có (5-Fold Entropy/MI)"],
            ["Bất định phân loại & Hiệu chuẩn ECE", "Không (Softmax)", "Không", "Có (EDL)", "Có (R-EDL, ECE 3.89%)"],
            ["Kiểm chứng OOD, Nhiễu & Grad-CAM", "Hạn chế", "Không", "Có (OOD)", "Có (ISIC, BIP_US, XAI)"],
        ],
        col_widths_cm=[4.8, 2.7, 2.8, 2.6, 3.1],
    )

    # ==========================================================================
    # CHƯƠNG 3: DỮ LIỆU, SINH MASK MOBILESAM & TIỀN XỬ LÝ
    # ==========================================================================
    add_h1("3. DỮ LIỆU, SINH MẶT NẠ TỪ NHÃN YẾU VÀ TIỀN XỬ LÝ (DATASET & CURATION)")
    add_h2("3.1. Nguồn dữ liệu chính, độ phân giải và đặc điểm nhiễu lâm sàng")
    add_p(
        "Nghiên cứu sử dụng bộ dữ liệu công khai Skin Burn Dataset (Shubham Baid, Kaggle), gồm các ảnh màu RGB ghi nhận tổn thương "
        "bỏng nhiệt, bỏng nước sôi và bỏng tiếp xúc ở 3 cấp độ giải phẫu: Độ 1 (Superficial — ban đỏ khô, không có bóng nước), "
        "Độ 2 (Partial-Thickness — phồng rộp bóng nước, nền trung bì đỏ ướt hoặc trắng hồng) và Độ 3 (Full-Thickness — hoại tử trắng xám, "
        "vàng sáp hoặc nâu đen khô cứng)."
    )
    add_p(
        "Sau bước rà soát loại bỏ các tệp ảnh hỏng hoặc thiếu tệp chú thích .txt, bộ dữ liệu thu được 1,225 ảnh hợp lệ (data/splits/metadata.csv). "
        "Thống kê kích thước ảnh gốc cho thấy sự biến thiên rất lớn về độ phân giải và tiêu cự thu nhận: chiều rộng dao động từ 153 px đến 4,250 px "
        "(trung bình 320.84 ± 297.00 px, trung vị 272 px), chiều cao dao động từ 111 px đến 4,032 px (trung bình 250.78 ± 269.61 px, trung vị 192 px). "
        "Dữ liệu mang đầy đủ các nhiễu thực tế: lóa sáng phản xạ gương (specular highlight) trên nền dịch tiết ướt, lông tóc che khuất, băng gạc y tế, "
        "ga trải giường đa sắc, góc chụp nghiêng và sự khác biệt lớn về tông màu da nền cũng như ánh sáng phòng khám."
    )

    add_h2("3.2. Quy trình Sinh mặt nạ từng pixel từ nhãn yếu bằng MobileSAM (Box-to-Pixel)")
    add_p(
        "Trong dữ liệu gốc, mỗi tệp nhãn YOLO chỉ chứa tọa độ khung chữ nhật chuẩn hóa (c, cx, cy, bw, bh) thuộc [0, 1]. Nhằm khắc phục sai số "
        "phình diện tích của hộp chữ nhật mà không tốn chi phí vẽ tay hàng nghìn mặt nạ, mô-đun tools/generate_masks.py thực hiện quy trình "
        "chuyển đổi nhãn yếu bán tự động qua 4 bước:"
    )
    add_bullet(
        "Bước 1 – Giải chuẩn hóa tọa độ hộp bao: ",
        "Với ảnh gốc kích thước (W, H), mỗi khung chữ nhật thứ m được quy đổi sang tọa độ pixel tuyệt đối [x1, y1, x2, y2] có giới hạn biên an toàn trong [0, W] x [0, H].",
    )
    add_formula("x1 = max(0, (cx - bw/2)*W),  y1 = max(0, (cy - bh/2)*H),  x2 = min(W, (cx + bw/2)*W),  y2 = min(H, (cy + bh/2)*H)")
    add_bullet(
        "Bước 2 – Suy luận phân đoạn có nhắc hộp (Box-Prompted Segmentation): ",
        "Danh sách hộp [x1, y1, x2, y2] được truyền làm box prompt vào mô hình nền tảng MobileSAM ở độ phân giải suy luận imgsz = 512 "
        "để tách ranh giới hình thái thực tế giữa mô bỏng và da lành bên trong từng khung.",
    )
    add_bullet(
        "Bước 3 – Hợp nhất đa ổ bỏng và gán nhãn cấp độ ca bệnh: ",
        "Với ảnh có nhiều vết bỏng rời rạc (M >= 2 hộp), các mặt nạ thành phần được hợp nhất bằng phép tuyển logic từng điểm ảnh (Logical OR: "
        "M_final = M_1 OR ... OR M_M) rồi nội suy bậc gần nhất (INTER_NEAREST) khớp kích thước (W, H) gốc. Nhãn phân loại của ảnh được gán theo "
        "cấp độ nặng nhất hiện diện (max c_m) đúng nguyên tắc ưu tiên cấp cứu; nếu SAM không bắt được biên con, thuật toán dự phòng (fallback) giữ nguyên vùng hộp.",
    )
    add_bullet(
        "Bước 4 – Kiểm định định lượng mặt nạ: ",
        "Đối chiếu trên toàn bộ 1,225 ảnh cho thấy tỷ lệ lấp đầy bên trong khung chữ nhật (BBox Fill Ratio) giảm từ 100.00% xuống 74.74% "
        "(loại bỏ 25.26% diện tích da lành và nền thừa ở 4 góc hộp), độ chính xác điểm ảnh nằm trong hộp đạt 94.09%, điều chỉnh diện tích bỏng "
        "trung bình từ 19.93% về mức thực tế 16.45% ± 13.85% (trung vị 12.46%, khoảng tứ phân vị 6.00% – 23.11%).",
    )
    add_figure_if_exists("outputs/figures/sam_mask_demo.png", "Minh họa quy trình chuyển đổi nhãn khung chữ nhật YOLO sang mặt nạ từng pixel bằng MobileSAM.")

    add_h2("3.3. Phân chia dữ liệu, Chuẩn bị tập ROI và Kiểm soát rò rỉ dữ liệu (Data Leakage)")
    add_p(
        "Tập dữ liệu 1,225 ảnh gốc được chia phân tầng (stratified split) theo cấp độ bỏng thành ba tập độc lập ngay từ bước đầu tiên (Bảng 2), "
        "trong đó tập Test độc lập gồm 187 ảnh (15.27%) được khóa cố định xuyên suốt toàn bộ nghiên cứu."
    )
    add_caption("Bảng 2. Thống kê phân bố số lượng mẫu và tỷ lệ diện tích bỏng trên các tập dữ liệu chuẩn.", is_table=True)
    build_styled_table(
        doc,
        headers=["Tập dữ liệu", "Tổng số ảnh", "Độ 1 (Lớp 0)", "Độ 2 (Lớp 1)", "Độ 3 (Lớp 2)", "Diện tích bỏng TB"],
        rows=[
            ["Training (train.csv)", "856", "359 (41.94%)", "345 (40.30%)", "152 (17.76%)", "16.78%"],
            ["Validation (val.csv)", "182", "76 (41.76%)", "74 (40.66%)", "32 (17.58%)", "17.71%"],
            ["Test độc lập (test.csv)", "187", "78 (41.71%)", "75 (40.11%)", "34 (18.18%)", "13.74%"],
            ["Tổng cộng", "1,225", "513 (41.88%)", "494 (40.33%)", "218 (17.80%)", "16.45%"],
        ],
        col_widths_cm=[3.6, 2.1, 2.7, 2.7, 2.6, 2.3],
        bold_rows=[3],
    )

    add_academic_note_box(
        doc,
        "Hệ thống áp dụng 3 lớp kiểm soát chống rò rỉ dữ liệu nghiêm ngặt: (1) Chia train.csv, val.csv, test.csv ở cấp độ ảnh gốc trước, sau đó mới "
        "chạy trích xuất vùng quan tâm độc lập để sinh train_roi.csv, val_roi.csv, test_roi.csv (tuyệt đối không cắt ROI hay nhân bản ảnh trước khi chia tập); "
        "(2) Trong Synchronized Stratified 5-Fold trên 1,038 ảnh phát triển (856 Train + 182 Val), danh sách image_id ở mỗi Fold (~830 Train / ~208 Val) "
        "được đồng bộ tuyệt đối giữa Giai đoạn 1 và Giai đoạn 2 (được kiểm chứng tự động qua unit test tests/test_5fold_cv.py); "
        "(3) Hệ số chi phí Bayes c3 chỉ được tối ưu trên 1,038 dự đoán Validation ngoài mẫu (OOF), và ngưỡng cổng phân luồng tau trong bài kiểm tra OOD "
        "được khóa cố định trên tập Validation gốc. Hạn chế khách quan được ghi nhận minh bạch là dữ liệu Kaggle gốc không có trường mã định danh bệnh nhân (patient_id).",
        title="Kiểm soát Data Leakage",
    )

    add_h2("3.4. Bộ dữ liệu Kiểm chứng Ngoại viện (BIP_US) và Ngoài miền (ISIC OOD)")
    add_p("Nhằm đánh giá khả năng tổng quát hóa ngoài dữ liệu Kaggle ban đầu (tools/download_external_datasets.py), nghiên cứu sử dụng hai nguồn độc lập:")
    add_bullet(
        "BIP_US Burn Database (ĐH Seville & BV Virgen del Rocío, Tây Ban Nha): ",
        "Gồm 94 ảnh bỏng lâm sàng nội viện đã được tác giả gốc cắt sát vùng mô tổn thương đặt trên nền xám phẳng, phân thành 74 ca Độ 2 "
        "(42 Superficial dermal, 32 Deep dermal) và 20 ca Độ 3 (Full-thickness).",
    )
    add_bullet(
        "Tập mẫu không phải bỏng (Non-Burn OOD — 184 mẫu): ",
        "Gồm 64 mảnh da người lành và phông nền bệnh viện trích xuất cách ranh giới vết bỏng tối thiểu 25 px từ tập Test, "
        "kết hợp 120 ảnh tổn thương da liễu thực tế từ tập kiểm thử công khai ISIC (u hắc tố melanoma, nốt ruồi sắc tố, tổn thương mạch máu đỏ, dày sừng ánh sáng).",
    )

    # ==========================================================================
    # CHƯƠNG 4: PHƯƠNG PHÁP ĐỀ XUẤT VÀ KIẾN TRÚC HỆ THỐNG TOÀN DIỆN
    # ==========================================================================
    add_h1("4. PHƯƠNG PHÁP ĐỀ XUẤT VÀ KIẾN TRÚC HỆ THỐNG (PROPOSED METHODOLOGY)")

    add_h2("4.1. Tổng quan Kiến trúc Hệ thống Hai Giai đoạn Nhận thức Độ bất định Kép")
    add_p(
        "Toàn bộ phương pháp đề xuất (cài đặt tại mô-đun trung tâm src/vision/burn_analyzer.py) được thiết kế thành một đường ống xử lý liên hoàn "
        "gồm hai phân khu: quy trình chuẩn hóa dữ liệu nhãn yếu ngoại tuyến (Phần A) và luồng suy luận lâm sàng trực tuyến bảy khối chức năng (Phần B)."
    )
    add_figure_if_exists(
        "outputs/figures/chart_pipeline_architecture.png",
        "Sơ đồ kiến trúc tổng thể Hệ thống Phân tích Vết bỏng Hai Giai đoạn Nhận thức Độ bất định Kép và Chuẩn hóa Giải phẫu.",
        width_cm=16.0,
    )
    add_p(
        "Trong luồng suy luận trực tuyến, ảnh RGB đầu vào được chuẩn hóa về kích thước 256x256 để đi qua Khối 2 (Giai đoạn 1: 5-Fold U-Net + 4x TTA), "
        "sinh đồng thời mặt nạ vết bỏng hợp nhất và bản đồ nhiệt độ bất định không gian biên. Từ mặt nạ này, luồng xử lý tách thành hai nhánh cầu nối "
        "song song: Nhánh 3A thực hiện lọc nhiễu hình thái học, mở rộng đệm an toàn 15% và đệm khung vuông 224x224 để cấp vùng ROI không biến dạng cho "
        "Khối 4 (Giai đoạn 2: 5-Fold Asymmetric R-EDL); trong khi Nhánh 3B kết hợp ảnh gốc để tách vùng da bộ phận chụp được, quy chiếu với thông số "
        "giải phẫu bệnh nhân nhằm xuất khoảng tin cậy [TBSA_low, TBSA_high]. Ở đầu ra Giai đoạn 2, vector bằng chứng hợp nhất từ 5 Fold quyết định "
        "độ sâu vết bỏng (Độ 1/2/3), trích xuất bản đồ giải thích Grad-CAM tại tầng layer4[-1] (Khối 7), đồng thời truyền độ bất định nhận thức u = 3/S "
        "vào Cổng Phân luồng Lâm sàng (Khối 6). Chỉ những ca đạt chuẩn an toàn (u <= tau_85%) mới được chấp nhận tự động; cuối cùng, khoảng % TBSA và "
        "cấp độ bỏng được đưa vào mô-đun Phác đồ Hồi sức Parkland (Khối 5) có tích hợp ba chốt chặn an toàn lâm sàng."
    )

    add_h2("4.2. Tiền xử lý Ảnh và Chiến lược Tăng cường Dữ liệu (Data Augmentation)")
    add_p(
        "Để mô hình thích nghi với biến thiên góc chụp và ánh sáng thực tế mà không làm sai lệch đặc trưng bệnh học màu sắc của mô bỏng, "
        "mô-đun src/vision/transforms.py thiết kế quy trình tăng cường dữ liệu bằng thư viện Albumentations (Bảng 3)."
    )
    add_caption("Bảng 3. Cấu hình chi tiết quy trình Tiền xử lý và Tăng cường dữ liệu huấn luyện.", is_table=True)
    build_styled_table(
        doc,
        headers=["Nhóm biến đổi", "Phép biến đổi", "Tham số kỹ thuật", "Xác suất", "Đối tượng áp dụng"],
        rows=[
            ["Chuẩn hóa khung", "Resize", "256x256 (GĐ 1) / 224x224 (GĐ 2)", "p = 1.0", "Ảnh & Mask (Mọi tập)"],
            ["Hình học đồng bộ", "Horizontal / Vertical Flip", "Lật đối xứng ngang / dọc", "0.5 / 0.2", "Ảnh & Mask (Train)"],
            ["Hình học đồng bộ", "RandomRotate90", "Xoay ngẫu nhiên góc bội số 90°", "p = 0.3", "Ảnh & Mask (Train)"],
            ["Hình học đồng bộ", "Affine", "Co giãn 0.9–1.1, dịch ±6%, xoay ±20°", "p = 0.5", "Ảnh & Mask (Train)"],
            ["Quang học & Màu", "ColorJitter", "bright=0.2, contrast=0.2, sat=0.2, hue=0.05", "p = 0.4", "Chỉ Ảnh RGB (Train)"],
            ["Nhiễu thu nhận", "OneOf(GaussianBlur, GaussNoise)", "Nhân làm mờ (3, 5) hoặc nhiễu hạt cảm biến", "p = 0.3", "Chỉ Ảnh RGB (Train)"],
            ["Chuẩn hóa Tensor", "Normalize (ImageNet)", "mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)", "p = 1.0", "Chỉ Ảnh RGB (Mọi tập)"],
        ],
        col_widths_cm=[2.8, 3.3, 4.9, 1.8, 3.2],
        left_align_cols=(0, 1, 2),
    )
    add_p(
        "Nguyên tắc y sinh cốt lõi trong Bảng 3 là tham số dịch chuyển tông màu hue = 0.05 được khống chế rất hẹp: trên lâm sàng, "
        "sắc thái đỏ tươi/hồng ướt của ban đỏ và sung huyết trung bì (Độ 1, Độ 2) đối lập trực tiếp với sắc vàng sáp hoặc nâu đen của giả mạc "
        "hoại tử (Độ 3). Nếu xoay hue biên độ lớn, ảnh bỏng Độ 2 sẽ bị biến đổi nhân tạo sang màu vàng/nâu nhưng vẫn giữ nhãn Độ 2, làm nhiễu loạn "
        "ranh giới phân lớp. Trên tập Validation và Test, mọi phép biến đổi ngẫu nhiên đều bị vô hiệu hóa hoàn toàn."
    )
    add_figure_if_exists("outputs/figures/augmentation_demo.png", "Minh họa trực quan các phép biến đổi hình học đồng bộ Ảnh – Mask và biến đổi quang học trong huấn luyện.")

    add_h2("4.3. Giai đoạn 1: Phân đoạn 5-Fold U-Net + 4x TTA và Định lượng Độ bất định Không gian Biên")
    add_p(
        "Mô hình phân đoạn sử dụng kiến trúc U-Net với encoder ResNet-34 khởi tạo từ trọng số ImageNet và các kết nối tắt đa tỷ lệ (skip connections). "
        "Hàm mất mát huấn luyện là ComboLoss (src/vision/losses.py), kết hợp cân bằng giữa Binary Cross-Entropy từng điểm ảnh và Soft Dice Loss cấp độ vùng:"
    )
    add_formula("L_Combo(P, Y) = 0.5 * L_BCE(P, Y) + 0.5 * [ 1 - (2 * sum(P_i * Y_i) + eps) / (sum(P_i) + sum(Y_i) + eps) ],  eps = 1e-6")
    add_p(
        "Khi suy luận theo chiến lược của nnU-Net [5], ảnh 256x256 đi qua K = 5 mô hình từ 5 Fold kết hợp trung bình 4 phép biến đổi lật gương "
        "(4x Flip TTA: ảnh gốc, lật ngang, lật dọc, lật hai chiều), thu được ngăn xếp bản đồ xác suất {P_k(x, y)} (k = 1..5). Mô-đun "
        "src/vision/spatial_uncertainty.py tính xác suất trung bình P_bar(x, y), độ lệch chuẩn liên Fold sigma(x, y), Entropy dự đoán chuẩn hóa "
        "và Thông tin tương hỗ nhận thức (BALD Mutual Information) [9]:"
    )
    add_formula("H(P_bar) = [ -P_bar * ln(P_bar) - (1 - P_bar) * ln(1 - P_bar) ] / ln(2) ;   MI(x, y) = H(P_bar) - (1/K) * sum_k H(P_k)")
    add_p(
        "Nhằm ngăn nền da lành khổng lồ (~83.55% diện tích khung) làm pha loãng chỉ số bất định cấp độ ảnh, hệ thống chỉ tổng hợp độ bất định "
        "trên vùng nghi ngờ hoạt động (P_bar(x, y) >= 0.10). Từ diện tích phân đoạn của 5 Fold, hệ thống xuất khoảng diện tích tin cậy [TBSA_low, TBSA_high] "
        "và tự động kích hoạt cờ cảnh báo an toàn ranh giới (borderline_10pct_warning) khi ngưỡng sốc 10% TBSA nằm trong khoảng này."
    )

    add_h2("4.4. Hậu xử lý Hình thái học, Chuẩn hóa Giải phẫu % TBSA và Trích xuất Vùng Quan tâm ROI")
    add_p("Từ mặt nạ xác suất trung bình P_bar(x, y) > 0.5, hệ thống triển khai hai thuật toán xử lý ảnh chuyên biệt làm cầu nối liên giai đoạn:")
    add_h3("4.4.1. Lọc nhiễu hình thái học và Trích xuất tập ROI bảo toàn tỷ lệ (src/vision/postprocessing.py)")
    add_bullet(
        "Làm sạch mặt nạ nhị phân: ",
        "Áp dụng phép đóng hình thái học (Morphological Closing) với nhân cấu trúc hình elip 5x5 để lấp kín các lỗ khuyết nhỏ bên trong vết bỏng "
        "do lóa sáng dịch tiết, tiếp nối bằng phân tích thành phần liên thông 8 láng giềng (8-Connected Components) nhằm xóa bỏ các đốm nhiễu dương tính giả "
        "cô lập có diện tích < 50 pixel.",
    )
    add_bullet(
        "Đệm ngữ cảnh 15% và Đệm khung vuông (Square Padding): ",
        "Từ mặt nạ đã làm sạch, hộp bao cực trị [x_min, y_min, x_max, y_max] được mở rộng thêm 15% chiều rộng và chiều cao (padding_ratio = 0.15) "
        "ra vùng da lành kế cận để cung cấp mốc tham chiếu màu da tự nhiên cho Giai đoạn 2. Trước khi đưa về kích thước 224x224, vùng cắt được mở rộng "
        "thành hình vuông tâm đối xứng (hoặc đệm viền đen BORDER_CONSTANT khi chạm mép ảnh) nhằm bảo toàn tỷ lệ hình học (aspect ratio), chống biến dạng mô.",
    )

    add_h3("4.4.2. Tách nền da tự động và Chuẩn hóa % TBSA giải phẫu (src/vision/anatomical_tbsa.py)")
    add_bullet(
        "Tách vùng da bộ phận chụp được (N_skin): ",
        "Để loại bỏ quần áo, ga giường và ngoại cảnh khỏi mẫu số tính diện tích, thuật toán kết hợp ngưỡng quang phổ sắc tố da trên không gian màu "
        "YCrCb + HSV với kỹ thuật lấy mẫu thích nghi tại vành đai quanh vết bỏng (Peri-lesional Ring, nới biên Cr >= 128, Cb <= 135 cho tông da sẫm "
        "và đèn LED trắng lạnh), sau đó đóng hình thái học lấp kín đường bao bộ phận.",
    )
    add_bullet(
        "Công thức quy chiếu giải phẫu lâm sàng: ",
        "Gọi N_burn là số pixel vết bỏng, W_region là tỷ trọng % TBSA chuẩn của bộ phận cơ thể và C_fov thuộc (0, 1] là hệ số tỷ lệ khung vùng chụp:",
    )
    add_formula("% TBSA = min( W_region , (N_burn / N_skin) * C_fov * W_region )")
    add_p(
        "Hệ thống hỗ trợ đầy đủ Luật số 9 Wallace cho người lớn (Đầu-Mặt-Cổ 9%, Thân trước/sau 18%, Cánh tay 9%, Cẳng tay 4%, Đùi 9%, Cẳng chân 7%), "
        "Quy tắc bàn tay 1% (Palmar Rule), và tự động nội suy bảng Lund-Browder nhi khoa khi bệnh nhân dưới 15 tuổi. Ngoài ra, mô-đun phát hiện tự động "
        "ảnh chụp cận cảnh dí sát (Close-up Warning khi vùng da phủ >= 88% diện tích và chạm >= 82% chu vi ảnh), hoặc tính diện tích cm² chia cho tổng "
        "diện tích da cơ thể BSA Mosteller khi người dùng cung cấp thước hiệu chuẩn vật lý (pixels_per_cm)."
    )

    add_h2("4.5. Giai đoạn 2: Phân loại 5-Fold Asymmetric Class-Balanced R-EDL và Phân luồng Lâm sàng")
    add_p(
        "Trên ảnh ROI 224x224, mạng ResNet-34 sinh vector logits z = (z_1, z_2, z_3). Khắc phục hiện tượng triệt tiêu đạo hàm của hàm softplus [7, 8], "
        "mô-đun src/vision/edl_loss.py ánh xạ bằng chứng không âm qua hàm mũ giới hạn miền: e_k = exp(clamp(z_k, -10, 10)), tham số phân phối Dirichlet "
        "là alpha_k = e_k + 1 và tổng độ mạnh bằng chứng S = sum(alpha_k). Từ đó xác suất kỳ vọng của lớp k là p_hat_k = alpha_k / S và độ bất định nhận thức "
        "(epistemic vacuity) là u = K / S = 3 / S."
    )
    add_p(
        "Do lớp bỏng nặng Độ 3 chỉ chiếm 17.80% tổng số mẫu, nó xuất hiện như nhãn âm tính trên 82.20% số mẫu thuộc Độ 1 và Độ 2; nếu phạt KL đối xứng chuẩn, "
        "bằng chứng của Độ 3 sẽ bị ép về 0 quá mức gây bỏ sót ca nguy kịch. Nhóm đề xuất hàm mất mát Asymmetric Class-Balanced R-EDL:"
    )
    add_formula("L_R-EDL = sum_k [ w_k * y_k * (psi(S) - psi(alpha_k)) ] + lambda_t * KL( Dir(alpha_tilde) || Dir(1) )")
    add_formula("alpha_tilde_k = 1 + (1 - y_k) * (alpha_k - 1) * gamma_k ,    gamma_k = clamp( min(w) / w_k , 0.1 , 1.0 )")
    add_p(
        "trong đó psi(.) là hàm Digamma, w_k là trọng số lớp nghịch đảo tần suất và hệ số gamma_k < 1 giúp giảm lực phạt KL trên lớp thiểu số Độ 3. "
        "Khi kết hợp 5 Fold (Evidential Fusion) [6], vector bằng chứng của 5 mô hình được lấy trung bình trước khi tính p_hat và u, kèm bước hậu hiệu chuẩn "
        "chi phí Bayes ngoài mẫu (OOF Bayes, c_3 = 1.95). Cổng Phân luồng Lâm sàng (Selective Clinical Triage) chấp nhận chẩn đoán tự động khi u <= tau_85% "
        "(0.1180) và kích hoạt trạng thái từ chối an toàn ABSTAIN chuyển bác sĩ chuyên khoa khi u > tau_85% hoặc độ tin cậy < 60%."
    )

    add_h2("4.6. Giải thích Mô hình bằng Grad-CAM (XAI) và Ba Chốt chặn An toàn Phác đồ Parkland")
    add_h3("4.6.1. Trực quan hóa vùng quyết định bằng Grad-CAM (src/utils/gradcam.py)")
    add_p(
        "Để minh bạch hóa quyết định phân loại, hệ thống cài đặt thuật toán Grad-CAM thuần PyTorch qua cơ chế Forward/Backward Hook gắn vào tầng tích chập "
        "cuối cùng layer4[-1] của ResNet-34. Gọi A^k là bản đồ đặc trưng kênh thứ k và z^c là điểm logit của cấp độ bỏng dự đoán c, trọng số kênh alpha_k^c "
        "và bản đồ nhiệt kích hoạt L_Grad-CAM^c được tính bởi:"
    )
    add_formula("alpha_k^c = (1 / (H' * W')) * sum_{i,j} ( d z^c / d A_{i,j}^k ) ;     L_Grad-CAM^c = ReLU( sum_k alpha_k^c * A^k )")
    add_p(
        "Hàm ReLU chỉ giữ lại các đặc trưng làm tăng điểm chẩn đoán của lớp c; bản đồ sau đó được chuẩn hóa về [0, 1], phóng lên kích thước 224x224, "
        "ánh xạ bảng màu nhiệt JET và trộn đè lên ảnh ROI theo tỷ lệ Alpha Blending (0.55 ảnh gốc + 0.45 bản đồ nhiệt)."
    )

    add_h3("4.6.2. Phác đồ bù dịch Parkland và Ba chốt chặn an toàn lâm sàng (src/vision/burn_analyzer.py)")
    add_p(
        "Khoảng thể tích dung dịch tinh thể Ringer Lactate trong 24 giờ đầu được tính theo khoảng diện tích bất định: "
        "[V_low, V_high] = 4 ml * W_kg * [% TBSA_low, % TBSA_high], truyền 50% trong 8 giờ đầu tính từ thời điểm xảy ra bỏng và 50% trong 16 giờ kế tiếp, "
        "đi kèm ba chốt chặn an toàn cứng:"
    )
    add_bullet(
        "Chốt chặn 1 (Ngưỡng chỉ định): ",
        "Chống chỉ định truyền dịch tĩnh mạch đối với Bỏng Độ 1 (dù diện tích rộng) hoặc bỏng Độ 2–3 có TBSA < 10%, chuyển sang hướng dẫn bù dịch Oresol "
        "đường uống và sơ cứu tại chỗ theo QĐ 4242/QĐ-BYT.",
    )
    add_bullet(
        "Chốt chặn 2 (Chống quá tải dịch ở ca nhập viện muộn >= 8 giờ): ",
        "Khi bệnh nhân đến viện muộn >= 8 giờ sau bỏng, hệ thống khóa cơ chế tự động chia dồn nửa lượng dịch đầu vào khoảng thời gian ngắn (phòng nguy cơ "
        "phù phổi cấp do truyền bolus quá tải), yêu cầu bác sĩ hồi sức điều chỉnh tốc độ theo đáp ứng huyết động và nước tiểu mục tiêu (0.5–1.0 ml/kg/giờ).",
    )
    add_bullet(
        "Chốt chặn 3 (An toàn bệnh nhi < 15 tuổi): ",
        "Hạ ngưỡng cảnh báo bỏng nặng chuyển tuyến xuống 10% TBSA (so với 15% ở người lớn) và tự động bổ sung khuyến nghị phối hợp dịch duy trì có chứa "
        "Glucose theo công thức Holliday-Segar (4-2-1) nhằm phòng hạ đường huyết ở trẻ em.",
    )

    # ==========================================================================
    # CHƯƠNG 5: THIẾT LẬP THỰC NGHIỆM
    # ==========================================================================
    add_h1("5. THIẾT LẬP THỰC NGHIỆM VÀ ĐỘ ĐO ĐÁNH GIÁ (EXPERIMENTAL SETUP)")
    add_bullet(
        "Hạ tầng tính toán & Tính tái lập: ",
        "Thực nghiệm huấn luyện trên Google Colab GPU NVIDIA Tesla T4 (16 GB VRAM) với PyTorch. Mã nguồn khóa đồng bộ PYTHONHASHSEED = 42, "
        "random.seed(42), numpy.random.seed(42), torch.manual_seed(42), cudnn.deterministic = True, cudnn.benchmark = False và bộ sinh số ngẫu nhiên "
        "DataLoader nhằm bảo đảm tái lập tuyệt đối.",
    )
    add_bullet(
        "Siêu tham số huấn luyện: ",
        "Giai đoạn 1 huấn luyện tối đa 35 epochs (AdamW, lr = 3e-4, weight_decay = 1e-4, CosineAnnealingLR, batch_size = 16 cho ResNet-34 "
        "và 8 cho ConvNeXt-Tiny, dừng sớm patience = 8–10 theo Validation Dice). Giai đoạn 2 huấn luyện tối đa 30 epochs (AdamW, lr = 3e-4, "
        "weight_decay = 1e-4, CosineAnnealingLR, batch_size = 16, dropout = 0.2, kl_weight = 0.04, annealing_epochs = 10, patience = 8 theo Validation Macro F1).",
    )
    add_bullet(
        "Lý giải lựa chọn bộ độ đo đánh giá: ",
        "Ở Giai đoạn 1, Dice (DSC) và IoU (Jaccard) được chọn làm thước đo chính thay cho Pixel Accuracy (do vùng nền không bỏng chiếm trung bình 83.55% "
        "diện tích ảnh nên dự đoán toàn nền vẫn đạt >83% Pixel Accuracy ảo); hệ số tương quan hạng phi tham số Spearman rho kiểm định mối liên hệ giữa "
        "độ bất định biên và sai số thực tế (1 - Dice). Ở Giai đoạn 2, bên cạnh Overall Accuracy, Macro F1 đánh giá công bằng giữa 3 lớp mất cân bằng, "
        "Recall Độ 3 đo độ nhạy phát hiện ca nguy kịch, ECE (10 bins) đo sai số hiệu chuẩn xác suất, kết hợp kiểm định một phía Mann-Whitney U (p-value), "
        "AUROC và AURC để đánh giá năng lực phát hiện ca lỗi và ảnh lạ OOD của độ bất định u.",
    )

    # ==========================================================================
    # CHƯƠNG 6: KẾT QUẢ THỰC NGHIỆM VÀ BÀN LUẬN KHOA HỌC
    # ==========================================================================
    add_h1("6. KẾT QUẢ THỰC NGHIỆM VÀ BÀN LUẬN KHOA HỌC (RESULTS AND DISCUSSION)")

    add_h2("6.1. Kết quả Ablation Study và Kiểm chứng 5-Fold Giai đoạn 1 (Phân đoạn & Bất định Biên)")
    add_p(
        "Bảng 4 trình bày kết quả Ablation có kiểm soát từng yếu tố (Loss, Backbone, Attention) trên tập chia cố định gốc (seed = 42) "
        "và kết quả kiểm chứng chéo 5-Fold Cross-Validation trên 187 ảnh Test độc lập."
    )
    add_caption("Bảng 4. Kết quả Ablation Study (1-Model) và Kiểm chứng 5-Fold cho bài toán Phân đoạn vết bỏng (187 ảnh Test).", is_table=True)
    build_styled_table(
        doc,
        headers=["Cấu hình mô hình phân đoạn", "Val Dice", "Test Dice (Std)", "Test IoU (Std)", "Test Dice (+TTA)", "Test IoU (+TTA)", "Tham số"],
        rows=[
            ["Phần 1: Ablation Study 1-Model (Cùng điều kiện chia cố định, seed = 42)", "", "", "", "", "", ""],
            ["U-Net (ResNet-34) + Focal Tversky", "65.89%", "60.68%", "43.55%", "59.78%", "42.63%", "24.44M"],
            ["U-Net (ConvNeXt-Tiny) + Combo", "[JSON]", "[JSON]", "[JSON]", "[JSON]", "[JSON]", "~31.0M"],
            ["Att U-Net (ResNet-34 + scSE) + Combo", "65.18%", "62.11%", "45.04%", "63.14%", "46.14%", "24.55M"],
            ["U-Net (ResNet-34) + Combo (Chọn)", "65.98%", "63.02%", "46.01%", "63.61%", "46.64%", "24.44M"],
            ["Phần 2: Kiểm chứng 5-Fold Cross-Validation & Self-Ensemble (Mô hình chọn)", "", "", "", "", "", ""],
            ["5-Fold Single-Model (Mean ± Std)", "—", "61.60% ± 0.84%", "44.51% ± 0.87%", "—", "—", "24.44M"],
            ["5-Fold Self-Ensemble (U-Net + Combo)", "—", "63.50%", "46.51%", "63.80%", "46.84%", "5×24.44M"],
        ],
        col_widths_cm=[4.8, 1.7, 2.1, 1.9, 2.0, 1.9, 1.6],
        bold_rows=[4, 7],
        section_rows=[0, 5],
    )
    add_p(
        "Ghi chú: Hàng U-Net (ConvNeXt-Tiny) + Combo điền trực tiếp từ tệp unet_convnext_combo_test_results.json đã lưu trên Google Drive.",
        italic=True,
        space_after=6,
    )
    add_figure_if_exists("outputs/figures/chart_seg_comparison.png", "Đối sánh trực quan hiệu năng phân đoạn giữa các cấu hình Ablation và tổ hợp 5-Fold Self-Ensemble trên 187 ảnh Test.", width_cm=14.8)
    add_p(
        "Kết quả ở Bảng 4 làm rõ ba nhận xét thực nghiệm: (1) Trên cùng kiến trúc U-Net (ResNet-34), ComboLoss vượt Focal Tversky "
        "+2.34% Standard Dice (63.02% so với 60.68%) và tương thích tốt với 4x TTA (+0.59%), trong khi Focal Tversky bị giảm điểm khi dùng TTA "
        "(xuống 59.78%) do trọng số phạt âm tính giả cao (beta = 0.7) khiến vùng dự đoán dư ở rìa mờ bị loang rộng khi lấy trung bình 4 hướng lật; "
        "(2) Bổ sung cổng chú ý scSE làm giảm -0.91% Dice (62.11% so với 63.02%), cho thấy phép nén kênh/không gian toàn cục làm suy yếu tín hiệu vùng "
        "ban đỏ tương phản thấp, phù hợp với quan sát của nnU-Net [5]; (3) Qua 5-Fold CV, mô hình đạt độ ổn định cao (độ lệch chuẩn chỉ ±0.84%) và khi "
        "hợp nhất 5-Fold Self-Ensemble + 4x TTA đạt 63.80% Dice / 46.84% IoU."
    )
    add_p(
        "Đánh giá định lượng độ bất định không gian trên 187 ảnh Test cho thấy sai số tuyệt đối trung bình diện tích khung là MAE = 7.31% "
        "(độ lệch liên Fold ±3.49%). Hệ số biến thiên diện tích giữa 5 Fold tương quan thuận mức mạnh với sai số phân đoạn thực tế (1 - Dice) đạt "
        "Spearman rho = 0.5190 (p = 2.760e-14); Entropy vùng biên đạt Spearman rho = 0.3631 (p = 3.270e-07). Năng lực phát hiện sớm các ca phân đoạn "
        "kém (Dice < 50%) dựa trên độ bất định không gian đạt AUROC = 72.91% (Mann-Whitney p = 1.278e-07), đồng thời hệ thống tự động phát hiện 2 ca "
        "có khoảng bất định cắt ngang ngưỡng truyền dịch 10% TBSA để cảnh báo bác sĩ kiểm tra lại."
    )
    add_figure_if_exists("outputs/figures/kfold_unet_resnet34_combo_spatial_uncertainty_q1.png", "Tương quan giữa độ bất định không gian 5-Fold và sai số phân đoạn trên 187 ảnh Test.")
    add_figure_if_exists("outputs/figures/kfold_unet_resnet34_combo_spatial_gallery_q1.png", "Minh họa trực quan mặt nạ 5-Fold, bản đồ nhiệt bất định biên và khoảng dịch truyền Parkland.")

    add_h2("6.2. Kết quả Đối chứng 5-Fold Giai đoạn 2 (Phân loại & Hiệu chuẩn Độ bất định)")
    add_caption("Bảng 5. Đối sánh các mô hình Phân loại 1-Model và Kiểm chứng công bằng 5-Fold trên 187 ảnh Test ROI độc lập.", is_table=True)
    build_styled_table(
        doc,
        headers=["Phương pháp phân loại", "Accuracy", "Macro F1", "Recall Độ 3", "ECE ↓", "Kiểm định u (p-value)"],
        rows=[
            ["Phần 1: Đánh giá 1-Model trên tập chia cố định gốc (seed = 42)", "", "", "", "", ""],
            ["ResNet-34 + Weighted CE", "78.61%", "78.31%", "76.47%", "5.96%", "—"],
            ["ResNet-34 + Asymmetric R-EDL (exp)", "75.40%", "75.81%", "73.53%", "5.02%", "p = 8.811e-06 (AUROC 71.11%)"],
            ["Phần 2: Kiểm chứng 5-Fold Cross-Validation & Ensemble (Đối chứng công bằng)", "", "", "", "", ""],
            ["5-Fold Weighted CE (Mean ± Std)", "74.23% ± 1.44%", "73.93% ± 1.59%", "71.77% ± 7.38%", "—", "—"],
            ["5-Fold Asymmetric R-EDL (Mean ± Std)", "74.01% ± 2.61%", "73.60% ± 1.90%", "71.76% ± 7.95%", "—", "—"],
            ["5-Fold Weighted CE Ensemble (c3 = 1.0)", "76.47%", "75.91%", "73.53%", "11.78%", "p = 2.546e-08 (1 - max p)"],
            ["5-Fold R-EDL Ensemble (c3 = 1.0)", "80.21%", "79.82%", "76.47%", "3.89%", "p = 4.617e-05 (u = 3/S)"],
            ["5-Fold R-EDL + OOF Bayes (c3 = 1.95)", "79.68%", "79.05%", "79.41%", "3.89%", "p = 4.617e-05 (u = 3/S)"],
        ],
        col_widths_cm=[5.2, 2.3, 2.3, 2.2, 1.4, 2.6],
        bold_rows=[7, 8],
        section_rows=[0, 3],
    )
    add_figure_if_exists("outputs/figures/chart_cls_comparison.png", "Đối sánh hiệu năng phân loại và sai số hiệu chuẩn ECE giữa 5-Fold Weighted CE, 5-Fold R-EDL và chế độ Selective Triage.", width_cm=15.0)
    add_p(
        "Số liệu Bảng 5 làm sáng tỏ ba kết quả trọng tâm: (1) Ở 1-split gốc, Weighted CE đạt 78.61% (cao hơn 1-model R-EDL 75.40%), "
        "nhưng khi đánh giá qua 5 Fold độc lập, hiệu năng đơn lẻ thực chất của hai hàm mất mát là tương đương nhau (74.23% so với 74.01%, "
        "chênh 0.22%), chứng minh con số 78.61% ban đầu có đóng góp từ sự thuận lợi ngẫu nhiên của một lần chia dữ liệu; (2) Khi tổng hợp 5 Fold, "
        "phép lấy trung bình xác suất Softmax của Weighted CE chỉ đạt 76.47% Accuracy và làm sai số hiệu chuẩn phình to lên ECE = 11.78%. Trái lại, "
        "hợp nhất bằng chứng Dirichlet của Asymmetric R-EDL đẩy Accuracy lên 80.21% (+3.74%), Macro F1 đạt 79.82% (+3.91%) và kéo ECE xuống 3.89% "
        "(tốt hơn gấp 3 lần). Chế độ hậu hiệu chuẩn OOF Bayes (c_3 = 1.95) nâng tiếp Recall Độ 3 lên 79.41% chỉ với mức đánh đổi 0.53% Accuracy (1 ảnh); "
        "(3) Trong cơ chế Selective Clinical Triage, độ bất định u của nhóm ca sai (0.0944 ± 0.0458) cao hơn có ý nghĩa thống kê so với nhóm ca đúng "
        "(0.0619 ± 0.0418, Mann-Whitney p = 4.617e-05, AURC = 0.1016). Khi giữ lại 85% số ca có độ bất định thấp nhất (159/187 ca, u <= 0.1180) và chuyển "
        "15% ca nghi ngờ (28 ca) sang bác sĩ, hiệu năng tăng vọt lên 83.65% Accuracy, 83.40% Macro F1 và 82.14% Recall Độ 3 (ở 70% Coverage đạt 85.50% Accuracy)."
    )
    add_figure_if_exists("outputs/figures/kfold_cls_resnet34_edl_5fold_ensemble_selective_q1.png", "Đường cong Selective Prediction và phân tách độ bất định u của 5-Fold Asymmetric R-EDL.")

    add_h2("6.3. Kiểm chứng Chặn ảnh lạ (OOD) và Độ bền dưới Nhiễu thực tế")
    add_p(
        "Sử dụng ngưỡng tau khóa cố định tại phân vị 85% trên tập Validation gốc (không điều chỉnh trên dữ liệu kiểm thử), bài kiểm tra trên 184 mẫu "
        "không phải bỏng (64 mảnh da lành/nền bệnh viện + 120 ảnh tổn thương da liễu ISIC) ghi nhận độ bất định trung bình tăng rõ rệt từ 0.0685 (ảnh bỏng) "
        "lên 0.0894 (ảnh OOD, Mann-Whitney p = 2.581e-06). Mô hình 5-Fold R-EDL đạt OOD AUROC = 63.68% và chặn an toàn được 44.57% mẫu không phải bỏng, "
        "cao hơn +16.31% so với 5-Fold Weighted CE (chỉ chặn được 28.26%, AUROC = 61.60%)."
    )
    add_caption("Bảng 6. Độ bền tổng quát hóa và khả năng tự điều tiết độ bất định dưới nhiễu chụp điện thoại thực tế.", is_table=True)
    build_styled_table(
        doc,
        headers=["Điều kiện suy giảm chất lượng ảnh", "Full Acc (100% ca)", "Selective Acc (u <= tau)", "Độ bất định TB (u)", "Tỷ lệ giữ lại tự động"],
        rows=[
            ["Ảnh chuẩn (Clean In-Distribution)", "80.21%", "85.71%", "0.0685", "71.1%"],
            ["Thiếu sáng / Đèn vàng (Dim/Warm Lighting)", "72.19%", "78.18%", "0.0867", "58.8%"],
            ["Rung tay mất nét (Handheld Blur)", "79.14%", "88.30%", "0.0923", "50.3%"],
            ["Nén suy hao qua tin nhắn (JPEG Q=22)", "74.33%", "81.82%", "0.0770", "64.7%"],
        ],
        col_widths_cm=[5.6, 2.6, 2.8, 2.5, 2.5],
        bold_rows=[0],
    )
    add_p(
        "Bảng 6 chứng minh cơ chế tự bảo vệ của R-EDL: khi ảnh đầu vào bị suy giảm chất lượng do thiếu sáng, rung mờ hoặc nén mạnh qua mạng, "
        "mô hình tự động nâng mức độ bất định trung bình từ 0.0685 lên 0.0770–0.0923 để chuyển thêm các ca khó sang bác sĩ, nhờ đó duy trì "
        "độ chính xác trên nhóm ca tự động ở mức cao (78.18%–88.30%)."
    )
    add_figure_if_exists("outputs/figures/ood_and_generalization_q1.png", "Kết quả đối chứng chặn ảnh lạ OOD và độ bền dưới các biến đổi chất lượng ảnh thực tế.")

    add_h2("6.4. Bàn luận Khoa học Tổng hợp (Scientific Discussion)")
    add_p("Tổng hợp kết quả thực nghiệm từ toàn bộ hệ thống cho phép rút ra bốn luận điểm bàn luận khoa học chuyên sâu:")
    add_bullet(
        "1. Tính tất yếu của thiết kế tách biệt hai giai đoạn kết hợp chuẩn hóa giải phẫu: ",
        "Các mạng phân loại hộp đen một bước trên toàn bức ảnh dễ học vẹt các dấu hiệu bối cảnh (như ga giường cấp cứu, găng tay phẫu thuật cho ca Độ 3) "
        "và không thể cung cấp % TBSA cho công thức Parkland. Thiết kế tách riêng Giai đoạn 1 phân đoạn vết bỏng, kết hợp lọc vùng da bộ phận "
        "(YCrCb + HSV + Peri-lesional Ring) và cắt ROI có đệm da lành 15%, vừa giải quyết bài toán quy chiếu giải phẫu Wallace / Lund-Browder không cần "
        "chụp ảnh bàn tay phụ như Chang và cộng sự [10], vừa buộc Giai đoạn 2 tập trung thuần túy vào hình thái mô học vết thương.",
    )
    add_bullet(
        "2. Phân tích hiện tượng dịch chuyển miền phân phối (Domain Shift) trên dữ liệu bệnh viện ngoại viện BIP_US: ",
        "Khi đưa 94 ảnh bỏng nội viện từ bộ BIP_US (Tây Ban Nha) vào kiểm thử chéo không huấn luyện lại (zero-shot external validation), hệ thống bộc lộ "
        "rõ tác động của Domain Shift hình học và quang học: toàn bộ ảnh BIP_US đã bị tác giả gốc cắt sát rìa vết bỏng và đặt trên nền xám nhân tạo đồng nhất, "
        "làm mất hoàn toàn vành đai da lành tham chiếu 15% vốn luôn hiện diện trong tập ROI huấn luyện từ Kaggle; đồng thời thiết bị chụp chuyên dụng nội viện "
        "có phổ phản xạ đèn flash khác biệt với ảnh tự nhiên. Phản ứng an toàn đáng ghi nhận của 5-Fold R-EDL trước sự lệch miền này là tự động nâng cao "
        "độ bất định nhận thức u để chuyển các mẫu thiếu ngữ cảnh da nền sang luồng bác sĩ hội chẩn thay vì dự đoán mù quáng (chi tiết số liệu lưu tại "
        "ood_and_generalization_summary_q1.json).",
    )
    add_bullet(
        "3. Cơ sở toán học giúp R-EDL vượt Softmax trong hiệu chuẩn và đánh đổi Risk–Coverage: ",
        "Hàm Softmax chuẩn hóa tỷ đối exp(z_k)/sum(exp(z_j)) nên bất biến với phép tịnh tiến hằng số trên logits — một ảnh nhiễu có logits rất thấp (-5, -6, -6) "
        "vẫn sinh phân phối xác suất giống hệt mẫu rõ ràng (5, 4, 4). Ngược lại, R-EDL bảo toàn biên độ tuyệt đối qua tổng bằng chứng S = sum(exp(z_k) + 1), "
        "cho phép tách biệt rõ 'bất định do xung đột bằng chứng giữa hai độ bỏng liền kề' và 'bất định do thiếu bằng chứng trên ảnh mờ / ảnh OOD'. "
        "Mốc vận hành 85% Coverage (tau = 0.1180) đạt điểm cân bằng tối ưu giữa độ an toàn lâm sàng (83.65% Accuracy, 82.14% Recall Độ 3) và hiệu quả giảm tải "
        "thực tế cho tuyến đầu (chỉ chuyển 15% ca khó sang bác sĩ).",
    )
    add_bullet(
        "4. Đánh đổi giữa chi phí suy luận của 5-Fold Ensemble + TTA và độ tin cậy y tế: ",
        "Tổ hợp 5-Fold U-Net + 4x TTA (20 lượt suy luận ở kích thước nhẹ 256x256) và 5-Fold ResNet-34 (5 lượt ở 224x224) mất khoảng 0.4–1.2 giây mỗi ca "
        "trên GPU (hoặc vài giây trên CPU đa luồng). Khác với bài toán theo dõi video thời gian thực yêu cầu 30–60 FPS, đánh giá sơ cứu bỏng xử lý theo "
        "từng ca ảnh tĩnh; mức trễ vài giây là hoàn toàn xứng đáng để đổi lấy mức giảm 3 lần sai số hiệu chuẩn ECE và khoảng an toàn cho phác đồ Parkland.",
    )

    # ==========================================================================
    # CHƯƠNG 7: PHÂN TÍCH TRƯỜNG HỢP THẤT BẠI
    # ==========================================================================
    add_h1("7. PHÂN TÍCH CÁC TRƯỜNG HỢP THẤT BẠI (FAILURE CASE ANALYSIS)")
    add_p(
        "Đối chiếu trực quan giữa nhóm dự đoán chính xác (Correct Predictions) và nhóm dự đoán sai (Failure Cases) trên 187 ảnh Test độc lập "
        "làm rõ biên giới năng lực hiện tại của hệ thống:"
    )
    add_bullet(
        "Đặc điểm các trường hợp dự đoán chính xác: ",
        "Khi vết bỏng được chụp đủ sáng, khoảng cách vừa phải có lộ vùng da lành lân cận và bề mặt mang dấu hiệu điển hình (ban đỏ khô đồng nhất ở Độ 1; "
        "bóng nước phồng rộp hoặc nền trung bì đỏ ướt ở Độ 2; mảng hoại tử trắng xám hoặc nâu khô ở Độ 3), cả hai giai đoạn đạt độ bất định rất thấp "
        "(u < 0.05) và bản đồ Grad-CAM hội tụ chính xác vào tâm vùng mô tổn thương.",
    )
    add_bullet(
        "Thống kê và phân rã 37 ca phân loại sai (trên 187 ảnh Test): ",
        "Mô hình 5-Fold R-EDL (c_3 = 1.0) có 37 ca dự đoán lệch nhãn, trong đó cổng an toàn u > tau đã tự động phát hiện và giữ lại chuyển bác sĩ "
        "18 / 37 ca lỗi này (chiếm 48.6% tổng số lỗi). Phân bố theo cặp nhầm lẫn gồm: (i) Nhầm lẫn giữa Độ 1 và Độ 2 chiếm 23 / 37 ca (62.2%, gồm 14 ca "
        "Độ 2 → Độ 1 và 9 ca Độ 1 → Độ 2); (ii) Nhầm lẫn giữa Độ 2 và Độ 3 chiếm 11 / 37 ca (29.7%, gồm 6 ca Độ 3 → Độ 2 và 5 ca Độ 2 → Độ 3); "
        "(iii) Nhầm lẫn cách bậc giữa Độ 1 và Độ 3 chỉ chiếm 3 / 37 ca (8.1%, gồm 2 ca Độ 3 → Độ 1 và 1 ca Độ 1 → Độ 3).",
    )

    add_p("Kiểm tra trực tiếp hình ảnh ROI cùng bản đồ nhiệt Grad-CAM chỉ ra ba nguyên nhân gốc rễ của các trường hợp thất bại:")
    add_bullet(
        "1. Sự chuyển tiếp hình thái liên tục giữa các độ bỏng liền kề: ",
        "Vết bỏng trung bì nông (Độ 2 nông) khi bóng nước đã xẹp hoặc khô mặt có màu hồng đỏ đồng nhất rất gần với ban đỏ thượng bì của Độ 1; "
        "tương tự, bỏng trung bì sâu (Độ 2 sâu) có nền trắng hồng nhạt do tổn thương đám rối mạch nông dễ chồng lấp thị giác với giả mạc trắng của Độ 3 — "
        "ngay cả bác sĩ chuyên khoa đôi khi cũng cần theo dõi diễn tiến 48–72 giờ hoặc dùng Laser Doppler mới phân biệt tuyệt đối [1].",
    )
    add_bullet(
        "2. Tác động của cân bằng trắng, sắc tố nền da và lóa sáng phản xạ: ",
        "Dưới ánh đèn vàng ấm hoặc trên nền da sẫm màu, vùng sung huyết đỏ của Độ 2 chuyển sang sắc nâu đỏ sẫm làm tăng bằng chứng giả của Độ 3; "
        "ngược lại, các vệt lóa sáng trắng gắt (specular reflection) trên dịch tiết ướt đôi khi bị tầng layer4 diễn giải nhầm thành mảng hoại tử trắng.",
    )
    add_bullet(
        "3. Lan biên phân đoạn khi phông nền trùng phổ màu vết thương: ",
        "Ở Giai đoạn 1, các ảnh có chăn đệm hoặc quần áo màu đỏ cam sát cạnh vùng da tổn thương làm mặt nạ U-Net lan nhẹ ra mép vải, "
        "khiến khung cắt ROI đưa thêm chi tiết nhiễu nền vào Giai đoạn 2.",
    )
    add_figure_if_exists("outputs/figures/failure_cases_analysis_q1.png", "Phân tích trực quan các ca phân loại sai điển hình kèm vùng chú ý Grad-CAM và trạng thái cổng an toàn R-EDL.")

    # ==========================================================================
    # CHƯƠNG 8: ỨNG DỤNG MINH HỌA
    # ==========================================================================
    add_h1("8. XÂY DỰNG ỨNG DỤNG LÂM SÀNG MINH HỌA (DEMO APPLICATION)")
    add_p(
        "Toàn bộ phương pháp đề xuất được tích hợp thành ứng dụng Web hoàn chỉnh BurnScan Clinical System (backend FastAPI trong frontend/app.py, "
        "quản trị cơ sở dữ liệu SQLite qua SQLAlchemy trong src/database/db.py, bộ suy luận trung tâm src/vision/burn_analyzer.py, mô-đun tư vấn sơ cứu "
        "theo hướng dẫn Bộ Y tế QĐ 4242/QĐ-BYT trong src/rag/simple_advisor.py và xuất bệnh án PDF trong src/utils/report_generator.py). "
        "Quy trình vận hành thực tế gồm 4 bước:"
    )
    add_bullet("Bước 1 – Tải ảnh hoặc thu nhận trực tiếp qua Webcam: ", "Hỗ trợ tải tệp ảnh tĩnh hoặc chụp trực tiếp qua luồng WebRTC camera.")
    add_bullet(
        "Bước 2 – Nhập thông số bệnh nhân & Chọn chế độ hiệu chuẩn diện tích: ",
        "Nhập tuổi, cân nặng, chiều cao, số giờ từ lúc bị bỏng; chọn phân vùng giải phẫu (Bàn tay 1%, Cẳng tay 4%, Đầu-Mặt-Cổ, Thân trước/sau, Đùi, Cẳng chân...) "
        "và tỷ lệ khung vùng chụp, hoặc kéo thước hiệu chuẩn vật lý nếu có vật chuẩn trong ảnh.",
    )
    add_bullet(
        "Bước 3 – Suy luận Bất định Kép & Trực quan hóa đa lớp: ",
        "Hiển thị thanh trượt đối chiếu ảnh gốc – mặt nạ vết bỏng, đường viền 3 lớp (viền xanh lam: vùng da bộ phận đã tách nền; viền vàng: ranh giới vết bỏng; "
        "khung xanh lá: vùng ROI), bản đồ nhiệt bất định biên từng pixel và bản đồ giải thích Grad-CAM.",
    )
    add_bullet(
        "Bước 4 – Khuyến nghị hồi sức dịch truyền & Xuất báo cáo PDF: ",
        "Tính toán tự động khoảng [TBSA_low, TBSA_high], khoảng thể tích Ringer Lactate 24 giờ theo Parkland kèm đầy đủ cảnh báo an toàn "
        "(cảnh báo đỏ ABSTAIN chuyển bác sĩ khi u > tau, cảnh báo ranh giới 10% TBSA, khóa chia liều dồn ca đến muộn >= 8 giờ, lưu ý nhi khoa Holliday-Segar), "
        "lưu lịch sử ca khám vào SQLite và xuất phiếu báo cáo PDF.",
    )
    add_figure_if_exists("outputs/figures/prediction_result.png", "Minh họa kết quả suy luận tích hợp hai giai đoạn và giải thích trực quan trên ảnh kiểm thử.")

    # ==========================================================================
    # CHƯƠNG 9: KẾT LUẬN & HƯỚNG PHÁT TRIỂN
    # ==========================================================================
    add_h1("9. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN (CONCLUSION AND FUTURE WORK)")
    add_h2("9.1. Kết luận")
    add_p(
        "Đồ án đã hoàn thành việc thiết kế, huấn luyện, kiểm định thống kê và triển khai ứng dụng cho Hệ thống Phân tích Vết bỏng Da Hai Giai đoạn "
        "Nhận thức Độ bất định Kép và Chuẩn hóa Giải phẫu Lâm sàng. Các đóng góp thực chất bao gồm: (1) Quy trình chuyển đổi nhãn yếu MobileSAM giảm "
        "độ phình diện tích của khung YOLO từ 19.93% xuống 16.45%, kết hợp thuật toán tách nền da bộ phận (YCrCb + HSV + Peri-lesional Ring) và Luật số 9 / "
        "Lund-Browder cho công thức Parkland; (2) Định lượng độ bất định không gian từ 5-Fold U-Net + 4x TTA (63.80% Dice) có tương quan hạng mạnh với "
        "sai số diện tích thực tế (Spearman rho = 0.5190, p = 2.760e-14); (3) Thiết kế hàm mất mát Asymmetric Class-Balanced R-EDL kết hợp hợp nhất 5 Fold "
        "đạt 80.21% Accuracy và ECE = 3.89%, vượt 5-Fold Weighted CE cả về độ chính xác (+3.74%), hiệu chuẩn xác suất (giảm 3 lần ECE), phân luồng an toàn "
        "(83.65% Accuracy ở 85% Coverage) lẫn tỷ lệ chặn ảnh lạ ngoài miền (+16.31%)."
    )

    add_h2("9.2. Hạn chế và Hướng phát triển")
    add_p(
        "Ba hạn chế khách quan của nghiên cứu hiện tại gồm: (1) Mặt nạ phân đoạn tham chiếu trên tập kiểm thử là nhãn sinh bán tự động từ MobileSAM "
        "dựa trên khung YOLO, chưa có bộ nhãn vẽ tay từng pixel độc lập bởi hội đồng bác sĩ chuyên khoa bỏng và dữ liệu gốc thiếu mã patient_id; "
        "(2) Tỷ lệ chặn ảnh da liễu OOD đạt 44.57% do quá trình huấn luyện chỉ tiếp xúc với 3 lớp bỏng, chưa tích hợp mẫu âm tính ngoài miền (Outlier Exposure); "
        "(3) Chưa triển khai thử nghiệm đối chứng lâm sàng trực tiếp cùng bác sĩ (Clinical Reader Study)."
    )
    add_p(
        "Trong giai đoạn tiếp theo, đề tài định hướng: (i) chuẩn hóa sắc độ vết bỏng tương đối so với vành đai da lành của chính bệnh nhân trong không gian "
        "màu sinh lý học CIELAB (Delta L*, Delta a*, Delta b*) và đánh giá tính công bằng theo góc tông màu da ITA°; (ii) bổ sung kỹ thuật Outlier Exposure "
        "vào hàm mất mát R-EDL để nâng tỷ lệ từ chối ảnh bệnh da liễu không phải bỏng lên trên 85%; và (iii) liên kết đặc trưng đa phương thức giữa mặt nạ "
        "phân đoạn với mô hình nền tảng y sinh (BioMedCLIP tinh chỉnh bằng LoRA)."
    )

    # ==========================================================================
    # TÀI LIỆU THAM KHẢO
    # ==========================================================================
    add_h1("TÀI LIỆU THAM KHẢO (REFERENCES)")
    refs: List[str] = [
        "[1] British Journal of Surgery, \"Artificial Intelligence in Burn and Wound Care: Image Analysis, Prediction, and Clinical Integration\", British Journal of Surgery, 2024, DOI: 10.1093/bjs/znae216.",
        "[2] M. Sensoy, L. Kaplan, and M. Kandemir, \"Evidential Deep Learning to Quantify Classification Uncertainty\", in Advances in Neural Information Processing Systems (NeurIPS), 2018, arXiv: 1806.01768.",
        "[3] W. Fu, Y. Chen, Y. Liu, and X. Yue, \"D-EDL: Differential Evidential Deep Learning for Robust Medical Out-of-Distribution Detection\", Medical Image Analysis, vol. 109, p. 103888, 2026, DOI: 10.1016/j.media.2025.103888.",
        "[4] M. K. Hasan, M. A. Ahamad, C. H. Yap, and G. Yang, \"A survey, review, and future trends of skin lesion segmentation and classification\", Computers in Biology and Medicine, vol. 155, p. 106624, 2023, DOI: 10.1016/j.compbiomed.2023.106624.",
        "[5] F. Isensee, P. F. Jaeger, S. A. A. Kohl, J. Petersen, and K. H. Maier-Hein, \"nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation\", Nature Methods, vol. 18, pp. 203–211, 2021, DOI: 10.1038/s41592-020-01008-z.",
        "[6] Z. Han, C. Zhang, H. Fu, and J. T. Zhou, \"Trusted Multi-View Classification\", in International Conference on Learning Representations (ICLR), 2021, arXiv: 2102.02051.",
        "[7] D. Deng, G. Chen, Y. Yu, F. Liu, and P.-A. Heng, \"Uncertainty Estimation by Fisher Information-based Evidential Deep Learning\", in International Conference on Machine Learning (ICML), 2023, arXiv: 2303.02045.",
        "[8] M. Chen, J. Gao, and C. Xu, \"R-EDL: Relaxing Nonessential Settings of Evidential Deep Learning\", in International Conference on Learning Representations (ICLR Spotlight), 2024, arXiv: 2410.00393.",
        "[9] T. Kirscher, M. Bujotzek, Y. Kirchhoff, M. Rokuss, F. Isensee, K.-C. Kahl, B. Kovacs, and K. Maier-Hein, \"Lost in the Folds: When Cross-Validation Is Not a Deep Ensemble for Uncertainty Estimation\", in MICCAI, arXiv: 2605.18329.",
        "[10] C. W. Chang, F. Lai, M. Christian, Y. C. Chen, C. H. Hsu, et al., \"Deep Learning–Assisted Burn Wound Diagnosis: Diagnostic Model Development Study\", JMIR Medical Informatics, vol. 9, no. 12, p. e22798, 2021, DOI: 10.2196/22798 (PMCID: PMC8686480).",
    ]
    for ref_item in refs:
        p_r = doc.add_paragraph()
        p_r.paragraph_format.left_indent = Cm(0.85)
        p_r.paragraph_format.first_line_indent = Cm(-0.85)
        p_r.paragraph_format.space_before = Pt(0)
        p_r.paragraph_format.space_after = Pt(4)
        p_r.paragraph_format.line_spacing = 1.25
        p_r.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        rr = p_r.add_run(ref_item)
        rr.font.name = "Times New Roman"
        rr.font.size = Pt(11.5)

    # ==========================================================================
    # PHỤ LỤC: ĐỐI CHIẾU 10 CÂU HỎI CHECKLIST MÔN HỌC CS406
    # ==========================================================================
    doc.add_page_break()
    add_h1("PHỤ LỤC: BẢNG TỰ ĐỐI CHIẾU CHECKLIST TRƯỚC KHI BÁO CÁO (MỤC 18 YÊU CẦU ĐỒ ÁN)")
    checklist_rows = [
        ("1. Bài toán của nhóm là gì?", "Phân đoạn vùng bỏng từng pixel, chuẩn hóa % TBSA giải phẫu cho công thức Parkland và phân loại 3 độ sâu bỏng nhận thức độ bất định kép (Chương 1, 4)."),
        ("2. Input và output cụ thể là gì?", "Input: Ảnh RGB + thông số bệnh nhân. Output: Mask bỏng, nhiệt đồ bất định biên, khoảng % TBSA, cấp độ bỏng, độ bất định u, trạng thái ACCEPT/ABSTAIN, phác đồ Parkland & Grad-CAM (Mục 1.1, Chương 8)."),
        ("3. Dataset đến từ đâu?", "Kaggle Skin Burn Dataset (1,225 ảnh hợp lệ, chuẩn hóa mask bằng MobileSAM) + Kiểm chứng ngoại viện BIP_US (94 ảnh) & ISIC OOD (120 ảnh) (Chương 3)."),
        ("4. Chia Train/Val/Test thế nào?", "Chia theo ảnh gốc trước khi cắt ROI; khóa cứng 187 ảnh Test độc lập (15.27%); 1,038 ảnh phát triển chia gốc 856/182 và chia Synchronized Stratified 5-Fold (~830/208 mỗi Fold) (Bảng 2)."),
        ("5. Nguy cơ Data Leakage?", "Đã chặn ở 3 lớp: chia ảnh gốc trước khi cắt ROI/augment, đồng bộ image_id giữa 2 giai đoạn ở mọi Fold, và hiệu chuẩn c3 / tau trên OOF & Validation. Ghi nhận rõ dữ liệu gốc thiếu patient_id (Mục 3.3)."),
        ("6. Baseline là gì?", "Phân đoạn: U-Net / Att U-Net (ResNet-34, ConvNeXt-Tiny) với Combo / Focal Tversky. Phân loại: ResNet-34 với Weighted CE (1-Model & 5-Fold Ensemble) (Bảng 4, 5)."),
        ("7. Metric sử dụng và tại sao?", "Dice/IoU (tránh ảo bởi nền 83.55%), Spearman rho; Accuracy, Macro F1 (cân bằng lớp), Recall Độ 3 (ca nặng), ECE (hiệu chuẩn), Mann-Whitney p-value & AUROC/AURC (Chương 5)."),
        ("8. Cải thiện bao nhiêu so với baseline?", "MobileSAM giảm phình diện tích từ 19.93% về 16.45%; 5-Fold U-Net đạt 63.80% Dice; 5-Fold R-EDL đạt 80.21% Acc (+3.74%), ECE 3.89% (giảm 3 lần so với Weighted CE) và 83.65% Acc ở 85% Coverage (Bảng 4, 5)."),
        ("9. Khi nào thất bại và tại sao?", "37/187 ca sai (cổng R-EDL bắt giữ 48.6%); chủ yếu nhầm giữa độ kề nhau (Độ 1↔2: 62.2%, Độ 2↔3: 29.7%) do chuyển tiếp mô liên tục, sắc tố da/đèn vàng và lóa dịch tiết (Chương 7)."),
        ("10. Đưa dữ liệu mới thực tế vào hoạt động thế nào?", "Chặn 44.57% ảnh lạ ISIC/da lành (+16.31% hơn Weighted CE); khi ảnh mờ/thiếu sáng/nén JPEG hoặc lệch miền BIP_US tự động tăng u để lọc ca xấu, giữ Selective Acc 78.18%–88.30% (Mục 6.3, 6.4)."),
    ]
    build_styled_table(
        doc,
        headers=["Câu hỏi Checklist (Mục 18)", "Tóm tắt câu trả lời và vị trí minh chứng trong báo cáo"],
        rows=checklist_rows,
        col_widths_cm=[5.2, 10.8],
        left_align_cols=(0, 1),
    )

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    saved_path = output_path
    try:
        doc.save(saved_path)
    except PermissionError:
        base, ext = os.path.splitext(output_path)
        saved_path = f"{base}_Hoan_Chinh{ext}"
        doc.save(saved_path)
        print(f"⚠️ Tệp gốc đang mở trong Word nên đã lưu bản nâng cấp tại: {saved_path}")
    print(f"✅ Đã xuất thành công Báo cáo Khoa học Word tại: {saved_path} ({os.path.getsize(saved_path) / 1024:.1f} KB, {fig_counter[0]} hình nhúng)")
    return saved_path


if __name__ == "__main__":
    out_file = os.path.join(PROJECT_ROOT, "Bao_Cao_Khoa_Hoc_CS406.docx")
    create_scientific_report(out_file)
