"""
Script: tools/generate_report_charts.py
Mục đích: Xuất các biểu đồ chuẩn học thuật (300 DPI) phục vụ Báo cáo Khoa học Đồ án CS406:
  1. outputs/figures/chart_pipeline_architecture.png : Sơ đồ kiến trúc tổng thể Hệ thống Hai Giai đoạn Nhận thức Độ bất định Kép.
  2. outputs/figures/chart_seg_comparison.png        : Biểu đồ đối sánh Ablation & 5-Fold Giai đoạn 1 (Phân đoạn).
  3. outputs/figures/chart_cls_comparison.png        : Biểu đồ đối sánh 5-Fold Giai đoạn 2 (Phân loại & Hiệu chuẩn ECE).
"""

import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# Ưu tiên font hỗ trợ đầy đủ dấu tiếng Việt sắc nét trên Windows & Linux
plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _draw_card(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    header_text: str,
    body_lines: list,
    header_bg: str,
    body_bg: str,
    border_color: str,
    header_fg: str = "#FFFFFF",
    body_fg: str = "#0F172A",
    header_h: float = 3.6,
    fontsize_header: float = 9.6,
    fontsize_body: float = 8.6,
):
    """Vẽ một khối mô-đun kiểu thẻ học thuật (Card với thanh tiêu đề + thân nội dung)."""
    # Khung thân chính
    card = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=1.1",
        facecolor=body_bg,
        edgecolor=border_color,
        linewidth=1.6,
        zorder=3,
    )
    ax.add_patch(card)

    # Thanh tiêu đề phía trên
    hdr_y = y + h - header_h
    hdr = FancyBboxPatch(
        (x, hdr_y),
        w,
        header_h,
        boxstyle="round,pad=0.0,rounding_size=1.0",
        facecolor=header_bg,
        edgecolor=border_color,
        linewidth=1.4,
        zorder=4,
    )
    ax.add_patch(hdr)

    ax.text(
        x + w / 2.0,
        hdr_y + header_h / 2.0,
        header_text,
        ha="center",
        va="center",
        fontsize=fontsize_header,
        fontweight="bold",
        color=header_fg,
        zorder=5,
    )

    body_lines_clean = []
    divider_fracs = []
    non_div_lines = [ln for ln in body_lines if ln != "---"]
    total_lines = len(body_lines)
    for idx, ln in enumerate(body_lines):
        if ln == "---":
            body_lines_clean.append("")
            # Vị trí tương đối từ trên xuống trong vùng body
            frac_from_top = (idx + 0.5) / max(total_lines, 1)
            divider_fracs.append(frac_from_top)
        else:
            body_lines_clean.append(ln)

    body_h = h - header_h
    body_text = "\n".join(body_lines_clean)
    ax.text(
        x + w / 2.0,
        y + body_h / 2.0,
        body_text,
        ha="center",
        va="center",
        fontsize=fontsize_body,
        color=body_fg,
        linespacing=1.34,
        zorder=5,
    )

    for frac in divider_fracs:
        line_y = (y + body_h) - frac * body_h
        ax.plot(
            [x + 1.4, x + w - 1.4],
            [line_y, line_y],
            color="#CBD5E1",
            linewidth=0.9,
            linestyle="-",
            zorder=4,
        )


def _draw_arrow(
    ax,
    p1: tuple,
    p2: tuple,
    color: str = "#1E293B",
    lw: float = 1.8,
    ls: str = "-",
    rad: float = 0.0,
    label: str = "",
    label_pos: tuple = None,
    label_color: str = "#1E3A8A",
):
    arr = FancyArrowPatch(
        posA=p1,
        posB=p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=6.5,head_width=4.2",
        linewidth=lw,
        linestyle=ls,
        color=color,
        zorder=6,
    )
    ax.add_patch(arr)
    if label:
        lx, ly = label_pos if label_pos is not None else ((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0 + 1.2)
        ax.text(
            lx,
            ly,
            label,
            ha="center",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color=label_color,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.8),
            zorder=7,
        )


def plot_pipeline_architecture():
    """
    Vẽ sơ đồ kiến trúc tổng thể Hệ thống Phân tích Vết bỏng Hai Giai đoạn Nhận thức Độ bất định Kép:
      - Khối A (Trên): Tiền xử lý Dữ liệu & Chuyển đổi Nhãn yếu Ngoại tuyến (Offline Data Curation).
      - Khối B (Giữa): Luồng Suy luận Thị giác Hai Giai đoạn & Độ bất định Kép (Stage 1 -> Dual Bridge -> Stage 2).
      - Khối C (Dưới): Tầng Giải thích AI (Grad-CAM), Phân luồng Lâm sàng (Selective Triage) & Phác đồ Parkland An toàn.
    """
    fig, ax = plt.subplots(figsize=(15.5, 9.6), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 64)
    ax.axis("off")

    # ==========================================================================
    # PHẦN NỀN PHÂN VÙNG HỆ THỐNG (CONTAINERS)
    # ==========================================================================
    # Container 1: Offline Weakly-Supervised Curation (y: 50.5 -> 62.5)
    bg_offline = FancyBboxPatch(
        (1.5, 50.8),
        97.0,
        11.5,
        boxstyle="round,pad=0.0,rounding_size=1.4",
        facecolor="#F8FAFC",
        edgecolor="#94A3B8",
        linestyle="--",
        linewidth=1.3,
        zorder=1,
    )
    ax.add_patch(bg_offline)
    ax.text(
        3.0,
        60.9,
        "A. QUY TRÌNH CHUẨN HÓA DỮ LIỆU & SINH MẶT NẠ TỪ NHÃN YẾU (OFFLINE TRAINING DATA CURATION — 1,225 ẢNH)",
        ha="left",
        va="center",
        fontsize=9.3,
        fontweight="bold",
        color="#334155",
        zorder=2,
    )

    # Container 2: Online Dual-Uncertainty Inference Pipeline (y: 1.5 -> 48.8)
    bg_online = FancyBboxPatch(
        (1.5, 1.5),
        97.0,
        47.3,
        boxstyle="round,pad=0.0,rounding_size=1.5",
        facecolor="#F1F5F9",
        edgecolor="#475569",
        linewidth=1.5,
        zorder=1,
    )
    ax.add_patch(bg_online)
    ax.text(
        3.0,
        47.1,
        "B. LUỒNG SUY LUẬN LÂM SÀNG HAI GIAI ĐOẠN NHẬN THỨC ĐỘ BẤT ĐỊNH KÉP",
        ha="left",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color="#0F172A",
        zorder=2,
    )

    # ==========================================================================
    # HÀNG A: OFFLINE DATA CURATION (3 CARDS)
    # ==========================================================================
    _draw_card(
        ax, 3.2, 51.8, 27.0, 7.6,
        header_text="A1. Dữ liệu Gốc & Nhãn YOLO",
        body_lines=[
            "• 1,225 ảnh RGB bỏng (Độ 1 / Độ 2 / Độ 3)",
            "• Khung chữ nhật thô phình diện tích (19.93%)",
        ],
        header_bg="#475569", body_bg="#FFFFFF", border_color="#64748B", header_h=2.7,
        fontsize_header=8.9, fontsize_body=8.2,
    )
    _draw_card(
        ax, 36.2, 51.8, 28.5, 7.6,
        header_text="A2. Sinh Mask bằng MobileSAM",
        body_lines=[
            "• Box Prompt (imgsz=512) + Logical OR đa ổ",
            "• Giảm phình diện tích về 16.45% (Prec 94.09%)",
        ],
        header_bg="#0369A1", body_bg="#F0F9FF", border_color="#0284C7", header_h=2.7,
        fontsize_header=8.9, fontsize_body=8.2,
    )
    _draw_card(
        ax, 70.5, 51.8, 26.2, 7.6,
        header_text="A3. Chia Tập Chống Data Leakage",
        body_lines=[
            "• Khóa cứng 187 ảnh Test độc lập từ đầu",
            "• Synchronized Stratified 5-Fold (1,038 ảnh)",
        ],
        header_bg="#0F766E", body_bg="#F0FDFA", border_color="#0D9488", header_h=2.7,
        fontsize_header=8.9, fontsize_body=8.2,
    )
    _draw_arrow(ax, (30.4, 55.6), (36.0, 55.6), color="#334155")
    _draw_arrow(ax, (64.9, 55.6), (70.3, 55.6), color="#334155")

    # ==========================================================================
    # HÀNG B1 (TRÊN): ĐẦU VÀO -> GIAI ĐOẠN 1 -> HẬU XỬ LÝ KÉP -> GIAI ĐOẠN 2
    # ==========================================================================
    # Khối 1: Đầu vào & Tiền xử lý
    _draw_card(
        ax, 3.0, 26.2, 18.0, 18.8,
        header_text="1. Đầu vào & Tiền xử lý",
        body_lines=[
            "Ảnh RGB vết bỏng",
            "(Upload / WebRTC Camera)",
            "---",
            "Thông số bệnh nhân:",
            "• Tuổi, Cân nặng, Chiều cao",
            "• Vùng giải phẫu, Giờ bỏng",
            "---",
            "Chuẩn hóa ImageNet",
            "(Augment đồng bộ khi Train)",
        ],
        header_bg="#334155", body_bg="#FFFFFF", border_color="#475569", header_h=3.4,
        fontsize_header=9.1, fontsize_body=8.0,
    )

    # Khối 2: Giai đoạn 1 (Phân đoạn & Bất định biên)
    _draw_card(
        ax, 24.2, 26.2, 23.0, 18.8,
        header_text="2. Giai đoạn 1: Phân đoạn 5-Fold",
        body_lines=[
            "5 × U-Net (ResNet-34 ImageNet)",
            "Hàm mất mát: ComboLoss (BCE+Dice)",
            "Suy luận: Self-Ensemble + 4x TTA",
            "---",
            "Đầu ra Kép Giai đoạn 1:",
            "(a) Mặt nạ nhị phân P_tb(x,y) > 0.5",
            "(b) Bản đồ Bất định Không gian Biên:",
            "    Entropy H(P_tb), BALD MI & σ(x,y)",
            "    [Dice: 63.80% | ρ = 0.5190]",
        ],
        header_bg="#1D4ED8", body_bg="#EFF6FF", border_color="#2563EB", header_h=3.4,
        fontsize_header=9.1, fontsize_body=8.0,
    )

    # Khối 3A (Trên): Làm sạch Hình thái & Trích xuất ROI (nối thẳng sang GĐ2)
    _draw_card(
        ax, 50.8, 36.2, 22.4, 8.8,
        header_text="3A. Lọc Hình thái & Trích xuất ROI",
        body_lines=[
            "• Closing (5×5) & Xóa nhiễu < 50 px",
            "• Hộp bao vết bỏng + Đệm da lành 15%",
            "• Square Padding chuẩn hóa 224×224",
        ],
        header_bg="#B45309", body_bg="#FFFBEB", border_color="#D97706", header_h=2.8,
        fontsize_header=8.7, fontsize_body=7.9,
    )

    # Khối 3B (Dưới): Chuẩn hóa Giải phẫu % TBSA (nối thẳng xuống Parkland không cắt thẻ)
    _draw_card(
        ax, 50.8, 26.2, 22.4, 8.8,
        header_text="3B. Chuẩn hóa Giải phẫu % TBSA",
        body_lines=[
            "• Tách da bộ phận: YCrCb+HSV+Ring",
            "• Wallace 9s / Bàn tay 1% / Lund-Browder",
            "• Xuất khoảng [TBSA_low, TBSA_high]",
        ],
        header_bg="#047857", body_bg="#ECFDF5", border_color="#059669", header_h=2.8,
        fontsize_header=8.7, fontsize_body=7.9,
    )

    # Khối 4: Giai đoạn 2 (Phân loại R-EDL & Bất định nhận thức)
    _draw_card(
        ax, 76.6, 26.2, 20.4, 18.8,
        header_text="4. Giai đoạn 2: 5-Fold R-EDL",
        body_lines=[
            "5 × ResNet-34 (ROI 224×224)",
            "Log-Evidence: e_k = exp(clamp(z_k))",
            "Asymmetric Class-Balanced KL",
            "Evidential Fusion + OOF Bayes (c3)",
            "---",
            "Đầu ra Kép Giai đoạn 2:",
            "(a) Độ sâu: Độ 1 / Độ 2 / Độ 3",
            "(b) Bất định nhận thức: u = 3 / S",
            "[Acc: 80.21% | ECE: 3.89%]",
        ],
        header_bg="#9D174D", body_bg="#FDF2F8", border_color="#DB2777", header_h=3.4,
        fontsize_header=9.1, fontsize_body=8.0,
    )

    # ==========================================================================
    # HÀNG B2 (DƯỚI): TẦNG GIẢI THÍCH XAI, CỔNG TRIAGE & PHÁC ĐỒ PARKLAND AN TOÀN
    # ==========================================================================
    # Khối 5: Phác đồ Bù dịch Parkland & Guardrails An toàn
    _draw_card(
        ax, 3.0, 3.5, 34.5, 17.5,
        header_text="5. Phác đồ Hồi sức Dịch truyền Parkland & Chốt chặn An toàn",
        body_lines=[
            "Công thức Parkland 24h: V = 4 ml × W_kg × [% TBSA_low, % TBSA_high]",
            "(50% truyền trong 8h đầu tính từ lúc bỏng, 50% trong 16h tiếp theo)",
            "---",
            "• Chốt chặn 1: Chống chỉ định truyền tĩnh mạch nếu Độ 1 hoặc TBSA < 10%",
            "• Chốt chặn 2: Cảnh báo ranh giới sốc khi [TBSA_low, TBSA_high] cắt mốc 10%",
            "• Chốt chặn 3: Khóa chia liều dồn nếu nhập viện muộn ≥ 8h; lưu ý Holliday-Segar (<15t)",
        ],
        header_bg="#065F46", body_bg="#FFFFFF", border_color="#059669", header_h=3.3,
        fontsize_header=8.9, fontsize_body=7.85,
    )

    # Khối 6: Cổng Phân luồng Lâm sàng Có chọn lọc (Selective Triage Gate)
    _draw_card(
        ax, 40.8, 3.5, 30.2, 17.5,
        header_text="6. Cổng Phân luồng Lâm sàng (Selective Triage)",
        body_lines=[
            "Kiểm tra ngưỡng khóa cố định τ_85% = 0.1180:",
            "---",
            "• Nếu u ≤ τ (Ca rõ ràng — 85% Coverage):",
            "  → Chấp nhận tự động (Acc đạt 83.65%, Rec3 82.14%)",
            "• Nếu u > τ hoặc Conf < 60% (Ca mờ / Ảnh lạ OOD):",
            "  → Kích hoạt ABSTAIN: Chuyển Bác sĩ hội chẩn!",
            "  (Chặn 48.6% ca lỗi & 44.57% ảnh ngoài miền ISIC)",
        ],
        header_bg="#991B1B", body_bg="#FEF2F2", border_color="#DC2626", header_h=3.3,
        fontsize_header=8.9, fontsize_body=7.85,
    )

    # Khối 7: Giải thích AI (Grad-CAM) & Xuất Báo cáo Lâm sàng
    _draw_card(
        ax, 74.2, 3.5, 22.8, 17.5,
        header_text="7. Minh bạch XAI & Báo cáo PDF",
        body_lines=[
            "• Grad-CAM tại tầng layer4[-1]:",
            "  L = ReLU(∑ α_k · A^k) phủ nhiệt",
            "  giải thích vùng mô quyết định",
            "---",
            "• Tư vấn sơ cứu QĐ 4242/QĐ-BYT",
            "• Lưu hồ sơ ca bệnh (SQLite DB)",
            "• Xuất phiếu bệnh án PDF lâm sàng",
        ],
        header_bg="#3730A3", body_bg="#EEF2FF", border_color="#4F46E5", header_h=3.3,
        fontsize_header=8.9, fontsize_body=7.85,
    )

    # ==========================================================================
    # HỆ THỐNG MŨI TÊN KẾT NỐI LUỒNG (CLEAN ROUTING — KHÔNG CẮT CHỮ HAY KHUNG)
    # ==========================================================================
    # Huấn luyện từ Offline -> GĐ1 & GĐ2 (đi bên phải tiêu đề B để không đè chữ)
    _draw_arrow(
        ax, (54.5, 51.6), (46.2, 45.2),
        color="#0284C7", lw=1.35, ls="--", rad=-0.05,
        label="Huấn luyện 5-Fold", label_pos=(56.5, 49.4), label_color="#0369A1",
    )
    _draw_arrow(
        ax, (83.6, 51.6), (86.5, 45.2),
        color="#0D9488", lw=1.35, ls="--",
        label="Đồng bộ Fold", label_pos=(89.2, 49.4), label_color="#0F766E",
    )

    # Luồng ngang chính Hàng B1
    _draw_arrow(ax, (21.2, 35.6), (24.0, 35.6), color="#1E293B", lw=2.0)
    # GĐ1 -> 3A (trên: ROI) và 3B (dưới: TBSA)
    _draw_arrow(ax, (47.4, 39.8), (50.6, 40.5), color="#B45309", lw=1.9)
    _draw_arrow(ax, (47.4, 31.4), (50.6, 30.6), color="#047857", lw=1.9)
    # 3A (ROI 224x224) -> GĐ2 (nối ngang trực tiếp không cắt góc)
    _draw_arrow(ax, (73.4, 40.5), (76.4, 40.5), color="#B45309", lw=2.1)

    # Luồng dọc từ Hàng B1 xuống Hàng B2 (đi gọn trong hành lang y: 21.2 -> 26.0)
    # 1) Thông số BN (Khối 1) -> Parkland (Khối 5)
    _draw_arrow(
        ax, (12.0, 26.0), (12.0, 21.2),
        color="#475569", lw=1.7,
        label="Tuổi, Cân nặng, Giờ bỏng", label_pos=(12.5, 23.6), label_color="#334155",
    )

    # 2) Khoảng % TBSA (Khối 3B dưới) -> Parkland (Khối 5) (đi thẳng qua hành lang trống!)
    _draw_arrow(
        ax, (56.0, 26.0), (29.5, 21.2),
        color="#047857", lw=1.9, rad=-0.06,
        label="[TBSA_low, TBSA_high]", label_pos=(42.5, 23.6), label_color="#065F46",
    )

    # 3) GĐ2 (u, p_hat) -> Cổng Triage (Khối 6)
    _draw_arrow(
        ax, (81.5, 26.0), (61.5, 21.2),
        color="#991B1B", lw=1.9, rad=-0.06,
        label="Độ sâu & Bất định u", label_pos=(71.0, 23.6), label_color="#991B1B",
    )

    # 4) Cổng Triage (Khối 6) -> Parkland (Khối 5): Chấp nhận / Khóa phác đồ
    _draw_arrow(ax, (40.6, 12.2), (37.7, 12.2), color="#DC2626", lw=1.8)

    # 5) GĐ2 -> Grad-CAM & Báo cáo PDF (Khối 7)
    _draw_arrow(
        ax, (89.5, 26.0), (87.5, 21.2),
        color="#3730A3", lw=1.9,
        label="Feature Maps layer4", label_pos=(91.2, 23.6), label_color="#3730A3",
    )

    # 6) Cổng Triage -> Báo cáo PDF
    _draw_arrow(ax, (71.2, 12.2), (74.0, 12.2), color="#3730A3", lw=1.8)

    plt.tight_layout(pad=0.5)
    save_path = os.path.join(OUT_DIR, "chart_pipeline_architecture.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"✅ Đã lưu sơ đồ kiến trúc mới: {save_path}")


def plot_seg_comparison():
    """Biểu đồ đối sánh Ablation & 5-Fold Giai đoạn 1 (Phân đoạn trên 187 ảnh Test độc lập)."""
    models = [
        "U-Net (ResNet-34)\n+ Focal Tversky\n(1-Model)",
        "Att U-Net (scSE)\n+ ComboLoss\n(1-Model)",
        "U-Net (ResNet-34)\n+ ComboLoss\n(1-Model Chọn)",
        "5-Fold U-Net\n+ ComboLoss\n(Self-Ensemble)",
    ]
    std_dice = [60.68, 62.11, 63.02, 63.50]
    tta_dice = [59.78, 63.14, 63.61, 63.80]
    tta_iou = [42.63, 46.14, 46.64, 46.84]

    x = np.arange(len(models))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10.2, 5.2), dpi=300)
    ax.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    rects1 = ax.bar(x - width, std_dice, width, label="Test Dice (Standard)", color="#3B82F6", edgecolor="#1E3A8A", lw=0.9, zorder=3)
    rects2 = ax.bar(x, tta_dice, width, label="Test Dice (+4x Flip TTA)", color="#1D4ED8", edgecolor="#1E3A8A", lw=0.9, zorder=3)
    rects3 = ax.bar(x + width, tta_iou, width, label="Test IoU (+4x Flip TTA)", color="#059669", edgecolor="#064E3B", lw=0.9, zorder=3)

    ax.set_ylabel("Hiệu năng trên 187 ảnh Test (%)", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9.8, fontweight="bold")
    ax.set_ylim(35, 72)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=9.5)

    for rects in (rects1, rects2, rects3):
        for r in rects:
            h = r.get_height()
            ax.annotate(
                f"{h:.2f}%",
                xy=(r.get_x() + r.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
            )

    plt.tight_layout()
    save_path = os.path.join(OUT_DIR, "chart_seg_comparison.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"✅ Đã lưu biểu đồ Phân đoạn: {save_path}")


def plot_cls_comparison():
    """Biểu đồ đối sánh 5-Fold Giai đoạn 2 (Weighted CE vs Asymmetric R-EDL & Selective Triage)."""
    models = [
        "5-Fold Weighted CE\nEnsemble\n(100% Cov)",
        "5-Fold R-EDL\nEnsemble (c3=1.0)\n(100% Cov)",
        "5-Fold R-EDL\n+ OOF Bayes (c3=1.95)\n(100% Cov)",
        "5-Fold R-EDL\nSelective Triage\n(85% Cov, u ≤ τ)",
    ]
    acc = [76.47, 80.21, 79.68, 83.65]
    macro_f1 = [75.91, 79.82, 79.05, 83.40]
    rec_deg3 = [73.53, 76.47, 79.41, 82.14]
    ece = [11.78, 3.89, 3.89, 3.89]

    x = np.arange(len(models))
    width = 0.20

    fig, ax = plt.subplots(figsize=(10.6, 5.4), dpi=300)
    ax.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    r1 = ax.bar(x - 1.5 * width, acc, width, label="Accuracy (%)", color="#1D4ED8", edgecolor="#1E3A8A", lw=0.8, zorder=3)
    r2 = ax.bar(x - 0.5 * width, macro_f1, width, label="Macro F1 (%)", color="#7C3AED", edgecolor="#4C1D95", lw=0.8, zorder=3)
    r3 = ax.bar(x + 0.5 * width, rec_deg3, width, label="Recall Độ 3 (%)", color="#DC2626", edgecolor="#7F1D1D", lw=0.8, zorder=3)
    r4 = ax.bar(x + 1.5 * width, ece, width, label="Sai số hiệu chuẩn ECE ↓ (%)", color="#F59E0B", edgecolor="#78350F", lw=0.8, zorder=3)

    ax.set_ylabel("Tỷ lệ phần trăm (%)", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 96)
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.95, fontsize=9.2)

    for rects in (r1, r2, r3, r4):
        for r in rects:
            h = r.get_height()
            ax.annotate(
                f"{h:.2f}%",
                xy=(r.get_x() + r.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.9,
                fontweight="bold",
            )

    plt.tight_layout()
    save_path = os.path.join(OUT_DIR, "chart_cls_comparison.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"✅ Đã lưu biểu đồ Phân loại: {save_path}")


if __name__ == "__main__":
    plot_pipeline_architecture()
    plot_seg_comparison()
    plot_cls_comparison()
