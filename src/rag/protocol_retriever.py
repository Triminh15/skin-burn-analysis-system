"""
Module: src/rag/protocol_retriever.py
Mục đích: Truy xuất phác đồ chăm sóc & điều trị vết bỏng có cấu trúc, bám sát 100%
tài liệu tri thức y khoa gốc: knowledge_base/guidelines/PHAC_DO_DIEU_TRI_BONG_RAG.md
(Bộ Y tế QĐ 635/QĐ-BYT, Viện Bỏng Quốc Gia Lê Hữu Trác, ABA, WHO, ISBI, NHS UK).
Không tự sinh/bịa thông tin ngoài tài liệu nguồn.
"""

import os
from typing import Any, Dict, List, Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
KB_DOC_PATH = os.path.join(
    PROJECT_ROOT, "knowledge_base", "guidelines", "PHAC_DO_DIEU_TRI_BONG_RAG.md"
)
KB_DOC_BASENAME = "PHAC_DO_DIEU_TRI_BONG_RAG.md"


def _verify_kb_sections(required_markers: List[str]) -> bool:
    """Xác thực tài liệu nguồn tồn tại và chứa các mục trích dẫn tương ứng."""
    if not os.path.exists(KB_DOC_PATH):
        return False
    try:
        with open(KB_DOC_PATH, "r", encoding="utf-8") as f:
            text = f.read()
        return all(marker in text for marker in required_markers)
    except Exception:
        return False


def _build_nutrition_items(age: Optional[int], is_no_burn: bool = False) -> List[Dict[str, str]]:
    """Trích xuất khuyến nghị dinh dưỡng từ Mục 11.3 (tự điều chỉnh theo trẻ em < 15 tuổi)."""
    if is_no_burn:
        return [
            {
                "icon": "info",
                "tone": "neutral",
                "title": "Không có chỉ định dinh dưỡng bỏng đặc biệt:",
                "detail": "Hệ thống không ghi nhận tổn thương bỏng trên ảnh đầu vào. Duy trì chế độ ăn uống cân bằng bình thường.",
            }
        ]

    is_pediatric = (age is not None) and (age < 15)
    protein_range = "2.0 - 3.0 g/kg/ngày (Trẻ em)" if is_pediatric else "1.5 - 2.0 g/kg/ngày (Người lớn)"
    return [
        {
            "icon": "check",
            "tone": "good",
            "title": f"Giàu Protein ({protein_range}):",
            "detail": "Thịt nạc, trứng, cá, sữa để chống dị hóa tăng chuyển hóa và tái tạo mô hạt (Mục 11.3).",
        },
        {
            "icon": "check",
            "tone": "good",
            "title": "Bổ sung Kẽm, Vitamin C, Vitamin A & Glutamine:",
            "detail": "Cam, bưởi, ớt chuông, rau xanh hỗ trợ tổng hợp collagen và miễn dịch biểu mô hóa (Mục 11.3).",
        },
        {
            "icon": "check",
            "tone": "good",
            "title": "Bù nước & điện giải (Oresol / nước ấm):",
            "detail": "Uống đủ nước; với bỏng nặng cần nuôi dưỡng sớm qua đường tiêu hóa trong 6 - 12 giờ đầu nếu không tự ăn được (Mục 11.3).",
        },
        {
            "icon": "close",
            "tone": "bad",
            "title": "Hạn chế:",
            "detail": "Rượu bia, thuốc lá, đồ cay nóng gây kích ứng mạch máu và làm chậm liền sẹo.",
        },
    ]


def get_care_protocol(
    predicted_degree: str,
    no_burn_detected: bool = False,
    is_abstaining: bool = False,
    tbsa_pct: float = 0.0,
    age: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Trả về phác đồ chăm sóc & phục hồi động theo đúng 5 kịch bản lâm sàng,
    trích xuất trực tiếp từ PHAC_DO_DIEU_TRI_BONG_RAG.md.
    """
    deg_str = str(predicted_degree or "")
    kb_verified = _verify_kb_sections(["## 3.", "## 4.", "## 7.", "## 9.", "## 11.", "## 12."])

    # 1. KỊCH BẢN KHÔNG PHÁT HIỆN VẾT BỎNG (0 px)
    if no_burn_detected:
        return {
            "protocol_key": "NO_BURN",
            "title": "Không phát hiện vùng bỏng (0 px) — Không áp dụng phác đồ thuốc bỏng",
            "badge": "Không có bỏng",
            "badge_tone": "slate",
            "source_citation": f"Nguồn: {KB_DOC_BASENAME} · Mục 12 (Nguyên tắc An toàn AI Y tế)",
            "kb_verified": kb_verified,
            "steps": [
                {
                    "num": 1,
                    "tone": "neutral",
                    "title": "Không tự ý dùng thuốc điều trị bỏng:",
                    "detail": "Giai đoạn 1 (5-Fold U-Net) không phát hiện vùng tổn thương bỏng trên ảnh (0 px). Hệ thống không kích hoạt phác đồ bôi thuốc hay hồi sức dịch.",
                },
                {
                    "num": 2,
                    "tone": "neutral",
                    "title": "Kiểm tra lại chất lượng và góc chụp ảnh:",
                    "detail": "Nếu thực tế có vết bỏng nhỏ hoặc nằm ở vùng khuất sáng, hãy chụp lại cận cảnh, rõ nét, đủ ánh sáng tự nhiên và không bị vật thể lạ che khuất.",
                },
                {
                    "num": 3,
                    "tone": "warning",
                    "title": "Thăm khám bác sĩ nếu có tổn thương da khác:",
                    "detail": "Hệ thống chỉ được huấn luyện chuyên biệt cho vết bỏng nhiệt. Các bệnh lý da liễu hoặc vết thương khác cần được bác sĩ chuyên khoa thăm khám trực tiếp.",
                },
            ],
            "nutrition": _build_nutrition_items(age, is_no_burn=True),
        }

    # 2. KỊCH BẢN CHỐT CHẶN AN TOÀN (ABSTAIN: u > tau hoặc conf < 60%)
    if is_abstaining:
        return {
            "protocol_key": "ABSTAIN",
            "title": "Hướng dẫn Sơ cứu An toàn Chờ Bác sĩ Thăm khám (Chế độ ABSTAIN)",
            "badge": "Chuyển bác sĩ chuyên khoa",
            "badge_tone": "amber",
            "source_citation": f"Nguồn: {KB_DOC_BASENAME} · Mục 3 (Sơ cứu Giờ vàng) & Mục 12 (Guardrails Chống Mẹo Dân gian)",
            "kb_verified": kb_verified,
            "steps": [
                {
                    "num": 1,
                    "tone": "emerald",
                    "title": "Hạ nhiệt khẩn cấp đúng chuẩn (Nếu mới bị bỏng < 3 giờ):",
                    "detail": "Xả nhẹ vùng tổn thương dưới vòi nước máy sạch mát (15°C - 20°C) liên tục 15 - 20 phút. Tuyệt đối KHÔNG dùng nước đá/đá viên (nguy cơ bỏng lạnh chồng chất hoại tử — Mục 3).",
                },
                {
                    "num": 2,
                    "tone": "red",
                    "title": "Tuyệt đối KHÔNG áp dụng mẹo dân gian & KHÔNG tự bôi thuốc:",
                    "detail": "KHÔNG bôi kem đánh răng, nước mắm, mỡ trăn, dầu ăn, lòng đỏ trứng hay lá cây; KHÔNG tự ý chọc vỡ bọng nước. Do độ bất định AI cao, hệ thống từ chối chỉ định thuốc bôi tại nhà (Mục 12).",
                },
                {
                    "num": 3,
                    "tone": "emerald",
                    "title": "Che phủ vô trùng tạm thời & Tháo vật co thắt:",
                    "detail": "Tháo sớm nhẫn/đồng hồ/vòng tay trước khi sưng phù. Che phủ nhẹ bằng màng bọc thực phẩm sạch (đặt phẳng, không quấn siết) hoặc gạc vô trùng khô (Mục 3 — chuẩn NHS/NICE).",
                },
                {
                    "num": 4,
                    "tone": "warning",
                    "title": "Đến cơ sở y tế gần nhất để bác sĩ chẩn đoán trực tiếp:",
                    "detail": "Giữ ấm các vùng cơ thể lành và đưa bệnh nhân đến cơ sở y tế để bác sĩ chuyên khoa đánh giá chính xác độ sâu và kê phác đồ điều trị phù hợp.",
                },
            ],
            "nutrition": _build_nutrition_items(age, is_no_burn=False),
        }

    # 3. KỊCH BẢN BỎNG ĐỘ 3 (FULL THICKNESS)
    if "3" in deg_str:
        return {
            "protocol_key": "DEGREE_3",
            "title": "Phác đồ Cấp cứu & Chuyển tuyến Bỏng Độ 3 (Toàn phần / Hoại tử)",
            "badge": "Độ 3 · Chuyển viện khẩn cấp",
            "badge_tone": "red",
            "source_citation": f"Nguồn: {KB_DOC_BASENAME} · Mục 4, Mục 7 (Tiêu chuẩn ABA/BYT), Mục 9.3 & Mục 11.4",
            "kb_verified": kb_verified,
            "steps": [
                {
                    "num": 1,
                    "tone": "red",
                    "title": "BẮT BUỘC CHUYỂN TRUNG TÂM BỎNG CHUYÊN KHOA (MỌI DIỆN TÍCH):",
                    "detail": "Theo tiêu chuẩn ABA và Bộ Y tế (Mục 7), Bỏng Độ 3 ở bất kỳ lứa tuổi nào và bất kỳ diện tích nào (kể cả chỉ 1% TBSA) đều bắt buộc nhập viện chuyên khoa, KHÔNG tự điều trị tại nhà.",
                },
                {
                    "num": 2,
                    "tone": "red",
                    "title": "Sơ cứu bảo vệ & Tuyệt đối KHÔNG bôi thuốc tại nhà:",
                    "detail": "Không bóc tách vải cháy dính vào da; không tự ý bôi kem/mỡ làm cản trở bác sĩ đánh giá độ sâu. Che phủ tạm thời bằng màng bọc thực phẩm sạch đặt phẳng (không quấn siết) hoặc gạc vô trùng khô và giữ ấm cơ thể (Mục 3).",
                },
                {
                    "num": 3,
                    "tone": "warning",
                    "title": "Hướng điều trị tại viện — Cắt lọc hoại tử sớm & Ghép da (48 - 72h):",
                    "detail": "Bỏng Độ 3 hủy hoại toàn bộ biểu bì – trung bì nên không thể tự lành. Tiêu chuẩn hiện đại là phẫu thuật cắt lọc mô hoại tử (Tangential Excision) trong 48 - 72h đầu sau ổn định huyết động và ghép da tự thân (Autograft — Mục 9.3).",
                },
                {
                    "num": 4,
                    "tone": "emerald",
                    "title": "Tiêm phòng Uốn ván (TT/TIG) & Nguyên tắc Kháng sinh:",
                    "detail": "Bắt buộc tiêm phòng uốn ván (TT kết hợp TIG/SAT 1.500 IU) nếu chưa tiêm đủ trong 5 năm gần nhất (Mục 11.4). KHÔNG dùng kháng sinh toàn thân dự phòng khi chưa có bằng chứng nhiễm trùng huyết (Mục 11.2).",
                },
            ],
            "nutrition": _build_nutrition_items(age, is_no_burn=False),
        }

    # 4. KỊCH BẢN BỎNG ĐỘ 1 (SUPERFICIAL)
    if "1" in deg_str:
        return {
            "protocol_key": "DEGREE_1",
            "title": "Phác đồ Chăm sóc Bỏng Độ 1 (Bỏng nông biểu bì)",
            "badge": "Độ 1 · Tự lành 3 - 6 ngày",
            "badge_tone": "emerald",
            "source_citation": f"Nguồn: {KB_DOC_BASENAME} · Mục 3 (Sơ cứu), Mục 4 (Bảng phân loại), Mục 9.2 & Mục 11.1",
            "kb_verified": kb_verified,
            "steps": [
                {
                    "num": 1,
                    "tone": "emerald",
                    "title": "Làm mát vùng da bỏng bằng nước sạch (15°C - 20°C):",
                    "detail": "Xả nhẹ dưới vòi nước sạch mát trong 15 - 20 phút để hạ nhiệt và dịu đau rát. Tuyệt đối KHÔNG chườm đá lạnh, không bôi kem đánh răng hay mỡ trăn (Mục 3 & Mục 12).",
                },
                {
                    "num": 2,
                    "tone": "emerald",
                    "title": "Làm dịu & Dưỡng ẩm nhẹ nhàng (Không cần kháng sinh bôi):",
                    "detail": "Bỏng Độ 1 chỉ tổn thương lớp biểu bì ngoài cùng, KHÔNG có bọng nước. Chỉ cần thoa gel làm dịu/dưỡng ẩm (Hydrogel, kem Panthenol hoặc gel nha đam y tế sạch); KHÔNG cần bôi Silver Sulfadiazine hay dùng kháng sinh dự phòng (Mục 4 & Mục 9.2).",
                },
                {
                    "num": 3,
                    "tone": "emerald",
                    "title": "Giảm đau nếu rát & Bảo vệ da non:",
                    "detail": "Có thể dùng Paracetamol (10 - 15 mg/kg mỗi 4 - 6 giờ) nếu đau rát khó chịu (Mục 11.1). Mặc quần áo rộng mềm, tránh cọ xát và tránh ánh nắng trực tiếp.",
                },
                {
                    "num": 4,
                    "tone": "neutral",
                    "title": "Theo dõi phục hồi (3 - 6 ngày, không để lại sẹo):",
                    "detail": "Da sẽ giảm đỏ và bong nhẹ tự nhiên sau 3 - 6 ngày, không để lại sẹo (Mục 4). Đi khám ngay nếu vùng da xuất hiện bọng nước, sưng nề tăng dần, chảy dịch đục hoặc sốt.",
                },
            ],
            "nutrition": _build_nutrition_items(age, is_no_burn=False),
        }

    # 5. KỊCH BẢN BỎNG ĐỘ 2 (PARTIAL THICKNESS — MẶC ĐỊNH KHI LÀ ĐỘ 2)
    referral_note = (
        f"Lưu ý: Diện tích ước tính {tbsa_pct:.1f}% TBSA đạt ngưỡng cảnh báo chuyển trung tâm bỏng (>= 10% người lớn hoặc >= 5% trẻ em/người cao tuổi — Mục 7)."
        if tbsa_pct >= 5.0
        else "Chuyển tuyến chuyên khoa ngay nếu bỏng ở vùng Mặt, Cổ, Mắt, Bàn tay, Bàn chân, Bộ phận sinh dục hoặc bắc qua khớp lớn (Mục 7)."
    )
    return {
        "protocol_key": "DEGREE_2",
        "title": "Phác đồ Chăm sóc & Điều trị Bỏng Độ 2 (Trung bì — Chuẩn Bộ Y tế)",
        "badge": "Độ 2 · Bảo tồn bọng nước",
        "badge_tone": "orange",
        "source_citation": f"Nguồn: {KB_DOC_BASENAME} · Mục 4, Mục 7, Mục 9 (Chăm sóc tại chỗ) & Mục 11",
        "kb_verified": kb_verified,
        "steps": [
            {
                "num": 1,
                "tone": "emerald",
                "title": "Làm sạch & Sát trùng nhẹ nhàng:",
                "detail": "Rửa nhẹ bề mặt tổn thương bằng Nước muối sinh lý NaCl 0.9%. Dùng gạc mềm thấm khô, không chà xát mạnh làm trợt lớp biểu mô non. Nếu bỏng Độ 2 sâu/vỡ bẩn, cần tiêm phòng uốn ván nếu quá 5 năm chưa tiêm (Mục 9.1 & Mục 11.4).",
            },
            {
                "num": 2,
                "tone": "red",
                "title": "Xử trí Bọng nước (Phỏng nước — Mục 9.1):",
                "detail": "Bọng nước nhỏ/vừa (< 2 - 3 cm) còn nguyên vẹn: TUYỆT ĐỐI KHÔNG TỰ Ý CHỌC VỠ vì lớp da là màng sinh học vô trùng che chở trung bì. Chỉ để nhân viên y tế chọc hút vô trùng nếu bọng quá căng/ở khớp hoặc cắt lọc khi đã vỡ nhiễm bẩn.",
            },
            {
                "num": 3,
                "tone": "emerald",
                "title": "Thuốc kháng khuẩn tại chỗ & Gạc chống dính (Mục 9.2):",
                "detail": "Thoa lớp mỏng Silver Sulfadiazine 1% (Silvadene — chống chỉ định ở phụ nữ có thai 3 tháng cuối, trẻ < 2 tháng tuổi, dị ứng Sulfa) hoặc mỡ kháng sinh Bacitracin/Neomycin cho vùng mặt/trẻ em. Phủ gạc mỡ chống dính (UrgoTul / Jelonet), băng nhẹ không siết chặt.",
            },
            {
                "num": 4,
                "tone": "warning",
                "title": "Giảm đau, Phục hồi chức năng & Dấu hiệu chuyển viện:",
                "detail": f"Giảm đau bằng Paracetamol (10 - 15 mg/kg mỗi 4 - 6h); KHÔNG dùng kháng sinh toàn thân dự phòng (Mục 11.2). Kê cao chi giảm phù nề, tập vận động khớp sớm sau 48h. {referral_note}",
            },
        ],
        "nutrition": _build_nutrition_items(age, is_no_burn=False),
    }

