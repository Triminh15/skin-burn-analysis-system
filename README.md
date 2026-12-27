# Skin Burn Analysis System — Hệ thống Phân tích Vết bỏng Da Hai Giai đoạn Nhận thức Độ bất định Kép và Chuẩn hóa Giải phẫu Lâm sàng

**Môn học:** CS406 – Xử lý ảnh và Ứng dụng  
**Báo cáo khoa học đầy đủ:** [`Bao_Cao_Khoa_Hoc_CS406.docx`](Bao_Cao_Khoa_Hoc_CS406.docx) | [`Bao_Cao_Khoa_Hoc_CS406.md`](Bao_Cao_Khoa_Hoc_CS406.md)

---

## 1. Project (Tổng quan Dự án)

Hệ thống ứng dụng Thị giác Máy tính và Học sâu nhận thức độ bất định (*Uncertainty-Aware Deep Learning*) giải quyết hai bài toán cốt lõi trong đánh giá chấn thương bỏng từ ảnh chụp RGB:
1. **Giai đoạn 1 — Phân đoạn vết bỏng & Độ bất định Không gian Biên:** Chuyển đổi nhãn yếu khung chữ nhật YOLO sang mặt nạ từng pixel bằng `MobileSAM`, huấn luyện `5-Fold U-Net (ResNet-34)` với `ComboLoss` và suy luận `4x Flip TTA` (`63.80%` Dice / `46.84%` IoU), trích xuất bản đồ bất định biên từng pixel (`Spearman ρ = 0.5190, p = 2.760e-14`) và tách nền da bộ phận (`YCrCb + HSV + Peri-lesional Ring`) để chuẩn hóa `% TBSA` giải phẫu (Luật số 9 Wallace, Quy tắc bàn tay `1%`, bảng nhi khoa Lund-Browder) gắn với phác đồ hồi sức dịch truyền Parkland.
2. **Giai đoạn 2 — Phân loại Độ sâu Bỏng & Phân luồng Lâm sàng Có chọn lọc:** Cắt vùng quan tâm `ROI (224×224)` bảo toàn tỷ lệ hình học (`padding 15%` + `Square Padding`), phân loại 3 cấp độ bỏng (Độ 1 / Độ 2 / Độ 3) bằng `5-Fold Asymmetric Class-Balanced R-EDL` kết hợp hiệu chuẩn `OOF Bayes` (`80.21%` Accuracy, `79.82%` Macro F1, `ECE = 3.89%`), tự động từ chối (`ABSTAIN`) chuyển bác sĩ các ca bất định cao (`u > 0.1180`, đạt `83.65%` Accuracy ở `85% Coverage`) và giải thích trực quan bằng `Grad-CAM`.

### Cấu trúc Thư mục Dự án

```text
burn_analysis/
├── README.md                                  # Hướng dẫn cài đặt, dữ liệu, huấn luyện, kiểm thử và demo
├── requirements.txt                           # Danh sách thư viện môi trường Python
├── Bao_Cao_Khoa_Hoc_CS406.docx                # Báo cáo khoa học chuẩn CS406 (Word)
├── Bao_Cao_Khoa_Hoc_CS406.md                  # Bản thảo Markdown đồng bộ báo cáo
│
├── data/                                      # Dữ liệu ảnh, mặt nạ, ROI và bảng chia tập
│   ├── raw/                                   # Dữ liệu ảnh gốc Kaggle & nhãn YOLO (.txt)
│   ├── processed/                             # Mặt nạ sinh bởi MobileSAM (masks/) và vùng cắt (rois/)
│   ├── splits/                                # train.csv, val.csv, test.csv & *_roi.csv (khóa cứng 187 Test)
│   └── external_ood/                          # Dữ liệu ngoại viện BIP_US (94 ảnh) & ISIC OOD (120 ảnh)
│
├── notebooks/                                 # Notebook huấn luyện & đánh giá trên Google Colab T4
│   └── colab_training_and_evaluation.ipynb    # Quy trình trọn gói 5-Fold CV, Hướng 1 & Hướng 4A
│
├── src/                                       # Mã nguồn cốt lõi (tách biệt Training & Inference)
│   ├── vision/
│   │   ├── dataset.py                         # PyTorch Dataset (BGR -> RGB, nạp ảnh/mask/ROI)
│   │   ├── transforms.py                      # Albumentations Data Augmentation (hue=0.05)
│   │   ├── models.py                          # U-Net (ResNet-34 / ConvNeXt / scSE) & ResNet-34 Classifier
│   │   ├── losses.py                          # ComboLoss (BCE + SoftDice), Focal Tversky, CB-Focal
│   │   ├── edl_loss.py                        # Asymmetric Class-Balanced R-EDL, ECE, Mann-Whitney U
│   │   ├── postprocessing.py                  # Lọc hình thái học Closing + Connected Components & cắt ROI
│   │   ├── spatial_uncertainty.py             # Entropy biên 5-Fold, BALD MI, khoảng TBSA & Parkland
│   │   ├── anatomical_tbsa.py                 # Tách nền da (YCrCb+HSV+Ring) & chuẩn hóa % TBSA giải phẫu
│   │   ├── train_seg.py                       # Script huấn luyện Giai đoạn 1 (1-Model)
│   │   ├── train_cls.py                       # Script huấn luyện Giai đoạn 2 (1-Model)
│   │   └── burn_analyzer.py                   # Bộ suy luận tích hợp Hai Giai đoạn & 3 chốt chặn Parkland
│   ├── utils/
│   │   ├── gradcam.py                         # Grad-CAM thuần PyTorch tại tầng layer4[-1]
│   │   ├── visualization.py                   # Trực quan hóa mặt nạ & bản đồ nhiệt
│   │   └── report_generator.py                # Xuất phiếu báo cáo bệnh án lâm sàng PDF
│   ├── rag/                                   # Tư vấn sơ cứu theo phác đồ QĐ 4242/QĐ-BYT & Guardrails
│   └── database/db.py                         # Lưu trữ lịch sử hồ sơ ca khám (SQLite / SQLAlchemy)
│
├── tools/                                     # Script chuẩn bị dữ liệu, 5-Fold CV, kiểm định & vẽ biểu đồ
│   ├── generate_masks.py                      # Chuyển đổi nhãn yếu YOLO -> Mask pixel bằng MobileSAM
│   ├── download_external_datasets.py          # Tải tự động BIP_US (Tây Ban Nha) & ISIC OOD
│   ├── run_5fold_cv.py                        # Huấn luyện & đánh giá Synchronized Stratified 5-Fold
│   ├── evaluate_spatial_uncertainty.py        # Kiểm định Độ bất định không gian biên & Parkland (Hướng 1)
│   ├── evaluate_ood_and_generalization.py     # Kiểm định OOD, Nhiễu điện thoại, BIP_US & Failure Cases
│   ├── evaluate_selective_prediction.py       # Đánh giá đường cong Risk–Coverage & OOF Calibration
│   ├── generate_report_charts.py              # Vẽ sơ đồ kiến trúc & biểu đồ kết quả 300 DPI
│   └── build_thesis_docx.py                   # Xuất tự động báo cáo khoa học Word (.docx)
│
├── frontend/                                  # Ứng dụng Web lâm sàng BurnScan (FastAPI + HTML/JS)
│   ├── app.py                                 # Máy chủ FastAPI & REST API phân tích ảnh/PDF/CSDL
│   ├── templates/                             # Giao diện Web trực quan hóa đa lớp
│   └── static/                                # CSS/JS tương tác (WebRTC camera, thanh trượt so sánh)
│
├── outputs/
│   ├── checkpoints/                           # Trọng số mô hình (.pth) — tải từ link bên dưới nếu trống
│   └── figures/                               # Biểu đồ 300 DPI và ảnh kết quả kiểm định
│
└── tests/                                     # Bộ kiểm thử tự động (pytest) kiểm tra pipeline & chống leakage
```

---

## 2. Installation (Cài đặt Môi trường)

Yêu cầu hệ thống: **Python 3.10+** (khuyến nghị tạo môi trường ảo `venv` hoặc `conda`).

```bash
# 1. Clone mã nguồn
git clone https://github.com/Triminh15/skin-burn-analysis-system.git
cd skin-burn-analysis-system

# 2. Tạo và kích hoạt môi trường ảo (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# (Hoặc trên Linux / macOS)
# python3 -m venv .venv && source .venv/bin/activate

# 3. Cài đặt toàn bộ thư viện
pip install --upgrade pip
pip install -r requirements.txt
```

> **Lưu ý về GPU (tùy chọn):** Nếu máy có card NVIDIA hỗ trợ CUDA, cài bản PyTorch tương ứng từ [pytorch.org](https://pytorch.org/get-started/locally/) để tăng tốc huấn luyện và suy luận. Ứng dụng Web Demo hoạt động bình thường trên cả CPU lẫn GPU.

---

## 3. Dataset (Dữ liệu & Trọng số Mô hình)

### 3.1. Nguồn dữ liệu
* **Bộ dữ liệu chính (`1,225` ảnh hợp lệ):** *Skin Burn Dataset* (Shubham Baid, Kaggle — 3 cấp độ bỏng Độ 1 / Độ 2 / Độ 3 với nhãn khung chữ nhật YOLO).
  * Đặt ảnh và nhãn gốc vào `data/raw/`, sau đó chạy bước chuyển đổi nhãn yếu sang mặt nạ từng pixel bằng `MobileSAM`:
    ```bash
    python tools/generate_masks.py
    ```
  * Chia tập chuẩn chống *Data Leakage* (khóa cứng `187` ảnh Test tại `data/splits/test.csv`, chia ảnh gốc trước rồi mới sinh `*_roi.csv` qua `src/vision/postprocessing.py`).
* **Bộ dữ liệu kiểm chứng ngoại viện & ngoài miền (`BIP_US` & `ISIC OOD`):** Tải tự động vào `data/external_ood/` bằng lệnh:
  ```bash
  python tools/download_external_datasets.py
  ```

### 3.2. Tải trọng số mô hình đã huấn luyện (Checkpoints)
Do các tệp trọng số `.pth` (`5-Fold U-Net` + `5-Fold Asymmetric R-EDL`) có dung lượng lớn nên không đẩy trực tiếp lên GitHub. Vui lòng tải thư mục trọng số và giải nén vào `outputs/checkpoints/`:
* **Link tải Checkpoints (Google Drive):** [burn_research_outputs](https://drive.google.com/drive/folders/1M8_U-9lprp6bIrrpOCptMfzaALwBaEva)

---

## 4. Training (Huấn luyện Mô hình)

Toàn bộ thực nghiệm được cố định hạt giống ngẫu nhiên `seed = 42` để bảo đảm tính tái lập.

### Cách 1: Chạy trên Google Colab GPU T4 (Khuyến nghị)
Mở tệp [`notebooks/colab_training_and_evaluation.ipynb`](notebooks/colab_training_and_evaluation.ipynb) trên Google Colab (chọn Runtime GPU T4) và chạy tuần tự các ô lệnh để tái lập trọn bộ quá trình huấn luyện `5-Fold CV` và đánh giá.

### Cách 2: Chạy trực tiếp bằng dòng lệnh (Local / Server)
```bash
# Huấn luyện 1-Model Baseline Giai đoạn 1 (Phân đoạn) & Giai đoạn 2 (Phân loại)
python src/vision/train_seg.py --loss combo --backbone resnet34 --epochs 35 --seed 42
python src/vision/train_cls.py --loss edl --edl_activation exp --epochs 30 --seed 42

# Huấn luyện Synchronized Stratified 5-Fold (Phân đoạn & Phân loại đồng bộ)
python tools/run_5fold_cv.py --task seg --loss combo --epochs 35 --seed 42
python tools/run_5fold_cv.py --task cls --loss edl --edl_activation exp --epochs 30 --seed 42
python tools/run_5fold_cv.py --task cls --loss weighted_ce --epochs 30 --seed 42
```

---

## 5. Testing (Kiểm thử & Đánh giá Khoa học)

### 5.1. Chạy bộ kiểm thử tự động (Unit Tests & Anti-Leakage Check)
```bash
python -m pytest tests/ -v
```

### 5.2. Tái lập các bài kiểm định định lượng trong Báo cáo
```bash
# Kiểm định Độ bất định không gian 5-Fold & Khoảng dịch truyền Parkland (Mục 6.1)
python tools/evaluate_spatial_uncertainty.py

# Kiểm định Chặn ảnh lạ OOD (ISIC + da lành), Nhiễu điện thoại, BIP_US & Failure Cases (Mục 6.3, 7)
python tools/evaluate_ood_and_generalization.py
```

### Tóm tắt Kết quả chính trên `187` ảnh Test độc lập
| Giai đoạn / Cấu hình | Chỉ số chính | Độ ổn định / Hiệu chuẩn |
| :--- | :--- | :--- |
| **GĐ 1 — `5-Fold U-Net (ResNet-34) + Combo + 4x TTA`** | **Dice: `63.80%`** \| **IoU: `46.84%`** | `Spearman ρ = 0.5190 (p = 2.760e-14)` |
| **GĐ 2 — `5-Fold Weighted CE` (Baseline đối chứng)** | Acc: `76.47%` \| Macro F1: `75.91%` | `ECE = 11.78%` \| OOD Reject: `28.26%` |
| **GĐ 2 — `5-Fold Asymmetric R-EDL` (Đề xuất)** | **Acc: `80.21%`** \| **Macro F1: `79.82%`** | **`ECE = 3.89%`** \| **OOD Reject: `44.57%`** |
| **GĐ 2 — `5-Fold R-EDL` + `Selective Triage (85% Cov)`** | **Acc: `83.65%`** \| **Recall Độ 3: `82.14%`** | Bắt giữ `48.6%` (`18/37`) ca đoán sai |

---

## 6. Demo (Chạy Ứng dụng Web Lâm sàng BurnScan)

Sau khi cài đặt thư viện và đặt trọng số `.pth` vào `outputs/checkpoints/`, khởi chạy máy chủ Web Demo bằng một trong hai lệnh sau:

```bash
python frontend/app.py
```
*(Hoặc: `uvicorn frontend.app:app --host 127.0.0.1 --port 8000 --reload`)*

Sau đó mở trình duyệt truy cập địa chỉ: **`http://127.0.0.1:8000`**
* Tải ảnh vết bỏng hoặc chụp trực tiếp qua Webcam.
* Nhập thông số bệnh nhân (tuổi, cân nặng, chiều cao, vùng giải phẫu, số giờ sau bỏng).
* Xem mặt nạ phân đoạn, đường viền 3 lớp (da bộ phận – vết bỏng – ROI), bản đồ nhiệt bất định biên, bản đồ giải thích `Grad-CAM`, cảnh báo `ABSTAIN` / phác đồ bù dịch Parkland an toàn và xuất phiếu bệnh án PDF.
