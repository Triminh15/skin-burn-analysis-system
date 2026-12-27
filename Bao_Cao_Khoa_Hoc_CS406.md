# HỆ THỐNG PHÂN TÍCH VẾT BỎNG DA HAI GIAI ĐOẠN NHẬN THỨC ĐỘ BẤT ĐỊNH KÉP VÀ CHUẨN HÓA GIẢI PHẪU LÂM SÀNG

**Môn học:** CS406 – Xử lý ảnh và Ứng dụng  
**Loại hình:** Báo cáo Đồ án Khoa học

---

## TÓM TẮT (ABSTRACT)

Ước lượng tỷ lệ diện tích tổn thương cơ thể (`% TBSA`) và phân loại độ sâu vết bỏng từ ảnh màu RGB là hai bài toán quyết định trực tiếp phác đồ hồi sức dịch truyền Parkland trong cấp cứu ngoại khoa. Các tiếp cận thị giác máy tính hiện có thường bộc lộ ba hạn chế: (1) tính diện tích trực tiếp theo khung chữ nhật (*bounding box*) hoặc đồng nhất tỷ lệ pixel trên khung ảnh với `% TBSA` cơ thể; (2) phân loại bằng hàm Softmax truyền thống có sai số hiệu chuẩn xác suất lớn, dễ đưa ra kết luận tự tin thái quá trước ca ranh giới hoặc ảnh ngoài miền phân phối (*Out-of-Distribution* — OOD); và (3) bỏ qua độ bất định không gian tại vùng rìa ban đỏ có độ tương phản thấp. Nghiên cứu này đề xuất hệ thống phân tích vết bỏng hai giai đoạn nhận thức độ bất định kép (*Dual-Uncertainty*) kết hợp chuẩn hóa giải phẫu lâm sàng: (i) chuyển đổi nhãn yếu từ khung chữ nhật YOLO sang mặt nạ từng pixel bằng `MobileSAM` (`1,225` ảnh), huấn luyện mô hình phân đoạn `5-Fold U-Net (ResNet-34)` với `ComboLoss` và `4x Flip TTA` đạt `63.80%` Dice, đồng thời lượng hóa độ bất định biên từng pixel (`Spearman ρ = 0.5190, p = 2.760e-14`) để xác định khoảng tin cậy `% TBSA` và khoảng dịch truyền Parkland; (ii) tách tự động vùng da bộ phận chụp được (`YCrCb + HSV + Peri-lesional Ring`) kết hợp lọc hình thái học để chuẩn hóa `% TBSA` theo Luật số 9 Wallace, quy tắc bàn tay `1%` và bảng Lund-Browder nhi khoa; (iii) trích xuất vùng quan tâm `ROI` bảo toàn tỷ lệ hình học (`padding 15%`, đệm vuông `224×224`) đưa qua mô hình `5-Fold Asymmetric Class-Balanced R-EDL` kết hợp hậu hiệu chuẩn chi phí Bayes ngoài mẫu (`OOF Bayes`) và giải thích trực quan `Grad-CAM`. Trên `187` ảnh kiểm thử độc lập, `5-Fold R-EDL Ensemble` đạt `80.21%` Accuracy, `79.82%` Macro F1 và giảm sai số hiệu chuẩn `ECE` xuống `3.89%` (cao hơn `+3.74%` Accuracy và thấp hơn `3` lần `ECE` so với `5-Fold Weighted CE`), phân tách ca đúng/sai có ý nghĩa thống kê (`p = 4.617e-05`), đạt `83.65%` Accuracy ở chế độ phân luồng `85%` Coverage, và nâng tỷ lệ chặn an toàn trên `184` mẫu ngoài miền (`ISIC` + da lành) thêm `+16.31%`.

**Từ khóa:** Phân đoạn vết bỏng, Phân loại độ sâu bỏng, `U-Net`, `ResNet-34`, `Evidential Deep Learning (R-EDL)`, Độ bất định kép, Chuẩn hóa giải phẫu `% TBSA`, Phác đồ Parkland, `Grad-CAM`.

---

## 1. GIỚI THIỆU BÀI TOÁN VÀ ĐỘNG LỰC NGHIÊN CỨU (INTRODUCTION)

Chấn thương do bỏng là một cấp cứu ngoại khoa phổ biến, trong đó hai thông số quyết định phác đồ xử trí ban đầu là **tỷ lệ diện tích bề mặt cơ thể bị bỏng (`% TBSA` — Total Body Surface Area)** và **độ sâu tổn thương giải phẫu** (Độ 1 — *Superficial*: thượng bì; Độ 2 — *Partial-Thickness*: trung bì nông và sâu; Độ 3 — *Full-Thickness*: toàn bộ bề dày da) [1]. Thực tế lâm sàng ghi nhận sai số ước lượng `% TBSA` tại tuyến sơ cứu dao động từ `20%` đến `30%`, dẫn tới nguy cơ truyền thiếu dịch gây sốc giảm thể tích hoặc truyền quá tải gây phù phổi cấp khi áp dụng công thức bù dịch Parkland [1, 10].

Xây dựng hệ thống đánh giá tự động vết bỏng từ ảnh chụp RGB đặt ra ba bài toán kỹ thuật đặc thù của thị giác máy tính y khoa:
1. **Sai số phình diện tích của khung chữ nhật và nhiễu phông nền ngoại cảnh:** Đa số tập dữ liệu bỏng công khai chỉ cung cấp nhãn khung chữ nhật định dạng YOLO. Việc lấy diện tích khung chữ nhật làm diện tích vết bỏng làm phình tỷ lệ tổn thương trung bình lên `19.93%` so với `16.45%` diện tích mô thực tế. Đồng thời, tỷ lệ pixel vết bỏng trên tổng diện tích bức ảnh không phản ánh `% TBSA` cơ thể nếu chưa loại bỏ nền ngoại cảnh (ga giường, quần áo, tường) và chưa quy chiếu theo tỷ trọng giải phẫu của bộ phận được chụp [10].
2. **Độ bất định không gian dọc biên vết thương:** Vùng ban đỏ (*erythema*) quanh rìa vết bỏng chuyển tiếp liên tục sang da lành và nhạy cảm với góc chiếu sáng, khiến các mô hình phân đoạn phát sinh bất đồng dọc đường biên [9]. Báo cáo một con số `% TBSA` điểm duy nhất không phản ánh được biên độ rủi ro khi diện tích ước lượng nằm sát ngưỡng chỉ định truyền dịch tĩnh mạch (`10% TBSA`).
3. **Mất cân bằng lớp nghiêm trọng và hiện tượng tự tin thái quá của Softmax:** Trong phân loại độ sâu bỏng, lớp nặng Độ 3 chỉ chiếm `17.80%` tổng số mẫu nhưng việc bỏ sót (*False Negative*) lại gây hậu quả lâm sàng nặng nề nhất. Mạng phân loại dùng hàm `Softmax` thường có sai số hiệu chuẩn cao (`ECE` lớn) và vẫn xuất xác suất tự tin cao ngay cả khi đầu vào bị rung mờ hoặc là tổn thương da liễu không phải bỏng (*Out-of-Distribution* — OOD) [2, 3].

### 1.1. Phát biểu bài toán tường minh
Theo chuẩn thiết kế hệ thống xử lý ảnh `Input → Processing/Model → Output → Evaluation`, bài toán được xác định như sau:
* **Đầu vào (Input):** Ảnh màu RGB chụp vùng nghi ngờ bỏng ở độ phân giải bất kỳ, kết hợp thông số lâm sàng của bệnh nhân (vùng cơ thể giải phẫu, tuổi, cân nặng, chiều cao, thời gian tính từ lúc bị bỏng).
* **Quy trình xử lý (Processing/Model):** (i) Phân đoạn từng pixel vùng bỏng bằng tổ hợp `5-Fold U-Net (ResNet-34)` kết hợp `4x Flip TTA`, trích xuất bản đồ độ bất định không gian biên; (ii) Lọc nhiễu hình thái học, tách tự động vùng da bộ phận chụp được (`YCrCb + HSV + Peri-lesional Ring`) để chuẩn hóa `% TBSA` giải phẫu, đồng thời cắt vùng quan tâm `ROI (224×224)` bảo toàn tỷ lệ hình học; (iii) Phân loại 3 cấp độ bỏng trên ảnh `ROI` bằng `5-Fold Asymmetric Class-Balanced R-EDL` kết hợp hiệu chuẩn `OOF Bayes`, phân luồng ca bất định cao (`Selective Triage`) và trích xuất bản đồ giải thích `Grad-CAM`.
* **Đầu ra (Output):** Mặt nạ nhị phân vết bỏng, bản đồ nhiệt độ bất định biên, khoảng tin cậy `[TBSA_low, TBSA_high]`, cấp độ bỏng dự đoán kèm xác suất và độ bất định nhận thức $u$, trạng thái an toàn (`ACCEPT` / `ABSTAIN`), phác đồ truyền dịch Parkland có chốt chặn lâm sàng và ảnh giải thích `Grad-CAM`.
* **Đánh giá (Evaluation):** Kiểm định định lượng trên tập Test độc lập (`187` ảnh) bằng `Dice`, `IoU`, tương quan hạng `Spearman ρ` (Giai đoạn 1); `Accuracy`, `Macro F1`, `Recall Độ 3`, `ECE`, kiểm định `Mann-Whitney U`, `AUROC`, `AURC` (Giai đoạn 2); kết hợp kiểm chứng ngoại viện `BIP_US`, chặn ảnh ngoài miền `ISIC` và thử nghiệm độ bền dưới nhiễu chụp điện thoại.

### 1.2. Mục tiêu và Đóng góp chính của đề tài
Trên nền các kiến trúc trích xuất đặc trưng tiêu chuẩn (`U-Net ResNet-34`, `MobileSAM`), đề tài đóng góp bốn cải tiến kỹ thuật và thực nghiệm:
1. **Quy trình chuẩn hóa dữ liệu `Box-to-Pixel` và kiểm soát rò rỉ dữ liệu 3 lớp:** Chuyển đổi `1,225` nhãn khung chữ nhật YOLO sang mặt nạ từng pixel bằng `MobileSAM` (giảm độ phình diện tích từ `19.93%` về `16.45%`), đồng bộ danh sách ảnh giữa hai giai đoạn qua `Synchronized Stratified 5-Fold` với tập Test khóa cứng.
2. **Định lượng độ bất định không gian biên gắn kết phác đồ Parkland:** Khai thác phương sai và Entropy liên Fold của `5-Fold U-Net + 4x TTA` (`63.80%` Dice) để sinh khoảng tin cậy diện tích (`Spearman ρ = 0.5190, p = 2.760e-14`) và cảnh báo tự động khi khoảng bất định cắt ngang ngưỡng sốc `10% TBSA`.
3. **Thuật toán tách nền da chuẩn hóa `% TBSA` giải phẫu và chốt chặn an toàn lâm sàng:** Lọc vùng da bộ phận chụp được trong không gian `YCrCb + HSV` kết hợp vành đai thích nghi quanh vết bỏng, quy chiếu theo Luật số 9 Wallace, quy tắc bàn tay `1%` và bảng Lund-Browder nhi khoa, đồng thời khóa rủi ro truyền dịch dồn đối với bệnh nhân nhập viện muộn `>= 8 giờ`.
4. **Hàm mất mát `Asymmetric Class-Balanced R-EDL` và phân luồng lâm sàng có chọn lọc:** Cân bằng bất đối xứng thành phần điều chuẩn KL theo tần suất lớp kết hợp `Evidential 5-Fold Fusion` và `OOF Bayes`, nâng Accuracy lên `80.21%`, giảm `ECE` xuống `3.89%`, đạt `83.65%` Accuracy tại `85%` Coverage và tăng `+16.31%` tỷ lệ chặn ảnh lạ ngoài miền.

---

## 2. CÁC CÔNG TRÌNH LIÊN QUAN (RELATED WORK)

### 2.1. Phân đoạn vết bỏng và ước lượng diện tích `% TBSA`
Các nghiên cứu thị giác máy tính trong chẩn đoán vết bỏng phát triển theo hai hướng chính: phát hiện khung bao đối tượng bằng họ mô hình YOLO (`YOLOv5/v7/v8`) và phân đoạn ngữ nghĩa từng pixel bằng mạng Encoder–Decoder như `U-Net` hoặc `Mask R-CNN` [1, 4]. Trong phân đoạn ảnh y sinh, khuôn khổ `nnU-Net` của Isensee và cộng sự [5] đã chứng minh rằng một kiến trúc `U-Net` chuẩn mực khi kết hợp hàm mất mát tổng hợp (`Dice + Cross-Entropy`), kiểm chứng chéo `5-Fold Cross-Validation`, hợp nhất `5-Fold Self-Ensemble` và suy luận lật gương (`Mirroring TTA`) thường đạt hiệu năng ổn định hơn các biến thể gắn thêm cơ chế chú ý phức tạp trên tập dữ liệu cỡ vừa. Đối với bài toán ước lượng `% TBSA` thực tế, Chang và cộng sự [10] chỉ ra rằng không thể dùng trực tiếp tỷ lệ pixel vết bỏng trên bức ảnh, mà đề xuất quy trình hai bước phân đoạn vết bỏng song song với phân đoạn bàn tay tham chiếu theo quy tắc `0.8%–1% TBSA`.

### 2.2. Học sâu dựa trên Bằng chứng (EDL) và Định lượng Độ bất định
Nhằm khắc phục nhược điểm tự tin thái quá của hàm `Softmax`, Sensoy và cộng sự [2] đề xuất *Evidential Deep Learning* (EDL), ánh xạ đầu ra mạng nơ-ron thành tham số tập trung của phân phối bậc cao Dirichlet dựa trên Lý thuyết Bằng chứng Chủ quan (*Subjective Logic*). Han và cộng sự [6] phát triển tiếp cơ chế rủi ro Bayes hàm Digamma và phép hợp nhất bằng chứng đa nguồn (*Evidential Fusion*) giúp cải thiện đồng thời độ chính xác lẫn hiệu chuẩn xác suất.

Các phân tích lý thuyết gần đây của Deng và cộng sự [7] cùng Chen và cộng sự [8] (`R-EDL`) phát hiện rằng hàm kích hoạt `softplus` trong EDL cổ điển làm suy giảm đạo hàm bậc hai $O(1/\alpha_y^2)$ khi bằng chứng nhỏ, đồng thời thành phần điều chuẩn KL đối xứng dễ triệt tiêu bằng chứng của các lớp khó học; việc chuyển sang hàm mũ `Log-Evidence` giúp khôi phục động học hội tụ tương đương Cross-Entropy. Trên ảnh da liễu mất cân bằng lớp, Fu và cộng sự [3] (`D-EDL`) chứng minh cần điều chỉnh cơ chế phạt bằng chứng để vừa giữ `ECE` thấp vừa phát hiện mẫu ngoài miền (`OOD`). Ở bài toán phân đoạn, Kirscher và cộng sự [9] khẳng định sự bất đồng dự đoán giữa 5 mô hình trong `5-Fold CV Ensemble` phản ánh trung thực vùng biên tổn thương mơ hồ (*boundary ambiguity*).

### 2.3. Khoảng trống nghiên cứu hiện nay (Research Gaps) và Định vị đề tài
Đối chiếu các công trình trên với yêu cầu thực tiễn trong cấp cứu bỏng cho thấy tồn tại **bốn khoảng trống nghiên cứu** chưa được giải quyết đồng bộ (Bảng 1):
1. *Khoảng trống về nhãn và quy chiếu giải phẫu:* Các nghiên cứu trên dữ liệu bỏng Kaggle phần lớn dừng ở phát hiện khung chữ nhật hoặc dùng tỷ lệ khung ảnh làm `% TBSA`, trong khi phương pháp của Chang và cộng sự [10] lại đòi hỏi chụp riêng ảnh bàn tay tham chiếu — khó đáp ứng với ảnh cấp cứu sẵn có.
2. *Khoảng trống về truyền sai số diện tích sang phác đồ điều trị:* Chưa có nghiên cứu nào trên bài toán bỏng truyền trực tiếp phương sai phân đoạn liên Fold thành khoảng tin cậy `% TBSA` và khoảng thể tích dịch truyền Parkland kèm cảnh báo tại mốc sốc `10% TBSA`.
3. *Khoảng trống về mất cân bằng lớp trong `R-EDL`:* Khi áp dụng trực tiếp hàm mũ `Log-Evidence` [8] lên dữ liệu bỏng mất cân bằng (`Độ 3` chỉ chiếm `17.80%`), lớp Độ 3 bị phạt KL như "lớp sai" trên `82.20%` số mẫu còn lại, gây suy giảm độ nhạy ca nặng nếu không có cơ chế điều chuẩn bất đối xứng.
4. *Khoảng trống về tích hợp kiểm chứng toàn diện:* Thiếu các hệ thống kết hợp khép kín từ kiểm chứng 5-Fold công bằng, phân luồng `Selective Triage`, chặn ảnh lạ `OOD`, giải thích `Grad-CAM` đến các chốt chặn an toàn lâm sàng (ca nhập viện muộn `>= 8 giờ`, bệnh nhi `< 15 tuổi`).

**Bảng 1.** Đối sánh các hướng tiếp cận tiêu biểu và Hệ thống đề xuất trong nghiên cứu này.

| Tiêu chí kỹ thuật & lâm sàng | YOLO / CNN 1 giai đoạn [1] | Chang et al. (JMIR 2021) [10] | Fu et al. D-EDL (2026) [3] | **Hệ thống đề xuất (Đồ án)** |
| :--- | :---: | :---: | :---: | :---: |
| Phân đoạn từng pixel từ nhãn yếu Box | Không | Có (Nhãn thủ công) | Không xét | **Có (`MobileSAM` Box-to-Pixel)** |
| Chuẩn hóa giải phẫu `% TBSA` không cần ảnh phụ | Không | Cần chụp ảnh bàn tay riêng | Không xét | **Có (`YCrCb+HSV+Ring`, Wallace/Lund-Browder)** |
| Độ bất định không gian biên & Khoảng Parkland | Không | Không | Không | **Có (`5-Fold Entropy/MI` → `[ml_low, ml_high]`)** |
| Định lượng bất định phân loại & Hiệu chuẩn `ECE` | Không (`Softmax`) | Không | Có (`EDL`) | **Có (`5-Fold Asymmetric R-EDL`, `ECE 3.89%`)** |
| Kiểm chứng chặn ảnh lạ `OOD` & Phân tích `Grad-CAM` | Hạn chế | Không | Có (`OOD`) | **Có (`ISIC OOD`, `BIP_US`, Nhiễu & `Grad-CAM`)** |

---

## 3. DỮ LIỆU, SINH MẶT NẠ TỪ NHÃN YẾU VÀ TIỀN XỬ LÝ (DATASET & CURATION)

### 3.1. Nguồn dữ liệu chính, độ phân giải và đặc điểm nhiễu lâm sàng
Nghiên cứu sử dụng bộ dữ liệu công khai **Skin Burn Dataset** (Shubham Baid, Kaggle), bao gồm các ảnh màu RGB ghi nhận tổn thương bỏng nhiệt, bỏng nước sôi và bỏng tiếp xúc ở 3 cấp độ giải phẫu: **Độ 1** (*Superficial* — da đỏ khô, không có bóng nước), **Độ 2** (*Partial-Thickness* — phồng rộp bóng nước, nền trung bì ửng đỏ ướt hoặc trắng hồng) và **Độ 3** (*Full-Thickness* — hoại tử trắng xám, vàng sáp hoặc nâu đen khô cứng).

Sau bước rà soát loại bỏ các tệp ảnh lỗi hỏng hoặc thiếu tệp chú thích `.txt`, bộ dữ liệu thu được **`1,225` ảnh hợp lệ** (`data/splits/metadata.csv`). Phân tích thống kê kích thước ảnh gốc cho thấy tính không đồng nhất rất lớn về độ phân giải và tiêu cự thu nhận: chiều rộng dao động từ `153 px` đến `4,250 px` (trung bình `320.84 ± 297.00 px`, trung vị `272 px`), chiều cao dao động từ `111 px` đến `4,032 px` (trung bình `250.78 ± 269.61 px`, trung vị `192 px`). Dữ liệu mang đầy đủ các yếu tố nhiễu thực tế: hiện tượng lóa sáng phản xạ gương (*specular highlight*) trên bề mặt huyết tương ướt, lông tóc che phủ, băng gạc y tế, ga trải giường nhiều màu sắc, góc chụp nghiêng và sự đa dạng lớn về sắc tố da nền cũng như nhiệt độ màu ánh sáng.

### 3.2. Quy trình Sinh mặt nạ từng pixel từ nhãn yếu bằng MobileSAM (`Box-to-Pixel`)
Trong dữ liệu gốc, mỗi tệp nhãn YOLO chỉ chứa các dòng tọa độ khung chữ nhật chuẩn hóa $(c, c_x, c_y, b_w, b_h) \in [0, 1]^4$. Nhằm khắc phục sai số phình diện tích của hộp chữ nhật mà không tốn chi phí vẽ tay hàng nghìn mặt nạ, mô-đun `tools/generate_masks.py` thực hiện quy trình chuyển đổi nhãn yếu tự động qua 4 bước:
1. **Giải chuẩn hóa tọa độ hộp bao:** Với ảnh gốc kích thước $(W, H)$, mỗi khung YOLO thứ $m$ được quy đổi sang tọa độ pixel tuyệt đối:
   $$x_1 = \max\left(0, \lfloor (c_x - b_w/2)W \rfloor\right), \quad y_1 = \max\left(0, \lfloor (c_y - b_h/2)H \rfloor\right)$$
   $$x_2 = \min\left(W, \lfloor (c_x + b_w/2)W \rfloor\right), \quad y_2 = \min\left(H, \lfloor (c_y + b_h/2)H \rfloor\right)$$
2. **Suy luận phân đoạn có nhắc hộp (`Box-Prompted Segmentation`):** Danh sách hộp $[x_1, y_1, x_2, y_2]$ được truyền làm *box prompt* vào mô hình nền tảng **`MobileSAM`** ở độ phân giải suy luận `imgsz = 512` để bám sát ranh giới thực tế giữa mô bỏng và da lành bên trong từng khung.
3. **Hợp nhất đa ổ bỏng và gán nhãn cấp độ ca bệnh:** Với các ảnh xuất hiện nhiều vết bỏng rời rạc ($M \ge 2$ hộp), các mặt nạ thành phần $M_m(x, y) \in \{0, 1\}$ được gộp bằng phép tuyển logic từng điểm ảnh (`Logical OR`): $M_{\text{final}}(x, y) = \bigvee_{m=1}^{M} M_m(x, y)$, sau đó nội suy bậc gần nhất (`INTER_NEAREST`) khớp kích thước $(W, H)$ gốc. Nhãn phân loại của ảnh được gán theo cấp độ tổn thương nặng nhất hiện diện ($\max_m c_m$) đúng nguyên tắc ưu tiên cấp cứu. Trường hợp hiếm gặp khi SAM không tách được biên con, thuật toán kích hoạt cơ chế dự phòng (*fallback*) giữ nguyên vùng hộp chữ nhật.
4. **Kiểm định chất lượng mặt nạ:** Đối chiếu định lượng trên toàn bộ `1,225` ảnh cho thấy tỷ lệ diện tích vết bỏng bên trong khung chữ nhật (`BBox Fill Ratio`) giảm từ `100.00%` xuống **`74.74%`** (loại bỏ `25.26%` da lành và nền thừa ở 4 góc hộp), độ chính xác điểm ảnh nằm trong vùng hộp đạt **`94.09%`**, qua đó điều chỉnh tỷ lệ diện tích bỏng trung bình trên khung ảnh từ `19.93%` về mức thực tế **`16.45% ± 13.85%`** (trung vị `12.46%`, khoảng tứ phân vị `6.00% – 23.11%`).

### 3.3. Phân chia dữ liệu, Chuẩn bị tập Vùng quan tâm (ROI) và Kiểm soát Data Leakage
Tập dữ liệu `1,225` ảnh gốc được chia phân tầng (*stratified split*) theo cấp độ bỏng thành ba tập độc lập ngay từ bước đầu tiên (Bảng 2), trong đó tập **Test độc lập (`187` ảnh, `15.27%`)** được khóa cố định xuyên suốt toàn bộ nghiên cứu.

**Bảng 2.** Thống kê phân bố số lượng mẫu và đặc trưng diện tích bỏng trên các tập dữ liệu chuẩn.

| Tập dữ liệu | Tổng số ảnh | Độ 1 (Lớp 0) | Độ 2 (Lớp 1) | Độ 3 (Lớp 2) | Diện tích bỏng TB (% khung) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Training (`train.csv`)** | `856` | `359` (`41.94%`) | `345` (`40.30%`) | `152` (`17.76%`) | `16.78%` |
| **Validation (`val.csv`)** | `182` | `76` (`41.76%`) | `74` (`40.66%`) | `32` (`17.58%`) | `17.71%` |
| **Test độc lập (`test.csv`)** | `187` | `78` (`41.71%`) | `75` (`40.11%`) | `34` (`18.18%`) | `13.74%` |
| **Tổng cộng** | **`1,225`** | **`513` (`41.88%`)** | **`494` (`40.33%`)** | **`218` (`17.80%`)** | **`16.45%`** |

**Cơ chế kiểm soát rò rỉ dữ liệu (*Data Leakage Prevention*):**
1. *Chia theo ảnh gốc trước khi cắt ROI hoặc tăng cường dữ liệu:* Tuân thủ nghiêm ngặt nguyên tắc xử lý ảnh, hệ thống phân tách `train.csv`, `val.csv`, `test.csv` ở cấp độ ảnh gốc trước, sau đó mới chạy quy trình cắt vùng quan tâm độc lập cho từng tập để xuất `train_roi.csv`, `val_roi.csv`, `test_roi.csv`. Không có bất kỳ vùng cắt hay bản sao tăng cường nào của cùng một ảnh gốc xuất hiện đồng thời ở Train và Test.
2. *Đồng bộ hai giai đoạn trong 5-Fold (`Synchronized Stratified 5-Fold`):* Trên `1,038` ảnh phát triển (`856` Train + `182` Val), kịch bản `tools/run_5fold_cv.py` chia thành 5 Fold phân tầng (`~830` Train / `~208` Val mỗi Fold), bảo đảm danh sách `image_id` ở từng Fold khớp tuyệt đối giữa Giai đoạn 1 và Giai đoạn 2 (được kiểm chứng tự động bằng bộ unit test `tests/test_5fold_cv.py`).
3. *Hiệu chuẩn tham số hoàn toàn ngoài mẫu (`OOF` / `Val-locked`):* Hệ số chi phí Bayes $c_3$ chỉ được tìm trên `1,038` dự đoán Validation ngoài mẫu (*Out-Of-Fold*), và ngưỡng cổng phân luồng $\tau$ trong bài kiểm tra OOD được khóa cố định trên tập Validation gốc. Hạn chế khách quan được ghi nhận minh bạch là bộ dữ liệu Kaggle gốc không cung cấp trường định danh bệnh nhân (`patient_id`).

### 3.4. Bộ dữ liệu Kiểm chứng Ngoại viện (`BIP_US`) và Ngoài miền (`ISIC OOD`)
Nhằm kiểm tra khả năng tổng quát hóa ngoài tập Kaggle ban đầu (`tools/download_external_datasets.py`), nghiên cứu thu thập hai bộ dữ liệu kiểm chứng độc lập:
* **BIP_US Burn Database (ĐH Seville & BV Virgen del Rocío, Tây Ban Nha):** Gồm `94` ảnh bỏng lâm sàng bệnh viện đã được tác giả gốc cắt sát vùng mô tổn thương đặt trên nền xám phẳng, bao gồm `74` ca Độ 2 (`42` *Superficial dermal*, `32` *Deep dermal*) và `20` ca Độ 3 (*Full-thickness*).
* **Tập mẫu không phải bỏng (`Non-Burn OOD` — `184` mẫu):** Kết hợp `64` mảnh da người lành/phông nền bệnh viện trích xuất cách ranh giới mặt nạ bỏng tối thiểu `25 px` từ tập Test và `120` ảnh tổn thương da liễu lâm sàng từ tập kiểm thử công khai `ISIC` (u hắc tố *melanoma*, nốt ruồi sắc tố *nevus*, tổn thương mạch máu đỏ *vascular lesion*, dày sừng ánh sáng).

---

## 4. PHƯƠNG PHÁP ĐỀ XUẤT VÀ KIẾN TRÚC HỆ THỐNG (PROPOSED METHODOLOGY)

### 4.1. Tổng quan Kiến trúc Hệ thống Hai Giai đoạn Nhận thức Độ bất định Kép
Toàn bộ kiến trúc hệ thống (`src/vision/burn_analyzer.py`) được thiết kế thành một đường ống xử lý liên hoàn gồm hai phần: nhánh chuẩn hóa dữ liệu ngoại tuyến (Phần A trên Hình 1) và luồng suy luận lâm sàng trực tuyến bảy khối chức năng (Phần B trên Hình 1).

Trong luồng suy luận trực tuyến, ảnh RGB đầu vào được chuẩn hóa về kích thước `256×256` để đi qua **Giai đoạn 1 (`5-Fold U-Net + 4x TTA`)**, sinh đồng thời mặt nạ vết bỏng hợp nhất và bản đồ nhiệt độ bất định không gian biên. Từ mặt nạ này, hệ thống rẽ thành hai nhánh cầu nối song song: **Nhánh 3A** thực hiện lọc nhiễu hình thái học, mở rộng đệm an toàn `15%` và đệm khung vuông `224×224` để cấp vùng `ROI` không biến dạng cho **Giai đoạn 2 (`5-Fold Asymmetric R-EDL`)**; trong khi **Nhánh 3B** kết hợp ảnh gốc để tách vùng da bộ phận chụp được, quy chiếu với thông số giải phẫu bệnh nhân nhằm xuất khoảng diện tích `[TBSA_low, TBSA_high]`. Ở đầu ra Giai đoạn 2, vector bằng chứng hợp nhất từ 5 Fold quyết định cấp độ bỏng (Độ 1/2/3), trích xuất bản đồ giải thích `Grad-CAM` tại tầng `layer4[-1]`, đồng thời truyền độ bất định nhận thức $u = 3/S$ vào **Cổng Phân luồng Lâm sàng (`Selective Triage`)**. Chỉ những ca đạt chuẩn an toàn ($u \le \tau_{85\%}$) mới được chấp nhận tự động; cuối cùng, khoảng `% TBSA` và cấp độ bỏng được đưa vào mô-đun **Phác đồ Hồi sức Parkland** có tích hợp ba chốt chặn an toàn và xuất bệnh án PDF.

### 4.2. Tiền xử lý Ảnh và Chiến lược Tăng cường Dữ liệu (`Data Augmentation`)
Để mô hình thích nghi với sự biến thiên mạnh về góc chụp và điều kiện chiếu sáng thực tế mà không làm sai lệch đặc trưng bệnh học màu sắc của vết bỏng, mô-đun `src/vision/transforms.py` thiết kế quy trình tăng cường dữ liệu dựa trên thư viện `Albumentations` (Bảng 3).

**Bảng 3.** Cấu hình chi tiết quy trình Tiền xử lý và Tăng cường dữ liệu huấn luyện.

| Nhóm biến đổi | Phép biến đổi cụ thể | Tham số kỹ thuật | Xác suất ($p$) | Áp dụng cho |
| :--- | :--- | :--- | :---: | :---: |
| **Chuẩn hóa khung** | `Resize` | `256×256` (GĐ 1) / `224×224` (GĐ 2) | `1.0` | Ảnh & Mask (Train/Val/Test) |
| **Hình học đồng bộ** | `HorizontalFlip` / `VerticalFlip` | Lật đối xứng ngang / dọc | `0.5` / `0.2` | Ảnh & Mask đồng thời (Train) |
| **Hình học đồng bộ** | `RandomRotate90` | Xoay ngẫu nhiên góc bội số $90^\circ$ | `0.3` | Ảnh & Mask đồng thời (Train) |
| **Hình học đồng bộ** | `Affine` | Co giãn `0.9–1.1`, dịch `±6%`, xoay `±20°` | `0.5` | Ảnh & Mask đồng thời (Train) |
| **Quang học & Màu** | `ColorJitter` | `bright=0.2, contrast=0.2, sat=0.2, hue=0.05` | `0.4` | Chỉ Ảnh RGB (Train) |
| **Nhiễu thu nhận** | `OneOf(GaussianBlur, GaussNoise)` | Nhân làm mờ `(3, 5)` hoặc nhiễu hạt cảm biến | `0.3` | Chỉ Ảnh RGB (Train) |
| **Chuẩn hóa Tensor** | `Normalize (ImageNet)` | $\mu=(0.485,0.456,0.406), \sigma=(0.229,0.224,0.225)$ | `1.0` | Chỉ Ảnh RGB (Train/Val/Test) |

Điểm thiết kế quan trọng về mặt y sinh nằm ở tham số dịch chuyển tông màu **`hue = 0.05` được khống chế rất chặt**: trong chẩn đoán bỏng, sắc độ đỏ hồng (ban đỏ/sung huyết của Độ 1, Độ 2) đối lập trực tiếp với sắc vàng sáp hoặc nâu sẫm (giả mạc hoại tử của Độ 3). Nếu xoay `hue` biên độ lớn, một vết bỏng Độ 2 đỏ tươi sẽ bị biến đổi nhân tạo sang màu vàng/nâu nhưng vẫn mang nhãn Độ 2, gây nhiễu loạn ranh giới học của mạng phân loại. Trên tập Validation và Test, mọi phép biến đổi ngẫu nhiên đều bị tắt hoàn toàn nhằm bảo đảm tính khách quan khi đánh giá.

### 4.3. Giai đoạn 1: Phân đoạn `5-Fold U-Net + 4x TTA` và Định lượng Độ bất định Không gian Biên
Mô hình phân đoạn sử dụng kiến trúc `U-Net` với nhánh mã hóa `ResNet-34` khởi tạo từ trọng số ImageNet và nhánh giải mã nối tắt đa tỷ lệ (*skip connections*). Hàm mất mát huấn luyện là **`ComboLoss`** (`src/vision/losses.py`), kết hợp cân bằng giữa sai số từng điểm ảnh Binary Cross-Entropy và độ trùng khớp vùng Soft Dice Loss:
$$\mathcal{L}_{\text{Combo}}(P, Y) = 0.5 \cdot \mathcal{L}_{\text{BCE}}(P, Y) + 0.5 \cdot \left(1 - \frac{2\sum_{i} P_i Y_i + \epsilon}{\sum_{i} P_i + \sum_{i} Y_i + \epsilon}\right), \quad \epsilon = 10^{-6}$$

Khi suy luận theo chuẩn `nnU-Net` [5], ảnh `256×256` đi qua toàn bộ $K = 5$ mô hình từ 5 Fold kết hợp trung bình `4` phép biến đổi lật gương (`4x Flip TTA`: gốc, lật ngang, lật dọc, lật hai chiều), tạo ra ngăn xếp xác suất $\{P_k(x, y)\}_{k=1}^{5}$. Mô-đun `src/vision/spatial_uncertainty.py` tính xác suất hợp nhất $\bar{P}(x,y) = \frac{1}{K}\sum_{k=1}^{K} P_k(x,y)$, độ lệch chuẩn liên Fold $\sigma(x,y)$, **Entropy dự đoán chuẩn hóa** và **Thông tin tương hỗ nhận thức (`BALD Mutual Information`)** [9]:
$$H(\bar{P}) = \frac{-\bar{P}\ln(\bar{P}) - (1-\bar{P})\ln(1-\bar{P})}{\ln 2} \in [0, 1], \qquad \text{MI}(x, y) = H(\bar{P}(x, y)) - \frac{1}{K}\sum_{k=1}^{K} H(P_k(x, y))$$
Để chỉ số bất định cấp độ ảnh không bị pha loãng bởi diện tích nền da lành chiếm ưu thế (`~83.5%` khung hình), hệ thống chỉ tích phân độ bất định trên vùng nghi ngờ hoạt động ($\bar{P}(x, y) \ge 0.10$). Diện tích phân đoạn từ từng Fold cho phép xác định trực tiếp khoảng diện tích tin cậy `[TBSA_low, TBSA_high]` và bật cờ cảnh báo ranh giới (`borderline_10pct_warning`) khi mốc truyền dịch `10% TBSA` nằm giữa khoảng này.

### 4.4. Hậu xử lý Hình thái học, Chuẩn hóa Giải phẫu `% TBSA` và Trích xuất Vùng Quan tâm (ROI)
Từ mặt nạ xác suất trung bình $\bar{P}(x,y) > 0.5$, hệ thống triển khai hai thuật toán xử lý ảnh chuyên biệt:

**1. Lọc nhiễu hình thái học và Trích xuất tập ROI bảo toàn tỷ lệ (`src/vision/postprocessing.py`):**
* *Làm sạch mặt nạ:* Áp dụng phép đóng hình thái học (**Morphological Closing**) với phần tử cấu trúc hình elip kích thước `5×5` nhằm lấp kín các lỗ khuyết nhỏ bên trong vết bỏng do lóa sáng dịch tiết, tiếp nối bằng thuật toán phân tích thành phần liên thông 8 láng giềng (**8-Connected Components**) để loại bỏ các đốm nhiễu dương tính giả cô lập có diện tích `< 50` pixel.
* *Đệm ngữ cảnh `15%` và Đệm khung vuông (`Square Padding`):* Từ mặt nạ sạch, hộp bao cực trị $[x_{\min}, y_{\min}, x_{\max}, y_{\max}]$ được nới rộng thêm **`15%` chiều rộng và chiều cao (`padding_ratio = 0.15`)** ra vùng da lành kế cận, cung cấp mốc đối chiếu màu da tự nhiên của chính bệnh nhân cho Giai đoạn 2. Trước khi đưa về kích thước `224×224`, vùng cắt chữ nhật được mở rộng thành hình vuông tâm đối xứng (hoặc đệm viền đen `BORDER_CONSTANT` khi chạm mép ảnh) nhằm giữ nguyên tỷ lệ khung hình (*aspect ratio*), ngăn hiện tượng kéo giãn làm biến dạng cấu trúc bóng nước và giả mạc.

**2. Tách nền da tự động và Chuẩn hóa `% TBSA` giải phẫu (`src/vision/anatomical_tbsa.py`):**
* *Tách vùng da bộ phận chụp được ($N_{\text{skin}}$):* Để loại bỏ hoàn toàn quần áo, ga giường và phông nền khỏi mẫu số tính diện tích, thuật toán kết hợp ngưỡng quang phổ sắc tố da người trên hai không gian màu `YCrCb` và `HSV` với kỹ thuật lấy mẫu thích nghi tại vành đai quanh vết bỏng (**Peri-lesional Ring**, nới biên khoan dung `Cr >= 128, Cb <= 135` nhằm bao phủ tông da sẫm màu và ánh sáng đèn LED trắng lạnh), sau đó đóng hình thái học lấp kín đường bao chi thể.
* *Quy chiếu giải phẫu lâm sàng:* Gọi $N_{\text{burn}}$ là số pixel vết bỏng, $W_{\text{region}}$ là tỷ trọng `% TBSA` chuẩn của phân vùng cơ thể và $C_{\text{fov}} \in (0, 1]$ là hệ số tỷ lệ khung vùng chụp:
  $$\text{\% TBSA} = \min\left(W_{\text{region}}, \; \frac{N_{\text{burn}}}{N_{\text{skin}}} \times C_{\text{fov}} \times W_{\text{region}}\right)$$
  Hệ thống hỗ trợ đầy đủ danh mục **Luật số 9 Wallace** cho người lớn (Đầu-Mặt-Cổ `9%`, Thân trước `18%`, Thân sau `18%`, Cánh tay `9%`, Cẳng tay `4%`, Đùi `9%`, Cẳng chân `7%`), **Quy tắc lòng bàn tay `1%` (*Palmar Rule*)**, và tự động chuyển sang nội suy **bảng Lund-Browder nhi khoa** khi bệnh nhân dưới `15` tuổi (do tỷ lệ đầu của trẻ nhỏ lớn hơn và chi dưới nhỏ hơn người lớn). Ngoài ra, thuật toán tự động phát hiện ảnh chụp dí sát cận cảnh (*Close-up / Macro Warning*) khi vùng da chiếm `>= 88%` khung hình và chạm `>= 82%` chu vi 4 cạnh ảnh; hoặc tính diện tích tuyệt đối ($\text{cm}^2$) chia cho tổng diện tích da cơ thể **Mosteller** ($\text{BSA} = \sqrt{H_{\text{cm}} \cdot W_{\text{kg}} / 3600}$) khi có thước hiệu chuẩn vật lý.

### 4.5. Giai đoạn 2: Phân loại Độ sâu Bỏng bằng `5-Fold Asymmetric Class-Balanced R-EDL` và Phân luồng Lâm sàng
Trên ảnh `ROI (224×224)`, mạng `ResNet-34` xuất vector logits $z = (z_1, z_2, z_3)$. Khắc phục hiện tượng suy giảm đạo hàm của hàm `softplus`, mô-đun `src/vision/edl_loss.py` ánh xạ bằng chứng không âm qua hàm mũ giới hạn miền (**Log-Evidence**) [7, 8]:
$$e_k = \exp\left(\text{clamp}(z_k, -10, 10)\right), \qquad \alpha_k = e_k + 1, \qquad S = \sum_{k=1}^{3} \alpha_k$$
Dưới phân phối Dirichlet $\text{Dir}(\boldsymbol{\alpha})$, xác suất kỳ vọng của lớp $k$ là $\hat{p}_k = \alpha_k / S$ và **độ bất định nhận thức (*epistemic vacuity*)** được xác định tường minh bởi $u = K / S = 3 / S \in (0, 1]$.

Do lớp bỏng nặng Độ 3 chỉ chiếm `17.80%` tổng số mẫu, nó đóng vai trò là "nhãn âm tính" trên tới `82.20%` số mẫu huấn luyện thuộc Độ 1 và Độ 2. Nếu áp dụng thành phần điều chuẩn KL đối xứng chuẩn, bằng chứng $e_3$ của lớp Độ 3 sẽ bị ép về `0` với tần suất gấp hơn `4.6` lần, dẫn tới bỏ sót ca nặng. Để giải quyết triệt để vấn đề này, đề tài thiết kế hàm mất mát **`Asymmetric Class-Balanced R-EDL`**:
$$\mathcal{L}_{\text{R-EDL}} = \frac{1}{\sum_{i} w_{y_i}} \sum_{i} w_{y_i} \sum_{k=1}^{3} y_{ik}\left(\psi(S_i) - \psi(\alpha_{ik})\right) + \lambda_t \cdot \text{KL}\left(\text{Dir}(\tilde{\boldsymbol{\alpha}}_i) \,\|\, \text{Dir}(\mathbf{1})\right)$$
trong đó $\psi(\cdot)$ là hàm Digamma, $w_k$ là trọng số lớp nghịch đảo tần suất, $\lambda_t = \lambda_{\max} \min(1, t / T_{\text{anneal}})$ là lịch tăng dần hệ số điều chuẩn, và tham số Dirichlet đã loại bỏ nhãn thật được cân bằng bất đối xứng theo công thức:
$$\tilde{\alpha}_{ik} = 1 + (1 - y_{ik})(\alpha_{ik} - 1)\gamma_k, \qquad \gamma_k = \text{clamp}\left(\frac{\min_j w_j}{w_k}, \; 0.1, \; 1.0\right)$$
Nhờ nhân tử $\gamma_k < 1$ trên lớp thiểu số, lực ép KL triệt tiêu bằng chứng giả trên Độ 3 được giảm tương ứng với độ hiếm của lớp. Khi suy luận tổng hợp 5 Fold (**Evidential Fusion**) [6], hệ thống lấy trung bình cộng trực tiếp các vector bằng chứng $\bar{\mathbf{e}} = \frac{1}{5}\sum_{m=1}^{5} \mathbf{e}^{(m)}$ trước khi suy ra $\hat{\mathbf{p}}$ và $u$, kết hợp tùy chọn hậu hiệu chuẩn chi phí Bayes ngoài mẫu cho Độ 3 ($\hat{p}_3' \propto c_3 \hat{p}_3$, với $c_3 = 1.95$ tìm trên OOF Validation). Cuối cùng, **Cổng Phân luồng Lâm sàng (`Selective Clinical Triage`)** so sánh $u$ với ngưỡng khóa cố định $\tau_{85\%} = 0.1180$: tự động xác nhận kết quả khi $u \le \tau_{85\%}$ và kích hoạt trạng thái từ chối an toàn **`ABSTAIN`** chuyển bác sĩ chuyên khoa khi $u > \tau_{85\%}$ (hoặc độ tin cậy `< 60%`).

### 4.6. Giải thích Mô hình bằng `Grad-CAM` (XAI) và Chốt chặn An toàn Phác đồ Parkland
**1. Trực quan hóa vùng quyết định bằng `Grad-CAM` (`src/utils/gradcam.py`):**
Nhằm giúp nhân viên y tế kiểm tra xem mạng phân loại đang tập trung đúng vào vùng mô hoại tử/bóng nước hay bị đánh lừa bởi nhiễu phông nền, hệ thống cài đặt thuật toán *Gradient-weighted Class Activation Mapping* thuần PyTorch thông qua cơ chế `Forward/Backward Hook` gắn vào tầng tích chập cuối cùng `layer4[-1]` của `ResNet-34`. Gọi $A^k \in \mathbb{R}^{H' \times W'}$ là bản đồ đặc trưng kênh thứ $k$ và $z^c$ là điểm logit trước kích hoạt của cấp độ bỏng dự đoán $c$, trọng số đóng góp $\alpha_k^c$ và bản đồ kích hoạt lớp $L_{\text{Grad-CAM}}^c$ được tính bởi:
$$\alpha_k^c = \frac{1}{H' \times W'} \sum_{i=1}^{H'} \sum_{j=1}^{W'} \frac{\partial z^c}{\partial A_{i,j}^k}, \qquad L_{\text{Grad-CAM}}^c = \text{ReLU}\left(\sum_{k} \alpha_k^c A^k\right)$$
Hàm `ReLU` loại bỏ các kênh có đạo hàm âm (các vùng làm giảm khả năng thuộc lớp $c$), chỉ giữ lại các đặc trưng hình thái củng cố trực tiếp cho chẩn đoán. Bản đồ sau đó được chuẩn hóa về `[0, 1]`, phóng lên kích thước `224×224`, ánh xạ bảng màu nhiệt `JET` và trộn đè lên ảnh `ROI` theo tỷ lệ `Alpha Blending` (`0.55` ảnh gốc + `0.45` nhiệt đồ).

**2. Phác đồ hồi sức dịch truyền Parkland và Ba chốt chặn an toàn lâm sàng (`src/vision/burn_analyzer.py`):**
Tổng thể tích dung dịch tinh thể Ringer Lactate trong `24 giờ` đầu được tính theo khoảng diện tích bất định:
$$[V_{\text{low}}, V_{\text{high}}] = 4\text{ ml} \times W_{\text{kg}} \times [\text{\% TBSA}_{\text{low}}, \text{\% TBSA}_{\text{high}}]$$
với nguyên tắc truyền `50%` tổng thể tích trong `8 giờ` đầu tiên **tính từ thời điểm xảy ra tai nạn bỏng** và `50%` còn lại trong `16 giờ` kế tiếp. Để ngăn ngừa sai sót y khoa nghiêm trọng, hệ thống tích hợp cứng ba chốt chặn an toàn (*clinical safety guardrails*):
* *Chốt chặn 1 (Ngưỡng chỉ định):* Tự động loại trừ truyền dịch tĩnh mạch đối với **Bỏng Độ 1** (dù diện tích rộng) hoặc bỏng Độ 2–3 có **`TBSA < 10%`**, chuyển sang hướng dẫn bù dịch đường uống Oresol và chăm sóc tại chỗ theo Hướng dẫn QĐ 4242/QĐ-BYT.
* *Chốt chặn 2 (Chống quá tải dịch ở ca nhập viện muộn `>= 8 giờ`):* Nếu bệnh nhân đến cơ sở y tế muộn sau `>= 8 giờ` kể từ lúc bị bỏng, phép chia cơ học nửa lượng dịch đầu cho số giờ còn lại bằng `0` (hoặc `30 phút`) sẽ tạo ra tốc độ truyền dồn (*bolus*) cực lớn gây phù phổi cấp đe dọa tính mạng. Hệ thống tự động khóa phép chia tốc độ giờ đầu (`late_presentation_over_8h`), cảnh báo bác sĩ hồi sức điều chỉnh tốc độ truyền dựa trên đáp ứng huyết động và lưu lượng nước tiểu mục tiêu (`0.5–1.0 ml/kg/giờ`).
* *Chốt chặn 3 (An toàn bệnh nhi `< 15 tuổi`):* Ngưỡng cảnh báo bỏng nặng chuyển tuyến hạ xuống `10% TBSA` (so với `15%` ở người lớn), đồng thời tự động bổ sung khuyến nghị phối hợp dịch duy trì có chứa Glucose theo công thức **Holliday-Segar (`4-2-1`)** do dự trữ glycogen ở trẻ em thấp, dễ hạ đường huyết nếu chỉ truyền Ringer Lactate đơn thuần.

---

## 5. THIẾT LẬP THỰC NGHIỆM VÀ ĐỘ ĐO ĐÁNH GIÁ (EXPERIMENTAL SETUP)

* **Môi trường tính toán và Tính tái lập thực nghiệm:** Toàn bộ quá trình huấn luyện và đánh giá được thực thi trên nền tảng PyTorch sử dụng GPU NVIDIA Tesla T4 (`16 GB VRAM`, Google Colab). Để bảo đảm kết quả có thể tái lập chính xác, mã nguồn khóa đồng bộ toàn bộ hạt giống ngẫu nhiên (`PYTHONHASHSEED = 42`, `random.seed(42)`, `np.random.seed(42)`, `torch.manual_seed(42)`, `cudnn.deterministic = True`, `cudnn.benchmark = False` và `torch.Generator` của `DataLoader`).
* **Cấu hình siêu tham số huấn luyện:**
  - *Giai đoạn 1 (Phân đoạn):* Tối ưu bằng `AdamW` (`lr = 3e-4`, `weight_decay = 1e-4`), lịch giảm tốc độ học `CosineAnnealingLR`, huấn luyện tối đa `35` epochs, `batch_size = 16` cho các biến thể `ResNet-34` và `batch_size = 8` cho `ConvNeXt-Tiny`, dừng sớm (*early stopping*) với `patience = 8–10` theo Validation Dice.
  - *Giai đoạn 2 (Phân loại):* Tối ưu bằng `AdamW` (`lr = 3e-4`, `weight_decay = 1e-4`), `CosineAnnealingLR`, tối đa `30` epochs, `batch_size = 16`, `dropout = 0.2`. Với `Asymmetric R-EDL`, hệ số điều chuẩn tối đa đặt tại `kl_weight = 0.04` với chu kỳ tăng dần `annealing_epochs = 10` và dừng sớm `patience = 8` theo Validation Macro F1.
* **Hệ thống độ đo đánh giá và lý giải lựa chọn:**
  - *Đánh giá Phân đoạn & Bất định không gian:* Sử dụng **Hệ số tương đồng Dice (`DSC`)** và **Intersection over Union (`IoU` / Jaccard)** làm hai thước đo chính thay cho `Pixel Accuracy` (do vùng nền không bỏng chiếm trung bình `83.55%` diện tích ảnh nên một mô hình dự đoán toàn nền vẫn đạt `>83%` Pixel Accuracy ảo). Mối liên hệ giữa độ bất định không gian biên và sai số phân đoạn thực tế ($1 - \text{Dice}$) được kiểm định bằng **hệ số tương quan hạng phi tham số Spearman ($\rho$)** kèm trị số $p$-value.
  - *Đánh giá Phân loại, Hiệu chuẩn xác suất & Phân luồng:* Do phân bố lớp lệch mạnh (`Độ 3` chỉ chiếm `18.18%` tập Test), bên cạnh **Overall Accuracy**, nghiên cứu sử dụng **Macro F1-Score** (trung bình không trọng số giữa 3 lớp) và **Recall Độ 3** (độ nhạy phát hiện ca nguy kịch). Chất lượng hiệu chuẩn xác suất được đo bằng **Expected Calibration Error (`ECE`, $M = 10$ bins)**:
    $$\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{N} \left|\text{acc}(B_m) - \text{conf}(B_m)\right|$$
    Năng lực tách biệt độ bất định giữa ca dự đoán sai và ca dự đoán đúng ($u_{\text{sai}} > u_{\text{đúng}}$) cũng như giữa ảnh lạ OOD và ảnh bỏng ($u_{\text{OOD}} > u_{\text{ID}}$) được kiểm định bằng **phép thử phi tham số một phía Mann-Whitney U**, diện tích dưới đường cong ROC (**AUROC**) và diện tích dưới đường cong Rủi ro – Độ bao phủ (**AURC**).

---

## 6. KẾT QUẢ THỰC NGHIỆM VÀ BÀN LUẬN KHOA HỌC (RESULTS AND DISCUSSION)

### 6.1. Kết quả Ablation Study và Kiểm chứng 5-Fold Giai đoạn 1 (Phân đoạn & Bất định Biên)
Bảng 4 trình bày kết quả đối chứng Ablation có kiểm soát từng yếu tố (Hàm mất mát, Kiến trúc xương sống Encoder, Cổng chú ý không gian – kênh) trên cùng tập chia cố định gốc (`seed = 42`), tiếp nối bằng kết quả kiểm chứng chéo `5-Fold Cross-Validation` của cấu hình tốt nhất trên `187` ảnh Test độc lập.

**Bảng 4.** Kết quả Ablation Study (1-Model) và Kiểm chứng 5-Fold cho bài toán Phân đoạn vết bỏng (`187` ảnh Test).

| Cấu hình mô hình phân đoạn | Val Dice | Test Dice (Std) | Test IoU (Std) | Test Dice (+4x TTA) | Test IoU (+4x TTA) | Tham số |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Phần 1: Ablation Study 1-Model (Cùng tập chia gốc, `seed = 42`)* | | | | | | |
| `U-Net (ResNet-34) + Focal Tversky` | `65.89%` | `60.68%` | `43.55%` | `59.78%` | `42.63%` | `24.44M` |
| `U-Net (ConvNeXt-Tiny) + Combo` | `[JSON]` | `[JSON]` | `[JSON]` | `[JSON]` | `[JSON]` | `~31.0M` |
| `Att U-Net (ResNet-34 + scSE) + Combo` | `65.18%` | `62.11%` | `45.04%` | `63.14%` | `46.14%` | `24.55M` |
| **`U-Net (ResNet-34) + Combo` (Chọn)** | **`65.98%`** | **`63.02%`** | **`46.01%`** | **`63.61%`** | **`46.64%`** | **`24.44M`** |
| *Phần 2: Kiểm chứng 5-Fold Cross-Validation & Self-Ensemble (Mô hình chọn)* | | | | | | |
| `5-Fold Single-Model (Mean ± Std)` | — | `61.60% ± 0.84%` | `44.51% ± 0.87%` | — | — | `24.44M` |
| **`5-Fold Self-Ensemble (U-Net + Combo)`** | — | **`63.50%`** | **`46.51%`** | **`63.80%`** | **`46.84%`** | `5×24.44M` |

*(Ghi chú: Giá trị `[JSON]` của hàng `U-Net (ConvNeXt-Tiny) + Combo` trích xuất trực tiếp từ tệp `unet_convnext_combo_test_results.json` lưu trữ từ phiên chạy Colab).*

Số liệu thực nghiệm ở Bảng 4 làm rõ ba phát hiện kỹ thuật:
1. *Tính tương thích giữa `ComboLoss` và `TTA`:* Trên cùng kiến trúc `U-Net (ResNet-34)`, `ComboLoss` đạt `63.02%` Standard Dice, vượt `+2.34%` so với `Focal Tversky` (`60.68%`, $\alpha=0.3, \beta=0.7$). Đặc biệt, khi áp dụng `4x Flip TTA`, `ComboLoss` tăng thêm `+0.59%` lên `63.61%`, trái ngược với `Focal Tversky` bị sụt giảm `-0.90%` xuống `59.78%`. Nguyên nhân là trọng số phạt âm tính giả cao ($\beta = 0.7$) của `Focal Tversky` khiến mô hình có xu hướng dự đoán tràn ra ngoài vùng rìa mờ; phép trung bình 4 hướng lật gương làm vùng dương tính giả này loang rộng hơn.
2. *Kết quả âm tính có giá trị của cổng chú ý `scSE`:* Việc gắn thêm khối *Concurrent Spatial and Channel Squeeze & Excitation (`scSE`)* vào các nhánh giải mã làm giảm `-0.91%` Standard Dice (`62.11%` so với `63.02%`). Trên tổn thương bỏng có rìa ban đỏ chuyển sắc rất nhẹ, cơ chế nén toàn cục và nhân trọng số của `scSE` vô tình làm suy yếu các kích hoạt biên có biên độ thấp, phù hợp với quan sát thực chứng của nhóm tác giả `nnU-Net` [5].
3. *Độ ổn định 5-Fold và Giá trị định lượng của Độ bất định Không gian:* Trên 5 Fold độc lập, phương sai của mô hình rất thấp (`Std = ±0.84%` Dice), và tổ hợp `5-Fold Self-Ensemble + 4x TTA` đạt đỉnh **`63.80%` Dice / `46.84%` IoU**. Kiểm định độ bất định không gian trên `187` ảnh Test ghi nhận sai số tuyệt đối trung bình diện tích khung là `MAE = 7.31%` (độ lệch liên Fold `±3.49%`). Hệ số biến thiên diện tích giữa 5 Fold tương quan thuận mức mạnh với sai số thực tế $1 - \text{Dice}$ đạt **`Spearman ρ = 0.5190 (p = 2.760e-14)`**; Entropy vùng biên đạt **`Spearman ρ = 0.3631 (p = 3.270e-07)`**. Điểm bất định này giúp phát hiện sớm các ca phân đoạn kém (`Dice < 50%`) với **`AUROC = 72.91% (p = 1.278e-07)`** và tự động kích hoạt cảnh báo an toàn cho `2` ca có khoảng diện tích cắt ngang mốc sốc `10% TBSA`.

### 6.2. Kết quả Đối chứng 5-Fold Giai đoạn 2 (Phân loại & Hiệu chuẩn Độ bất định)
Bảng 5 đối sánh kết quả giữa hàm mất mát chuẩn `Weighted Cross-Entropy` và hàm mất mát đề xuất `Asymmetric Class-Balanced R-EDL` từ cấu hình đơn lẻ (`1-Model`) đến kiểm chứng công bằng `5-Fold Cross-Validation` trên cùng `187` ảnh Test ROI.

**Bảng 5.** Đối sánh các mô hình Phân loại 1-Model và Kiểm chứng công bằng 5-Fold trên `187` ảnh Test ROI độc lập.

| Phương pháp phân loại | Accuracy | Macro F1 | Recall Độ 3 | ECE ↓ | Kiểm định `u` (`p-value`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Phần 1: Đánh giá 1-Model trên tập chia cố định gốc (`seed = 42`)* | | | | | |
| `ResNet-34 + Weighted CE` | `78.61%` | `78.31%` | `76.47%` | `5.96%` | — |
| `ResNet-34 + Asymmetric R-EDL (exp)` | `75.40%` | `75.81%` | `73.53%` | `5.02%` | `p = 8.811e-06` (`AUROC 71.11%`) |
| *Phần 2: Kiểm chứng 5-Fold Cross-Validation & Ensemble (Đối chứng công bằng)* | | | | | |
| `5-Fold Weighted CE (Mean ± Std)` | `74.23% ± 1.44%` | `73.93% ± 1.59%` | `71.77% ± 7.38%` | — | — |
| `5-Fold Asymmetric R-EDL (Mean ± Std)` | `74.01% ± 2.61%` | `73.60% ± 1.90%` | `71.76% ± 7.95%` | — | — |
| `5-Fold Weighted CE Ensemble (c3 = 1.0)` | `76.47%` | `75.91%` | `73.53%` | `11.78%` | `p = 2.546e-08` (`1 - max p`) |
| **`5-Fold R-EDL Ensemble (c3 = 1.0)`** | **`80.21%`** | **`79.82%`** | **`76.47%`** | **`3.89%`** | **`p = 4.617e-05` (`u = 3/S`)** |
| **`5-Fold R-EDL + OOF Bayes (c3 = 1.95)`** | **`79.68%`** | **`79.05%`** | **`79.41%`** | **`3.89%`** | **`p = 4.617e-05` (`u = 3/S`)** |

Kết quả Bảng 5 cung cấp hai minh chứng thực nghiệm quan trọng:
1. *Loại bỏ sai lệch đánh giá của một lần chia dữ liệu đơn lẻ:* Ở lần chia gốc (`856/182`), mô hình đơn `Weighted CE` đạt `78.61%` Accuracy, cao hơn mô hình đơn `R-EDL` (`75.40%`). Tuy nhiên, khi đánh giá trung bình qua 5 Fold độc lập, hiệu năng đơn lẻ thực chất của `Weighted CE` (`74.23% ± 1.44%`) và `Asymmetric R-EDL` (`74.01% ± 2.61%`) là hoàn toàn tương đương (chênh lệch chỉ `0.22%`), chứng minh con số `78.61%` ban đầu hưởng lợi từ sự phân bố ngẫu nhiên thuận lợi của một cách chia đơn lẻ.
2. *Ưu thế vượt trội của Hợp nhất Bằng chứng (`Evidential Fusion`) và Hiệu chuẩn xác suất:* Khi hợp nhất 5 Fold bằng phép trung bình xác suất `Softmax`, `5-Fold Weighted CE` chỉ đạt `76.47%` Accuracy và làm sai số hiệu chuẩn phình to lên **`ECE = 11.78%`** (do trung bình các phân phối Softmax làm phẳng đỉnh xác suất gây hiện tượng thiếu tự tin hệ thống trên ca dễ nhưng vẫn lệch trên ca khó). Ngược lại, hợp nhất bằng chứng Dirichlet trong `5-Fold Asymmetric R-EDL` cho phép các Fold có bằng chứng rõ ràng củng cố lẫn nhau [6], đẩy Accuracy vọt lên **`80.21%` (`+3.74%`)**, Macro F1 đạt **`79.82%` (`+3.91%`)** và kéo sai số hiệu chuẩn xuống chỉ còn **`ECE = 3.89%`** (tốt hơn gấp `3` lần). Chế độ hậu hiệu chuẩn `OOF Bayes` ($c_3 = 1.95$) nâng tiếp **Recall Độ 3 lên `79.41%`** chỉ với mức đánh đổi `0.53%` Accuracy (`1` ảnh).
3. *Hiệu quả Phân luồng Lâm sàng Có chọn lọc (`Selective Clinical Triage`):* Độ bất định nhận thức $u$ của nhóm ca đoán sai (`0.0944 ± 0.0458`) cao hơn có ý nghĩa thống kê chặt so với nhóm ca đoán đúng (`0.0619 ± 0.0418`, **`Mann-Whitney p = 4.617e-05`**, `AURC = 0.1016`). Tại ngưỡng vận hành tiêu chuẩn giữ lại `85%` số ca chắc chắn nhất (`159/187` ca, $u \le 0.1180$) và chuyển `15%` ca nghi ngờ (`28` ca) sang bác sĩ, độ chính xác đạt **`83.65%` Accuracy, `83.40%` Macro F1 và `82.14%` Recall Độ 3** (tại mức `70%` Coverage đạt `85.50%` Accuracy).

### 6.3. Kiểm chứng Chặn ảnh lạ (`OOD`) và Độ bền dưới Nhiễu thực tế
Sử dụng ngưỡng $\tau$ khóa cố định trên tập Validation gốc (không tinh chỉnh trên dữ liệu kiểm thử), bài kiểm tra an toàn trên `184` mẫu không phải bỏng (`64` mảnh da lành/nền bệnh viện + `120` ảnh bệnh da liễu `ISIC`) cho thấy độ bất định trung bình tăng rõ rệt từ `0.0685` (ảnh bỏng chuẩn) lên **`0.0894`** (ảnh OOD, **`Mann-Whitney p = 2.581e-06`**). Tổ hợp `5-Fold R-EDL` đạt `OOD AUROC = 63.68%` và **chặn an toàn được `44.57%` mẫu không phải bỏng**, vượt trội **`+16.31%`** so với `5-Fold Weighted CE` (chỉ chặn được `28.26%`, `AUROC = 61.60%`).

**Bảng 6.** Độ bền tổng quát hóa và cơ chế tự điều tiết độ bất định dưới các điều kiện suy giảm chất lượng ảnh điện thoại.

| Điều kiện suy giảm chất lượng ảnh đầu vào | Full Acc (`100%` ca) | Selective Acc ($u \le \tau$) | Độ bất định TB ($\bar{u}$) | Tỷ lệ giữ lại tự động |
| :--- | :---: | :---: | :---: | :---: |
| **Ảnh chuẩn (`Clean In-Distribution`)** | **`80.21%`** | **`85.71%`** | **`0.0685`** | **`71.1%`** |
| Thiếu sáng / Ánh đèn vàng ấm (`Dim/Warm Lighting`) | `72.19%` | `78.18%` | `0.0867` | `58.8%` |
| Rung tay mất nét khi chụp cấp cứu (`Handheld Blur`) | `79.14%` | `88.30%` | `0.0923` | `50.3%` |
| Nén suy hao qua ứng dụng nhắn tin (`JPEG Q=22`) | `74.33%` | `81.82%` | `0.0770` | `64.7%` |

Số liệu Bảng 6 chứng minh cơ chế tự bảo vệ của `R-EDL`: khi chất lượng ảnh đầu vào suy giảm do thiếu sáng, rung mờ hoặc nén mạnh qua mạng, mô hình tự động nâng độ bất định trung bình $\bar{u}$ từ `0.0685` lên `0.0770 – 0.0923` để lọc bỏ thêm các ảnh kém chất lượng chuyển sang bác sĩ (tỷ lệ giữ lại giảm từ `71.1%` về `50.3% – 64.7%`), nhờ đó duy trì độ chính xác trên các ca AI tự kết luận luôn ổn định ở mức cao (`78.18% – 88.30%`).

### 6.4. Bàn luận Khoa học Tổng hợp (Scientific Discussion)
Tổng hợp các kết quả thực nghiệm từ hai giai đoạn cho phép rút ra bốn luận điểm khoa học cốt lõi:
1. **Tính tất yếu của kiến trúc tách biệt hai giai đoạn kết hợp chuẩn hóa giải phẫu:** Các mô hình phân loại hộp đen một bước trên toàn bức ảnh dễ học vẹt các tương quan giả từ bối cảnh (như ga giường cấp cứu, găng tay phẫu thuật cho ca Độ 3) và hoàn toàn bất lực trong việc tính toán `% TBSA` cho công thức Parkland. Việc tách riêng Giai đoạn 1 phân đoạn vết bỏng, kết hợp lọc vùng da bộ phận (`YCrCb + HSV + Peri-lesional Ring`) và cắt `ROI` có đệm da lành `15%`, vừa giải quyết bài toán quy chiếu giải phẫu Wallace / Lund-Browder không cần chụp ảnh phụ như Chang và cộng sự [10], vừa buộc mạng phân loại Giai đoạn 2 tập trung hoàn toàn vào hình thái bề mặt mô tổn thương.
2. **Hiện tượng dịch chuyển miền phân phối (*Domain Shift*) trên dữ liệu ngoại viện `BIP_US`:** Khi đưa `94` ảnh bỏng nội viện từ cơ sở dữ liệu `BIP_US` (Tây Ban Nha) vào kiểm thử chéo không huấn luyện lại (*zero-shot external validation*), hệ thống bộc lộ rõ tác động của *Domain Shift* hình học và quang học: toàn bộ ảnh `BIP_US` đã bị tác giả gốc cắt sát rìa mô bỏng và đặt trên nền xám nhân tạo đồng nhất, làm mất hoàn toàn vành đai da lành tham chiếu `15%` vốn luôn hiện diện trong các mẫu `ROI` huấn luyện từ Kaggle; đồng thời thiết bị ghi hình nội viện sử dụng đèn flash chuyên dụng khác biệt với ảnh chụp tự nhiên. Phản ứng đáng giá của `5-Fold R-EDL` trước sự dịch chuyển miền này là tự động nâng độ bất định nhận thức $u$ để chuyển phần lớn các ca ngoại viện khác cấu trúc nền sang luồng bác sĩ kiểm tra thay vì đưa ra phán quyết mù quáng (chi tiết số liệu lưu trong `ood_and_generalization_summary_q1.json`). Điều này phù hợp hoàn toàn với lý thuyết học sâu đáng tin cậy trong y khoa [3, 6].
3. **Bản chất toán học giúp `R-EDL` vượt `Softmax` trong hiệu chuẩn và lọc ca rủi ro:** Hàm `Softmax` chuẩn hóa tỷ đối $\exp(z_k)/\sum_j \exp(z_j)$ nên bất biến với phép tịnh tiến hằng số trên logits — một mẫu nhiễu có logits rất thấp $(-5, -6, -6)$ vẫn cho xác suất giống hệt mẫu rõ ràng có logits $(5, 4, 4)$. Trái lại, `R-EDL` giữ lại biên độ tuyệt đối thông qua tổng độ mạnh bằng chứng $S = \sum_k (\exp(z_k) + 1)$, cho phép phân biệt rạch ròi giữa *"bất định do xung đột bằng chứng giữa hai độ bỏng kề nhau"* và *"bất định do thiếu vắng bằng chứng trên ảnh mờ / ảnh OOD"*. Mốc cắt `85% Coverage` ($\tau = 0.1180$) đại diện cho điểm cân bằng thực tiễn giữa an toàn lâm sàng (`83.65%` Accuracy, `82.14%` Recall Độ 3) và hiệu suất giảm tải bệnh viện (chỉ chuyển `15%` ca khó cho bác sĩ).
4. **Đánh đổi giữa chi phí tính toán và độ tin cậy cấp cứu:** Việc suy luận bằng tổ hợp `5-Fold U-Net + 4x TTA` (20 lượt chạy mạng nhẹ `256×256`) và `5-Fold ResNet-34` (5 lượt chạy `224×224`) làm tăng thời gian xử lý mỗi ca lên khoảng `0.4 – 1.2 giây` trên GPU (hoặc vài giây trên CPU đa luồng) so với chạy 1 mô hình đơn. Tuy nhiên, khác với bài toán giám sát video thời gian thực đòi hỏi `30–60 FPS`, chẩn đoán sơ cứu bỏng xử lý theo từng ca ảnh tĩnh; mức trễ dưới vài giây là hoàn toàn chấp nhận được để đổi lấy mức giảm `3` lần sai số hiệu chuẩn `ECE` và khả năng định lượng khoảng tin cậy dịch truyền Parkland.

---

## 7. PHÂN TÍCH CÁC TRƯỜNG HỢP THẤT BẠI (FAILURE CASE ANALYSIS)

Đối chiếu trực quan giữa nhóm dự đoán chính xác (*Correct Predictions*) và nhóm dự đoán sai (*Failure Cases*) trên tập Test `187` ảnh cho thấy quy luật hoạt động rõ ràng của hệ thống:
* **Đặc điểm các trường hợp xử lý tốt:** Khi vết bỏng được chụp đủ sáng, khoảng cách vừa phải có lộ vùng da lành lân cận và bề mặt tổn thương mang dấu hiệu điển hình (ban đỏ khô đồng nhất ở Độ 1; bóng nước phồng rộp hoặc nền trung bì đỏ ướt ở Độ 2; mảng hoại tử trắng xám/nâu khô ở Độ 3), cả hai giai đoạn đều đạt độ tin cậy cao ($u < 0.05$), bản đồ nhiệt `Grad-CAM` hội tụ chính xác vào tâm vùng mô hoại tử hoặc bóng nước.
* **Thống kê và phân rã `37` trường hợp phân loại sai:** Trên `187` ảnh Test, mô hình `5-Fold R-EDL` ($c_3 = 1.0$) có `37` ca dự đoán lệch nhãn. Đáng chú ý về mặt an toàn y tế, **cổng phân luồng $u > \tau$ đã tự động phát hiện và giữ lại chuyển bác sĩ `18 / 37` ca lỗi này (chiếm `48.6%` tổng số lỗi)**. Phân bố chi tiết theo cặp nhầm lẫn gồm:
  - *Nhầm lẫn giữa Độ 1 và Độ 2 (`23 / 37` ca, chiếm `62.2%`):* Gồm `14` ca Độ 2 dự đoán thành Độ 1 và `9` ca Độ 1 dự đoán thành Độ 2.
  - *Nhầm lẫn giữa Độ 2 và Độ 3 (`11 / 37` ca, chiếm `29.7%`):* Gồm `6` ca Độ 3 dự đoán thành Độ 2 và `5` ca Độ 2 dự đoán thành Độ 3.
  - *Nhầm lẫn cách bậc giữa Độ 1 và Độ 3 (`3 / 37` ca, chỉ chiếm `8.1%`):* Gồm `2` ca Độ 3 nhầm sang Độ 1 và `1` ca Độ 1 nhầm sang Độ 3.

**Ba nguyên nhân gốc rễ rút ra từ kiểm tra hình ảnh `ROI` và bản đồ nhiệt `Grad-CAM`:**
1. *Sự chồng lấp hình thái liên tục giữa các phân độ liền kề:* Các vết bỏng trung bì nông (Độ 2 nông) sau khi bóng nước đã vỡ và khô bề mặt có sắc hồng đỏ phẳng rất giống ban đỏ thượng bì của Độ 1. Tương tự, bỏng trung bì sâu (Độ 2 sâu) có nền trắng hồng nhạt do tổn thương đám rối mạch máu nông rất dễ chồng lấp thị giác với giả mạc trắng của Độ 3 — ngay cả bác sĩ lâm sàng đôi khi cũng cần theo dõi 48–72 giờ hoặc dùng siêu âm tưới máu Laser Doppler mới phân biệt tuyệt đối được [1].
2. *Nhiễu từ cân bằng trắng môi trường, sắc tố da nền và lóa sáng phản xạ:* Dưới ánh đèn sợi đốt vàng ấm hoặc trên nền da sẫm màu, vùng sung huyết đỏ của Độ 2 ngả sang tông nâu sậm làm tăng bằng chứng giả của Độ 3. Ngược lại, các vệt lóa sáng trắng gắt (*specular reflection*) trên lớp dịch tiết ướt đôi khi bị tầng `layer4` diễn giải nhầm thành mảng hoại tử trắng của Độ 3 (hoặc làm khuyết mặt nạ phân đoạn).
3. *Lan biên phân đoạn khi phông nền trùng phổ màu vết thương:* Ở Giai đoạn 1, một số ca bệnh nhân mặc quần áo hoặc nằm trên chăn đệm màu đỏ cam/hồng sát cạnh vùng tổn thương khiến mặt nạ `U-Net` lan nhẹ sang mép vải, làm khung cắt `ROI` đưa thêm kết cấu sợi vải vào Giai đoạn 2.

---

## 8. XÂY DỰNG ỨNG DỤNG LÂM SÀNG MINH HỌA (DEMO APPLICATION)

Toàn bộ quy trình đề xuất được đóng gói thành ứng dụng Web hoàn chỉnh **BurnScan Clinical System** (mã nguồn thực tế tại `frontend/app.py` dùng `FastAPI`, quản trị cơ sở dữ liệu qua `SQLAlchemy/SQLite` tại `src/database/db.py`, bộ suy luận trung tâm `src/vision/burn_analyzer.py`, bộ tư vấn sơ cứu theo phác đồ Bộ Y tế QĐ 4242/QĐ-BYT tại `src/rag/simple_advisor.py` và xuất báo cáo PDF tại `src/utils/report_generator.py`). Quy trình vận hành gồm 4 bước trực quan:
1. **Thu nhận hình ảnh đầu vào:** Hỗ trợ tải tệp ảnh tĩnh từ máy tính/điện thoại hoặc chụp trực tiếp qua luồng camera thời gian thực (`WebRTC`).
2. **Khai báo thông số lâm sàng và chế độ quy chiếu diện tích:** Nhập tuổi, cân nặng, chiều cao, số giờ sau tai nạn bỏng; chọn phân vùng cơ thể giải phẫu (Bàn tay `1%`, Cẳng tay `4%`, Cánh tay `9%`, Đầu-Mặt-Cổ, Thân trước/sau, Đùi, Cẳng chân...) cùng tỷ lệ khung vùng chụp, hoặc dùng công cụ kéo thước vật lý trên ảnh nếu có vật chuẩn.
3. **Suy luận bất định kép và trực quan hóa đa lớp:** Giao diện hiển thị thanh trượt so sánh trước/sau phân đoạn, ảnh chồng biên 3 lớp (viền xanh lam: vùng da bộ phận đã tách nền ngoại cảnh; viền vàng: ranh giới vết bỏng; khung xanh lá: vùng cắt `ROI`), bản đồ nhiệt độ bất định biên từng pixel và ảnh giải thích vùng chú ý `Grad-CAM`.
4. **Cảnh báo an toàn, tính phác đồ Parkland và xuất bệnh án PDF:** Hiển thị khoảng `[TBSA_low, TBSA_high]`, cấp độ bỏng, độ bất định $u$ cùng trạng thái cổng phân luồng (`ACCEPT` hoặc cảnh báo đỏ `ABSTAIN` yêu cầu hội chẩn bác sĩ), khoảng thể tích dịch truyền Ringer Lactate 8h đầu / 16h sau kèm các cảnh báo an toàn (ranh giới `10% TBSA`, ca đến muộn `>= 8 giờ`, lưu ý nhi khoa `Holliday-Segar`), lưu trữ lịch sử ca bệnh vào SQLite và trích xuất phiếu báo cáo PDF.

---

## 9. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN (CONCLUSION AND FUTURE WORK)

### 9.1. Kết luận
Đồ án đã thiết kế, kiểm định thực nghiệm chặt chẽ và triển khai hoàn chỉnh Hệ thống Phân tích Vết bỏng Da Hai Giai đoạn Nhận thức Độ bất định Kép và Chuẩn hóa Giải phẫu Lâm sàng, giải quyết trọn vẹn mục tiêu đề ra:
* Chuẩn hóa thành công `1,225` nhãn khung chữ nhật YOLO sang mặt nạ từng pixel bằng `MobileSAM` (giảm diện tích phình giả từ `19.93%` xuống `16.45%`), đồng thời xây dựng mô-đun tách nền da giải phẫu (`YCrCb + HSV + Peri-lesional Ring`) quy đổi `% TBSA` theo Luật số 9 Wallace, quy tắc bàn tay `1%` và bảng Lund-Browder nhi khoa.
* Đạt hiệu năng phân đoạn `63.80%` Dice / `46.84%` IoU với `5-Fold U-Net (ResNet-34) + ComboLoss + 4x TTA`, chứng minh độ bất định không gian liên Fold tương quan thuận mức mạnh với sai số diện tích thực tế (`Spearman ρ = 0.5190, p = 2.760e-14`) và hỗ trợ cảnh báo an toàn tại ranh giới sốc `10% TBSA`.
* Đề xuất hàm mất mát `Asymmetric Class-Balanced R-EDL` kết hợp `Evidential 5-Fold Fusion` và `OOF Bayes` đạt `80.21%` Accuracy, `79.82%` Macro F1 và `ECE = 3.89%` (vượt `+3.74%` Accuracy và giảm `3` lần `ECE` so với `5-Fold Weighted CE`), đạt `83.65%` Accuracy ở chế độ phân luồng `85%` Coverage và tăng `+16.31%` tỷ lệ chặn ảnh lạ ngoài miền.

### 9.2. Hạn chế và Hướng phát triển
Ba hạn chế khách quan của nghiên cứu hiện tại được ghi nhận rõ: (1) Mặt nạ tham chiếu trên tập kiểm thử là nhãn sinh bán tự động từ `MobileSAM` dựa trên khung YOLO, chưa có bộ nhãn vẽ tay từng pixel độc lập bởi hội đồng bác sĩ chuyên khoa bỏng và dữ liệu gốc thiếu mã định danh bệnh nhân (`patient_id`); (2) Tỷ lệ chặn ảnh da liễu ngoài miền đạt `44.57%` do mô hình chỉ được huấn luyện trên 3 lớp bỏng mà chưa tiếp xúc với tập mẫu âm tính ngoài miền (*Outlier Exposure*); (3) Chưa triển khai thử nghiệm lâm sàng đối chứng trực tiếp giữa bác sĩ có và không có AI hỗ trợ (*Clinical Reader Study*).

Trong giai đoạn phát triển tiếp theo, nhóm định hướng: (i) chuẩn hóa sắc độ tương đối của vết bỏng so với vành đai da lành của chính bệnh nhân trong không gian màu sinh lý học `CIELAB (ΔL*, Δa*, Δb*)` và đánh giá tính công bằng theo góc tông màu da `ITA°`; (ii) tích hợp cơ chế điều chuẩn *Outlier Exposure* vào hàm mất mát `R-EDL` để nâng tỷ lệ từ chối các tổn thương da liễu không phải bỏng lên trên `85%`; và (iii) liên kết đặc trưng đa phương thức giữa mặt nạ phân đoạn với mô hình nền tảng thị giác – ngôn ngữ y sinh (`BioMedCLIP` tinh chỉnh bằng `LoRA`).

---

## TÀI LIỆU THAM KHẢO (REFERENCES)

[1] British Journal of Surgery, *"Artificial Intelligence in Burn and Wound Care: Image Analysis, Prediction, and Clinical Integration"*, *British Journal of Surgery*, 2024, DOI: `10.1093/bjs/znae216`.

[2] M. Sensoy, L. Kaplan, and M. Kandemir, *"Evidential Deep Learning to Quantify Classification Uncertainty"*, in *Advances in Neural Information Processing Systems (NeurIPS)*, 2018, arXiv: `1806.01768`.

[3] W. Fu, Y. Chen, Y. Liu, and X. Yue, *"D-EDL: Differential Evidential Deep Learning for Robust Medical Out-of-Distribution Detection"*, *Medical Image Analysis*, vol. 109, p. 103888, 2026, DOI: `10.1016/j.media.2025.103888`.

[4] M. K. Hasan, M. A. Ahamad, C. H. Yap, and G. Yang, *"A survey, review, and future trends of skin lesion segmentation and classification"*, *Computers in Biology and Medicine*, vol. 155, p. 106624, 2023, DOI: `10.1016/j.compbiomed.2023.106624`.

[5] F. Isensee, P. F. Jaeger, S. A. A. Kohl, J. Petersen, and K. H. Maier-Hein, *"nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation"*, *Nature Methods*, vol. 18, pp. 203–211, 2021, DOI: `10.1038/s41592-020-01008-z`.

[6] Z. Han, C. Zhang, H. Fu, and J. T. Zhou, *"Trusted Multi-View Classification"*, in *International Conference on Learning Representations (ICLR)*, 2021, arXiv: `2102.02051`.

[7] D. Deng, G. Chen, Y. Yu, F. Liu, and P.-A. Heng, *"Uncertainty Estimation by Fisher Information-based Evidential Deep Learning"*, in *International Conference on Machine Learning (ICML)*, 2023, arXiv: `2303.02045`.

[8] M. Chen, J. Gao, and C. Xu, *"R-EDL: Relaxing Nonessential Settings of Evidential Deep Learning"*, in *International Conference on Learning Representations (ICLR Spotlight)*, 2024, arXiv: `2410.00393`.

[9] T. Kirscher, M. Bujotzek, Y. Kirchhoff, M. Rokuss, F. Isensee, K.-C. Kahl, B. Kovacs, and K. Maier-Hein, *"Lost in the Folds: When Cross-Validation Is Not a Deep Ensemble for Uncertainty Estimation"*, in *MICCAI*, arXiv: `2605.18329`.

[10] C. W. Chang, F. Lai, M. Christian, Y. C. Chen, C. H. Hsu, et al., *"Deep Learning–Assisted Burn Wound Diagnosis: Diagnostic Model Development Study"*, *JMIR Medical Informatics*, vol. 9, no. 12, p. e22798, 2021, DOI: `10.2196/22798` (PMCID: `PMC8686480`).
