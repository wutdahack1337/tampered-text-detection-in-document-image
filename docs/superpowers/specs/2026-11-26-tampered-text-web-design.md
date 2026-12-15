# Thiết kế Web Demo Phát Hiện Chữ Giả Mạo (`LightweightDTD`)

## Mục tiêu
Xây dựng một ứng dụng web cục bộ đơn giản cho phép người dùng tải ảnh tài liệu lên, chạy suy luận bằng mô hình `LightweightDTD` từ checkpoint `checkpoints/best_model_multi_label.pth`, và xem trực quan vùng chữ nghi vấn bị chỉnh sửa cùng xác suất 6 loại dấu vết.

## Phạm vi & Non-goals
- **Trong phạm vi:** Backend API nạp checkpoint, tiền xử lý ảnh khớp dataset (`588×588`), giao diện web upload/hiển thị kết quả, file `requirements-web.txt`.
- **Ngoài phạm vi:** Không sửa notebook huấn luyện, không chỉnh sửa dữ liệu trong `datasets/` hay tài liệu `paper/`, không làm xác thực người dùng hay lưu trữ database.

## Phương án kiến trúc
- **Đã chọn — Phương án A: FastAPI + HTML/CSS/JS thuần.** Ít phụ thuộc, tương thích tốt Python 3.14 trên Windows, phản hồi tức thì và dễ tùy chỉnh UI/API.
- **Các phương án khác đã loại:**
  - *Gradio:* Dựng nhanh nhưng phụ thuộc nhiều package hơn và bố cục giao diện cứng.
  - *Streamlit:* Nặng tính dashboard và dễ rerun toàn script khi thay đổi ngưỡng `threshold`.

## Thiết kế thành phần
1. **`web/model.py`**
   - Chứa nguyên bản các lớp `DepthwiseSeparableBlock`, `SCSEModule`, `BlockDCT`, `LightweightFrequencyHead`, `LiteMID`, `LightweightDTD` từ `multi-label-efficientb0-dtd-lightweight-metrics-f1.ipynb`.
   - Khởi tạo `LightweightDTD(pretrained=False, out_channels=1, num_classes=6, frequency_channels=32, decoder_width=48)` và nạp `checkpoint["model_state_dict"]` từ `checkpoints/best_model_multi_label.pth`.
   - Tiền xử lý ảnh: chuyển RGB, resize về `588×588` (`Image.Resampling.BILINEAR`) cho khớp với tập `Minh-TFR`, chuẩn hóa `MEAN=(0.485, 0.456, 0.406)`, `STD=(0.229, 0.224, 0.225)`.
   - Trả về `prob_map` (`588×588`), `binary_mask` theo `threshold`, % diện tích nghi vấn, xác suất 6 lớp (`edge_artifacts`, `unnatural_texture`, `inconsistent_alignment`, `inconsistent_font`, `lack_of_integration`, `text_incoherence`) và top-3.

2. **`web/app.py`**
   - FastAPI server phục vụ giao diện tĩnh `web/static/index.html` tại `/`.
   - `GET /api/health`: trạng thái model, thiết bị đang chạy (`cuda`/`cpu`), thông số checkpoint nếu có (`epoch`, `best_val_dice`, `val_macro_f1`).
   - `GET /api/samples`: trả danh sách vài ảnh mẫu từ `datasets/Minh-TFR/test_datas/imgs` (nếu thư mục tồn tại) để test nhanh.
   - `POST /api/predict`: nhận file ảnh + `threshold` (mặc định `0.5`), trả JSON chứa các ảnh kết quả (`resized_input`, `overlay`, `heatmap`, `binary_mask`) dạng base64 PNG cùng bảng điểm 6 lớp và thông tin kích thước gốc/đã resize.

3. **`web/static/index.html`**
   - Kéo-thả hoặc chọn ảnh từ máy (hoặc bấm thử ảnh mẫu có sẵn).
   - Thanh chỉnh `Threshold` (`0.05` – `0.95`, mặc định `0.50`).
   - Hiển thị 4 khung trực quan: Ảnh đầu vào (`588×588`) | Overlay vùng nghi vấn | Bản đồ nhiệt xác suất | Mặt nạ nhị phân (kèm nút tải mask PNG).
   - Bảng thanh ngang xác suất 6 nhãn artifact, đánh dấu các nhãn vượt ngưỡng và Top-3 nhãn cao nhất.

4. **`requirements-web.txt`**
   - `torch`, `torchvision`, `fastapi`, `uvicorn`, `python-multipart`, `pillow`, `numpy`.

## Ràng buộc & Kiểm thử
- Tự dùng CUDA nếu bản `torch` hỗ trợ và có GPU, ngược lại fallback CPU.
- Xác minh: import & load thành công `best_model_multi_label.pth`, gọi `POST /api/predict` với ảnh thật từ `datasets/Minh-TFR`, kiểm tra giao diện và luồng upload hoạt động trên trình duyệt.
