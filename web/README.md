# Web Demo — LightweightDTD (`best_model_multi_label.pth`)

Giao diện web cục bộ chạy mô hình `LightweightDTD` để phát hiện vùng chữ bị làm giả và phân loại 6 dạng dấu vết (multi-label) trên ảnh tài liệu.

## Cấu trúc thư mục

- `model.py`: Định nghĩa kiến trúc `LightweightDTD` (`BlockDCT`, `LiteMID`, `SCSEModule`), nạp checkpoint `checkpoints/best_model_multi_label.pth`, tự cân chỉnh EXIF, ép RGB, resize về `588×588` và xuất ảnh overlay / heatmap / mask.
- `app.py`: Backend `FastAPI` cung cấp API và phục vụ giao diện tĩnh.
- `static/index.html`: Trang web đơn (kéo-thả ảnh, chọn file, dán `Ctrl+V`, thử ảnh mẫu từ `datasets/Minh-TFR`, chỉnh `Threshold`, xem 4 khung kết quả & tải PNG).

## Cài đặt thư viện (từ thư mục gốc repo)

```powershell
# PyTorch hỗ trợ GPU CUDA 12.6 (hoặc bỏ --index-url nếu dùng CPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# Thư viện web & xử lý ảnh
pip install -r requirements-web.txt
```

## Khởi chạy web

Chạy từ thư mục gốc của repo:

```powershell
.\run_web.ps1
```

Hoặc chạy trực tiếp:

```powershell
python -m uvicorn web.app:app --host 127.0.0.1 --port 8005
```

Sau đó mở trình duyệt tại: **http://127.0.0.1:8005**

## API Endpoints

- `GET /`: Trả về giao diện web (`static/index.html`).
- `GET /api/health`: Trạng thái model, thiết bị (`cuda`/`cpu`), thông số checkpoint và danh sách 6 lớp.
- `GET /api/samples`: Danh sách tối đa 6 ảnh mẫu từ `datasets/Minh-TFR/test_datas/imgs`.
- `POST /api/predict`: Nhận `file` (ảnh) và `threshold` (`0 < threshold < 1`, mặc định `0.5`), trả về ảnh base64 (`resized_input`, `overlay`, `heatmap`, `binary_mask`), số liệu diện tích nghi vấn và xác suất 6 nhãn artifact.

## Kiểm thử

```powershell
python -m pytest tests/test_web_app.py -v
```
