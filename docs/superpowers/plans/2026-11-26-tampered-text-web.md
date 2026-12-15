# Tampered Text Detection Web App Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Xây dựng web app cục bộ gọn nhẹ dùng FastAPI + HTML/CSS/JS thuần để upload ảnh tài liệu, chạy suy luận bằng `LightweightDTD` từ `checkpoints/best_model_multi_label.pth` ở độ phân giải `588×588`, và hiển thị mask/heatmap cùng 6 nhãn artifact.

**Architecture:** Tách định nghĩa kiến trúc `LightweightDTD` và logic tiền/hậu xử lý ảnh ra `web/model.py`, phục vụ qua API REST (`GET /api/health`, `GET /api/samples`, `POST /api/predict`) trong `web/app.py`, và hiển thị bằng 1 trang HTML/CSS/JS tĩnh tại `web/static/index.html`.

**Tech Stack:** Python 3.14, PyTorch + TorchVision (CUDA 12.6), FastAPI, Uvicorn, Pillow, NumPy, Pytest.

**Spec:** [2026-11-26-tampered-text-web-design.md](file:///c:/Users/THINKPAD%20P15V/Code/tampered-text-detection-in-document-image/docs/superpowers/specs/2026-11-26-tampered-text-web-design.md)

## Global Constraints
- Giữ nguyên kiến trúc `LightweightDTD` (`DepthwiseSeparableBlock`, `SCSEModule`, `BlockDCT`, `LightweightFrequencyHead`, `LiteMID`) khớp checkpoint `checkpoints/best_model_multi_label.pth`.
- Resize mọi ảnh đầu vào về `588×588` trước khi chuẩn hóa ImageNet (`MEAN=(0.485, 0.456, 0.406)`, `STD=(0.229, 0.224, 0.225)`).
- Hỗ trợ CUDA (RTX A2000) và fallback CPU khi không có GPU.

## Review Focus
- Upload file không phải ảnh hoặc file rỗng / bị hỏng -> trả HTTP 400 rõ ràng thay vì 500.
- Ảnh có kênh Alpha (PNG RGBA), grayscale (L), hoặc xoay theo EXIF -> tự transpose EXIF và ép về RGB trước khi resize.
- Ngưỡng `threshold` ngoài khoảng `(0, 1)` -> trả lỗi validation rõ ràng.
- Path traversal tại `/api/samples/{filename}` -> chặn đường dẫn thoát khỏi thư mục mẫu.
- Ảnh kích thước rất lớn hoặc rất nhỏ -> resize an toàn về `588×588` và trả về kích thước gốc để UI hiển thị.

---

### Task 1: Module Model & Tiền/Hậu xử lý (`web/model.py`)
- Tạo `web/__init__.py` và `web/model.py` với `TamperDetector` load `checkpoints/best_model_multi_label.pth` (`model_state_dict`).
- Viết test kiểm tra load checkpoint, kích thước output `588×588`, xử lý ảnh RGBA/EXIF và tổng 6 lớp artifact.

### Task 2: Backend API FastAPI (`web/app.py`)
- Tạo `web/app.py` với `/`, `/api/health`, `/api/samples`, `/api/samples/{filename}`, `/api/predict`.
- Viết test FastAPI `TestClient` kiểm tra health, mẫu test, dự đoán ảnh thật từ `datasets/Minh-TFR`, lỗi file hỏng, threshold không hợp lệ, và chống path traversal.

### Task 3: Giao diện Web (`web/static/index.html`)
- Tạo giao diện kéo-thả / chọn ảnh, thử nhanh ảnh mẫu, thanh `Threshold`, 4 khung trực quan (Ảnh gốc `588×588`, Overlay, Heatmap, Binary Mask), tải về mask/overlay, bảng 6 nhãn artifact.
- Khởi chạy server thật và kiểm tra thực tế trên trình duyệt qua browser subagent.
