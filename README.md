# Invoice OCR — demo 5 nhóm

ViT gốc → mean cosine theo nhóm → registry → OCR định vị/crop → Qwen trích xuất JSON.
Không train model. Dữ liệu: 20 train, 9 test độc lập; thêm 2 smoke test có leakage.

**Thư mục**

- `data/documents/`: ảnh theo hóa đơn; `data/splits/`: danh sách train/test và cờ leakage.
- `data/registry/`: mapping, nhãn chuẩn và ảnh chưa gán; reference lấy từ train.
- `registry/`: config và ảnh reference đã build, một mẫu cho mỗi vai trò trang.
- `demo/`: 6 hóa đơn / 9 ảnh đánh số; tái tạo bằng `python -m invoice_ocr dataset demo`. Mẫu 06 trùng train.
- `viewers/index.html`: mở các trang xem dữ liệu, ảnh gán nhãn và registry.
- `prompts/`: prompt; `outputs/`: kết quả. Các thư mục dữ liệu không push GitHub.

**Gán nhãn**

Mở `viewers/index.html`. Khi cần gán thêm, chuẩn bị ảnh bằng `python -m invoice_ocr registry annotation --all-templates`.
Dùng `configs/registry_labeling.xml`, giữ nguyên tên ảnh. Khoanh value; anchor/context tùy chọn.
Export JSON thành `data/registry/exports/label_studio.json`, rồi chạy:

```powershell
python -m invoice_ocr registry build data/registry/exports/label_studio.json --label-studio --merge data/registry/exports/annotations.json --output registry --replace
python -m invoice_ocr registry annotation --all-templates
```

**Đồng bộ HF**

```powershell
hf auth login
python -m invoice_ocr dataset hub --repo ndkhanhus27/invoice-ocr-data
# Xem outputs/hf-sync-plan.json trước; --apply sẽ upload và xóa file managed cũ ngoài danh sách.
python -m invoice_ocr dataset hub --repo ndkhanhus27/invoice-ocr-data --apply
```

**Notebook — Kaggle/Colab GPU**

- `notebooks/registry_demo.ipynb`: đọc `demo/` lần lượt, hiện bảng/ảnh/crop và xuất ZIP; vẫn hỗ trợ upload riêng.
- `notebooks/vit_baseline.ipynb`: chỉ đo retrieval, không chạy OCR/VLM.

Cập nhật GitHub và HF trước khi chạy. Đặt secret `HF_TOKEN`; repo private thêm `GITHUB_TOKEN`
và chọn `GITHUB_ACCESS="private"` trong registry demo.
Mặc định `INPUT_MODE="demo_folder"`, tự tải `demo/` từ HF; có thể đổi sang `"upload"` hoặc `"dataset"`.
`COSINE_THRESHOLD`, `MINIMUM_MARGIN` là ngưỡng thử nghiệm, không phải xác suất.

Kiểm tra code: `python -m unittest discover -s tests -q`.
