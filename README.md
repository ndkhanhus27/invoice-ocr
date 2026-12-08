# Invoice OCR — demo 5 nhóm

ViT gốc → mean cosine theo nhóm → registry → OCR định vị/crop → Qwen trích xuất JSON.
Không train model. Dữ liệu: 20 train, 9 test độc lập; thêm 2 smoke test có leakage.

**Thư mục**

- `data/documents/`: ảnh theo hóa đơn; `data/splits/`: danh sách train/test và cờ leakage.
- `data/registry/`: ảnh gán Label Studio, mapping, export; reference lấy từ train.
- `registry/`: config và ảnh reference đã build, một mẫu cho mỗi vai trò trang.
- `prompts/`: prompt; `outputs/`: kết quả. Các thư mục dữ liệu không push GitHub.

**Gán nhãn**

Mở `data/registry/index.html`, upload ảnh trong `data/registry/images/` vào Label Studio.
Dùng `configs/registry_labeling.xml`, giữ nguyên tên ảnh. Khoanh value; anchor/context tùy chọn.
Export JSON thành `data/registry/exports/label_studio.json`, rồi chạy:

```powershell
python -m invoice_ocr registry annotation --export data/registry/exports/label_studio.json --output data/registry/exports/new_annotations.json
python -m invoice_ocr registry build data/registry/exports/new_annotations.json --merge data/registry/exports/annotations.json --output registry --replace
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

- `notebooks/registry_demo.ipynb`: chạy đủ luồng, xuất log/crop/JSON/ZIP.
- `notebooks/vit_baseline.ipynb`: chỉ đo retrieval, không chạy OCR/VLM.

Cập nhật GitHub và HF trước khi chạy. Đặt secret `HF_TOKEN`; repo private thêm `GITHUB_TOKEN`
và chọn `GITHUB_ACCESS="private"` trong registry demo.
Chọn `DOCUMENT_ID` từ `data/splits/test.jsonl`; chỉ bật `ALLOW_LEAKAGE` cho smoke test.
`COSINE_THRESHOLD`, `MINIMUM_MARGIN` là ngưỡng thử nghiệm, không phải xác suất.

Kiểm tra code: `python -m unittest discover -s tests -q`.
