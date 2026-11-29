# Invoice OCR

Trích xuất ảnh hóa đơn → JSON `invoice-v4`; gán nhãn, review và chấm điểm.
Schema gồm thông tin hóa đơn, PO, currency, items và totals; đã bỏ toàn bộ nhóm xe.

## Local

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements/local.txt -e .
```

Trong venv, chạy `python -m invoice_ocr label review` để review;
`python -m invoice_ocr label export --split valid` để xuất nhãn đã duyệt.
Chuẩn bị PDF/gán nhãn API cần `pip install -r requirements/labeling.txt`.
Cấu hình mẫu ở `configs/`; dùng `--help` cho từng lệnh.

## Molab

Push code lên GitHub, import `notebooks/molab_gemma4.ipynb` rồi chạy các cell từ trên xuống.
Notebook tự lấy code và full dataset HF private; nhập token qua ô ẩn/secret.
Model `google/gemma-4-31B-it` bản gốc BF16 chạy bằng Transformers, Linux Python ≥3.12;
script yêu cầu CUDA BF16 và ≥80 GiB VRAM trống. `limit=3` để thử, `limit=0` chấm hết reviewed.
Log/kết quả ở `invoice-results/<run-id>/`; tải ZIP về trước khi runtime reset.

## Thư mục

| Thư mục | Nội dung |
| --- | --- |
| `src/invoice_ocr/` | Contract, extraction, labeling, review, benchmark, evaluation, storage |
| `scripts/`, `notebooks/` | Bootstrap Molab, setup GPU, chia dataset |
| `configs/`, `requirements/`, `prompts/`, `tests/` | Cấu hình, dependency, prompt, kiểm thử |
| `Invoice High Accuracy v2/` | Tài liệu nguồn ban đầu |
| `data_split/` | PDF chia train/valid/test |
| `data/` | Ảnh từng trang dùng cho model và review |
| `groundtruth/annotations/`, `groundtruth/reviewed/` | Nhãn đang review / nhãn đã duyệt |
| `outputs/labeling/generate/`, `outputs/labeling/verify/` | Cache model gán nhãn / kiểm tra |
| `outputs/` | Kết quả benchmark cũ và logs/local |
| `tmp/hf-dataset/` | Bản staging upload HF, không sửa nhãn ở đây để review |

Nhãn chính đã chuyển sang v4 trực tiếp, không backup. Dữ liệu HF cũ được chuyển
trong bộ nhớ khi benchmark. Prediction v3 cần chạy lại; cache API khác prompt cần
output mới hoặc `--overwrite`. Không commit dữ liệu, `.env`, token hay checkpoint.

## Kiểm thử

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -t .
```

Test dùng mock, không tải/chạy model thật.
