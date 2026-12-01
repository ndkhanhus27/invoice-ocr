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

`python -m invoice_ocr template prepare` tạo `groundtruth/templates.csv`: mỗi hóa đơn
một dòng, chỉ trang đầu dùng nhận diện ViT. Bạn gán `template_id`; chạy lại giữ nhãn đã gán.
Lệnh này không train model hoặc di chuyển ảnh.

Một split chung cho ViT, registry và extraction: `template split --seed 42` xem kế hoạch;
thêm `--apply` để chuyển ảnh/PDF, nhãn, cache và staging HF. Chạy qua `python -m invoice_ocr`.
Chia theo template và chống trùng nội dung: tối thiểu 2 train + 1 valid + 1 test;
nhóm dưới 4 hóa đơn độc lập vào reference, không tính benchmark chính.
Reference registry chỉ chọn từ train cho các nhóm benchmark. Valid dùng điều chỉnh;
test chỉ chấm cuối. `template review` tạo lại HTML. Nếu chuyển bị ngắt, chạy lại
`template split --apply` để tiếp tục; không chỉnh dữ liệu khi đang chuyển.

## Molab

Demo registry: mở `notebooks/registry_demo.ipynb` trên Kaggle/Colab GPU, bật Internet,
thêm secrets `GITHUB_TOKEN`, `HF_TOKEN`. Push code trước và upload
`groundtruth/registry_pilot/registry_v2` lên đúng đường dẫn đó trong HF dataset private.
Chạy các cell theo thứ tự: tải code/data → ViT gallery train → retrieval → căn chỉnh/ROI →
Qwen2.5-VL-3B FP16 → JSON/HTML/ZIP. Model chỉ chạy trên cloud; không cài dependencies GPU local.
Chọn hóa đơn bằng `DOCUMENT_ID` (mặc định valid ALTRUCK). Các nhóm chưa có reference đúng
loại trang hoặc căn chỉnh thất bại dùng VLM toàn trang; trường thiếu ROI cũng đọc toàn trang.
ROI được đọc trước và giá trị hợp lệ được khóa. VLM toàn trang chỉ bổ sung trường còn thiếu
và items. Trường sai định dạng được thử lại một lần; vẫn lỗi thì null/[] và đánh dấu review,
không tự đoán ngày hoặc đổi kiểu số. Raw output và lỗi từng trường nằm trong ZIP.
Ngưỡng retrieval chưa hiệu chỉnh, kết quả là demo và cần review. Tải ZIP/log trước khi session hết.

Baseline ViT: `notebooks/vit_baseline.ipynb` tự đọc secret/biến môi trường `GITHUB_TOKEN`
(repo private) và `HF_TOKEN`; không hỏi nhập token, không lưu token vào kết quả.
Giữ trọng số ViT-B/16; train làm gallery, valid làm query; mặc định chưa dùng test/reference.
Local: cài `requirements/vit.txt`, chạy `python -m invoice_ocr template embed`, rồi
`python -m invoice_ocr template evaluate`. Kết quả ở `outputs/vit-baseline/`: embedding,
Recall@1/5, CSV nhận nhầm và HTML có ảnh. Dùng thư mục output mới khi chạy lại.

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
| `data_split/` | PDF chia train/valid/test/reference |
| `data/` | Ảnh từng trang dùng cho model và review |
| `groundtruth/annotations/`, `groundtruth/reviewed/` | Nhãn đang review / nhãn đã duyệt |
| `groundtruth/templates.csv`, `templates.html` | Nhóm và split chung / trang xem ảnh |
| `outputs/labeling/generate/`, `outputs/labeling/verify/` | Cache model gán nhãn / kiểm tra |
| `outputs/` | Kết quả benchmark cũ và logs/local |
| `tmp/hf-dataset/` | Bản staging upload HF, không sửa nhãn ở đây để review |

Nhãn chính đã chuyển sang v4 trực tiếp, không backup. Dữ liệu HF cũ được chuyển
trong bộ nhớ khi benchmark. Prediction v3 cần chạy lại; cache API khác prompt cần
output mới hoặc `--overwrite`. Không commit dữ liệu, `.env`, token hay checkpoint.
Split random cũ đã thay bằng split theo template; kết quả benchmark cũ ở outputs chỉ để đối chiếu.

## Kiểm thử

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -t .
```

Test dùng mock, không tải/chạy model thật.
