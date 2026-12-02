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
Reference registry chỉ chọn từ train cho các nhóm benchmark. Valid dùng điều chỉnh; test chỉ chấm cuối.
Split seed 42 bổ sung phủ biến thể một trang/nhiều trang trong train bằng đổi train-valid,
giữ nguyên test và các reference registry đã gán. Nhóm chỉ có một mẫu của biến thể vẫn
chưa có mẫu độc lập để đánh giá biến thể đó; cần thêm dữ liệu.
`template review` tạo lại HTML. Nếu chuyển bị ngắt, chạy lại
`template split --apply` để tiếp tục; không chỉnh dữ liệu khi đang chuyển.

## Molab

Demo đầy đủ trên `notebooks/registry_demo.ipynb` (Kaggle/Colab GPU + Internet).
Luồng: ViT trang đầu → reference theo single/first/middle/last → tương quan context →
OCR từ chung hiệu chỉnh vị trí → crop ảnh gốc → Qwen đọc crop → bổ sung trường thiếu/items toàn hóa đơn.
OCR: PP-OCRv5 mobile, cloud CPU; VLM: Qwen2.5-VL-3B original FP16, GPU.
Không có registry/vùng tin cậy → VLM toàn trang. Không retry; trường sai định dạng giữ null/[] để review.
Đây là triển khai mở rộng từ https://arxiv.org/abs/1910.10037, không tái hiện nguyên bản.
Ngưỡng retrieval/localization chưa hiệu chỉnh, không phải xác suất; cần đo valid trước khi triển khai.

Gán mới bằng Label Studio Docker (không cần chạy model local):

```powershell
python scripts/prepare_registry_pilot.py --all-templates --include-reference --fresh --output-dir groundtruth/registry_full
```

Dùng `configs/registry_labeling.xml` trong project mới. Upload ảnh ở `groundtruth/registry_full/images/`
(chia mỗi lần dưới 100 file). Tên ảnh tự mang template/document/page/role; không nhập metadata bằng tay.
Chỉ khoanh 10 trường cố định hiện có trên ảnh: company_name, bill_to, ship_to, invoice_id, date,
purchase_order, currency, totals.subtotal, totals.taxes, totals.total_payment.

- `value`: bắt buộc nếu trường có trên ảnh; bao đủ giá trị và dấu/ký hiệu tiền nếu có, không bao nhãn.
- `anchor`: tùy chọn; nhãn cố định gần giá trị, cùng tên field. `anchor_text` có thể để trống.
- `context`: tùy chọn; vùng lớn chứa cả value và nhãn lân cận; hệ thống tự mở rộng nếu không gán.
- Có nhiều value cùng field: nối anchor → value bằng `anchor_for`, context → value bằng `context_for`.
- Trường không xuất hiện: bỏ qua. Trang chỉ có items: Submit không bbox; VLM toàn trang đọc items.
- Không gán nhóm xe. Đừng nhầm Parts Order với Customer PO, tiền thuế với mã số thuế.

Xuất **JSON đầy đủ**, sau đó gắn metadata và build (output registry phải trống):

```powershell
python scripts/prepare_registry_pilot.py --output-dir groundtruth/registry_full --export EXPORT.json
python scripts/build_registry_pilot.py groundtruth/registry_full/export_with_metadata.json --output groundtruth/registry_full/registry
```

Registry schema 2: `<template>/config.json` chứa danh sách reference từng trang, bbox chuẩn hóa,
anchor/context tùy chọn, metadata/hash; ảnh tham chiếu PNG kèm crop review. Mở `registry/review.html` kiểm tra.
Không cần OCR lúc build; OCR reference/query cache theo pixel và phiên bản model khi chạy trên cloud.
Upload thư mục registry đã build tới HF `groundtruth/registry_full/registry`; push code tới GitHub.
Notebook đọc secrets `HF_TOKEN`, `GITHUB_TOKEN` (private); public dùng `GITHUB_ACCESS="public"`.
Chọn `DOCUMENT_ID` từ valid, khác hóa đơn reference. Nhóm reference hiếm nằm ngoài benchmark chính.
Notebook hiện cấu hình thử ALS single `4bbf23dfeefcb0bcb09c`, với `REFERENCE_SMOKE_TEST=True`
và registry ở `groundtruth/registry_full/single_demo/registry`. Đây là test chính ảnh reference,
không phải benchmark; đổi flag thành False để chạy valid độc lập theo hướng dẫn trên.
Cell chạy model hiển thị ngay từng bước: ảnh → ViT → bbox registry → chữ OCR → crop →
raw VLM theo trường → bổ sung toàn trang → JSON và nguồn từng trường. Các cell Review chỉ
đọc lại artifacts, không chạy lại model; prompt/raw và kết quả từng bước đều nằm trong ZIP.
Cell cài đặt cloud gỡ nhóm LangChain tùy chọn gây xung đột API với PaddleX 3.3, kiểm tra
import OCR/JSON decoder. OCR đọc thử trang đầu trước ViT/VLM; lỗi môi trường sẽ dừng rõ ràng.
VLM demo sinh token theo JSON Schema từng lượt; giữ nguyên raw, không ép kiểu hậu xử lý hay
điền đáp án. Ràng buộc định dạng không bảo đảm nội dung đúng; vẫn cần kiểm tra crop và review.
Prompt yêu cầu VLM tự chuyển ngày rõ ràng sang ISO và xuất số đúng kiểu, giữ ID/PO dạng chuỗi.
Schema cho decoder dùng `anyOf` để giữ pattern ngày/currency khi cho phép null; cell cài đặt
chạy kiểm tra decoder thật trước model. Không chuẩn hóa hay ép kiểu giá trị bằng Python.
`COMPARE_FULL_PAGE=True` thêm baseline độc lập. ZIP chứa prompt/raw/trace/crop/overlay; chưa tự chấm điểm.
Tải ZIP/log trước khi session hết. Không cần khớp kích thước ảnh; ảnh cong/méo phối cảnh mạnh cần kiểm tra.
MVP ưu tiên scan đẹp, đầu vào là các trang đã gom và sắp thứ tự đúng trong một hóa đơn.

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
