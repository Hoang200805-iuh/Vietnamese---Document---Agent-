# Kết quả

Chỉ ghi số đo thật trên tập **test** (khoá). Cập nhật mỗi buổi 5 hằng tuần.

## Dữ liệu

| Tập | Tổng | Tổng hợp (nhãn đầy đủ) | Ảnh thật MC-OCR (merchant, date, total) | Ảnh thật web (nhãn đầy đủ) |
|---|---|---|---|---|
| dev | 245 | 140 | 104 | 1 |
| test (khoá) | 106 | 60 | 46 | 0 |

Điểm luôn ghi **tách riêng** cho ảnh tổng hợp và ảnh thật. Chấm điểm: `python -m eval.extraction --pred-dir <dir> --split test [--source web]`.

## Extraction — tập test tổng hợp (n = 60)

| Cấu hình | Field F1 | Total exact-match | Item F1 | Hoá đơn đúng hoàn toàn | Output hỏng | Latency p50 / p95 (s) | Chi phí / ảnh |
|---|---|---|---|---|---|---|---|
| A — OCR + regex | 0.841 | 0.817 | 0.768 | 0.333 | 0 | 2.2 / 4.0 | 0 (local) |
| B — chỉ VLM (Qwen2.5-VL-3B, fp16, Colab T4) | 0.816 | 0.750 | 0.598 | 0.067 | 4 | 19.6 / 96.6 ¹ | 0 (local) |
| C — OCR + LLM (Gemini 3.5 flash-lite) | **0.935** | **0.950** | **0.800** | **0.583** | 0 | 4.0 / 7.9 | $0.00127 |
| Hệ agent (OCR + VLM + self-check + retry) | | | | | | | |

## Extraction — tập test ảnh thật MC-OCR (n = 46; chỉ merchant, date, total)

| Cấu hình | Field F1 (3 trường) | Merchant F1 | Date F1 | Total exact-match | Output hỏng | Latency p50 / p95 (s) |
|---|---|---|---|---|---|---|
| A — OCR + regex | 0.840 | 0.711 | **0.933** | 0.783 | 0 | 2.2 / 4.5 |
| B — chỉ VLM | 0.712 | 0.658 | 0.833 | 0.587 | 8 | 11.1 / 95.0 ¹ |
| C — OCR + LLM | **0.894** | **0.778** | 0.923 | **0.978** | 0 | 3.6 / 6.9 |
| Hệ agent | | | | | | |

¹ Latency của B đo trên Colab T4, còn A và C đo trên RTX 3060 Laptop (OCR) cộng Gemini API, nên chỉ so được tương đối. p95 của B ~95 s là do các ảnh lỗi fp16 sinh hết 2048 token (xem "Tuần 2").

## Tuần 2 — so sánh 3 baseline (test)

Bảng đầy đủ (F1 từng trường, token, top-5 lỗi kèm ví dụ): `outputs/reports/week2_test.md`, sinh bằng `python scripts/report_baselines.py --split test`. Cấu hình từng baseline: `eval/configs/baselines.yaml`.

### F1 từng trường — tổng hợp (n = 60)

| Trường | A | B | C |
|---|---|---|---|
| merchant | 0.933 | 0.948 | **0.983** |
| date | **0.947** | 0.845 | 0.932 |
| subtotal | 0.821 | 0.646 | **0.909** |
| discount | 0.963 | 0.963 | **1.000** |
| total | 0.883 | 0.776 | **0.958** |
| payment_method | 0.945 | 0.436 | **0.968** |
| category | 0.983 | 0.638 | **1.000** |
| items.name | 0.786 | 0.896 | **0.924** |
| items.qty | 0.830 | 0.896 | **0.949** |
| items.unit_price | 0.827 | 0.725 | **0.897** |
| items.line_total | 0.830 | 0.809 | **0.943** |

### 5 lỗi hay gặp nhất (số hoá đơn bị lỗi trên 106 hoá đơn test)

**A — OCR + regex**
1. items: bỏ sót dòng món (28). Luật tách dòng không bắt được món tên dài xuống dòng hoặc dòng có số lượng ở cột lệch.
2. total: bỏ trống (19; 10 ở MC-OCR). Nhãn "Tổng cộng" bị OCR đọc sai hoặc in kiểu khác, nên regex không khớp.
3. merchant: sai tên (17; 13 ở MC-OCR). Lấy nhầm dòng địa chỉ hoặc slogan, hoặc OCR sai dấu ("PHỐ MỎ" thành "PHÓ MÔ").
4. items: sai tên món (11). Lỗi dấu của VietOCR truyền thẳng vào kết quả.
5. date: bỏ trống (8). Định dạng ngày lạ hoặc OCR dính ký tự.

**B — chỉ VLM**
1. items: sai số lượng hoặc đơn giá (27). Model tự điền đơn giá khi hoá đơn không in, hoặc lệch cột.
2. category: sai danh mục (19). Model 3B không theo đúng tập nhãn danh mục trong prompt.
3. items: sai thành tiền dòng (19).
4. subtotal: điền khi hoá đơn không in (17). Model tự tính thay vì để trống theo quy ước gán nhãn.
5. payment_method: bỏ trống (15).
- Ngoài ra có **12/106 output hỏng** (31/245 ở dev). Model sinh toàn chuỗi `!!!!…` đến hết 2048 token. Đây là lỗi tràn số fp16 đã biết của Qwen2.5-VL: T4 không có bf16 nên phải chạy fp16. Lỗi này thuộc môi trường chạy, không phải do model đọc sai, nhưng vẫn tính vào điểm vì đó là kết quả thật của cấu hình này. Ngoài ra 20/106 output gốc dùng sai tên khoá và phải đổi qua `coerce_receipt`.

**C — OCR + LLM**
1. items: sai số lượng hoặc đơn giá (17). Model tự điền `unit_price = line_total ÷ qty` khi hoá đơn không in đơn giá, trái với quy ước gán nhãn.
2. merchant: sai tên (11; 10 ở MC-OCR). Lỗi dấu từ OCR, LLM không sửa được.
3. items: sai tên món (7). Cũng là lỗi dấu từ OCR.
4. date: sai ngày (5).
5. subtotal: điền khi hoá đơn không in (4).

### Ghi chú về cách đo

- **Sửa nhãn MC-OCR.** Có 2 nhãn total bị gõ sai (`data/mcocr_label_fixes.json`, có ghi lý do). Hai lỗi này được phát hiện vì A và C cùng ra một giá trị khác nhãn. Cách phát hiện như vậy có thiên lệch: nhãn sai ở những chỗ cả A và C cùng sai sẽ không bị lộ ra.
- **B chạy bằng transformers (fp16, không lượng tử hoá) trên Colab T4**, không qua Ollama GGUF trên máy local. Lý do: Ollama CUDA bị crash với driver 546.92; backend Vulkan cho output sai lệch (F1 0.31 so với 0.91 trên 8 ảnh dev); còn transformers chạy trên GPU local thì GPU bị kẹt ở P8, khoảng 90 s mỗi ảnh. Vì vậy số liệu này không giống hệt bản Q4_K_M.
- **Không chỉnh prompt hay luật trên test.** Mọi điều chỉnh ở tuần 3 chỉ làm trên dev (đã có đủ dự đoán B và C cho dev).

### Mốc quyết định

Baseline tốt nhất là **C**, đạt field F1 0.935 trên ảnh tổng hợp, **trên ngưỡng 0.9**. Theo kế hoạch, cần **nâng mục tiêu** cho hệ agent: field F1 ≥ 0.95 trên ảnh tổng hợp, item F1 ≥ 0.90 và merchant F1 ≥ 0.85 trên MC-OCR. Phần dư địa lớn nhất là items (C chỉ đạt item F1 0.800) và merchant trên ảnh thật (0.778). Không cần rà lại nhãn vì không có baseline nào dưới 0.5.

B kém C ở hầu hết các trường. Riêng items.name (0.896, so với 0.786 của A) cho thấy VLM đọc dấu tiếng Việt tốt hơn OCR. Đây là lý do nên dùng VLM làm bước đối chiếu hoặc sửa tên trong hệ agent, thay vì làm bộ trích xuất chính.

## Retrieval (recall@5)

| Chế độ | Recall@5 |
|---|---|
| BM25 | |
| Dense | |
| Hybrid | |

## Q&A (answer accuracy)

| Loại câu | Số câu | Accuracy |
|---|---|---|
| Tra cứu | | |
| Tính toán | | |
| Ngữ nghĩa | | |

## Nhật ký

- Tuần 1: khung repo + Docker (Postgres, Qdrant, Langfuse); 200 hoá đơn tổng hợp + 1 ảnh thật có nhãn; schema Pydantic; chia dev/test 141/60; `eval/extraction.py` (self-test = 1.0 trên dev và test); 49 unit test pass. Bổ sung 150 ảnh thật MC-OCR 2021 (nhãn một phần), eval hỗ trợ nhãn một phần; 53 unit test pass.
- Tuần 2: pipeline OCR (PaddleOCR + VietOCR, có cache); 3 baseline: A regex, B Qwen2.5-VL-3B (Colab T4 fp16), C OCR + Gemini 3.5 flash-lite (structured output, cache); `scripts/report_baselines.py` sinh bảng so sánh và top-5 lỗi. Kết quả trên test: C dẫn đầu (F1 0.935 tổng hợp / 0.894 MC-OCR), A 0.841 / 0.840, B 0.816 / 0.712 (12/106 output hỏng do tràn fp16). Sửa 2 nhãn total MC-OCR. 74 unit test pass.
