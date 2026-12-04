# Kết quả

Chỉ ghi số đo thật trên tập **test** (khoá). Cập nhật mỗi buổi 5 hằng tuần.

## Dữ liệu

| Tập | Tổng | Tổng hợp (nhãn đầy đủ) | Ảnh thật MC-OCR (merchant, date, total) | Ảnh thật web (nhãn đầy đủ) |
|---|---|---|---|---|
| dev | 245 | 140 | 104 | 1 |
| test (khoá) | 106 | 60 | 46 | 0 |

Điểm luôn ghi **tách riêng** cho ảnh tổng hợp và ảnh thật. Chấm điểm: `python -m eval.extraction --pred-dir <dir> --split test [--source web]`.

## Extraction — tập test tổng hợp (n = 60)

| Cấu hình | Field F1 | Total exact-match | Latency p50 (s) | Chi phí / ảnh |
|---|---|---|---|---|
| A — OCR + regex | | | | |
| B — chỉ VLM | | | | |
| C — OCR + LLM | | | | |
| Hệ agent (OCR + VLM + self-check + retry) | | | | |

## Extraction — tập test ảnh thật MC-OCR (n = 46; chỉ merchant, date, total)

| Cấu hình | Field F1 (3 trường) | Total exact-match | Date accuracy |
|---|---|---|---|
| A — OCR + regex | | | |
| B — chỉ VLM | | | |
| C — OCR + LLM | | | |
| Hệ agent | | | |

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
