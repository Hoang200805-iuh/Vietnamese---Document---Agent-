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

## Tuần 3 — Extractor agent (ĐANG CHẠY: số trên test chưa có)

Agent LangGraph: `ocr → extract (ẢNH + văn bản OCR → Gemini 3.5 flash-lite) → validate (Pydantic + tổng = Σ dòng − giảm giá)
→ retry kèm thông báo lỗi (≤ 2 lần) → classify → save (Postgres)`. Code: `app/agents/graph.py`, `app/agents/extractor.py`.
Hết lỗi kiểm tra sau mọi lần thử -> giữ lần thử ít lỗi nhất, đánh dấu `needs_review` (không tự sửa số cho khớp).

Số trên **dev** (245 hoá đơn — dùng để chỉnh prompt/luật, KHÔNG phải số báo cáo). Lượt chạy test dừng ở 44/106 ảnh
vì hết quota miễn phí của Gemini (500 lời gọi/ngày/model); chạy tiếp bằng `python scripts/run_agent.py --split test --workers 1`.

| Cấu hình (dev) | Field F1 | Total exact-match | Item F1 | Lời gọi / ảnh | Cần người kiểm tra |
|---|---|---|---|---|---|
| C — OCR + LLM (tuần 2) | 0.927 tổng hợp / 0.880 MC-OCR | 0.957 / 0.894 | 0.757 | 1 | – |
| Agent: chỉ OCR, không retry | 0.932 | 0.935 | 0.807 | 1 | 51 |
| Agent: chỉ OCR + retry | 0.934 | 0.931 | 0.827 | 1.36 | 36 |
| Agent: ảnh + OCR, không retry | 0.987 | 0.967 | 0.977 | 1 | 14 |
| **Agent: ảnh + OCR + retry** | **0.988** (0.994 tổng hợp / 0.893 MC-OCR) | **0.971** | **0.980** | 1.07 | 7 |

- Gửi kèm ảnh là yếu tố chính (F1 0.93 → 0.99, item F1 0.81 → 0.98): ảnh sửa dấu tiếng Việt của OCR và giúp model
  không tự tính đơn giá khi hoá đơn không in (lỗi số 1 của C).
- Retry đóng góp nhỏ: 11/245 hoá đơn phải thử lại, 4 hoá đơn được sửa đúng. Ở cấu hình chỉ OCR, retry còn làm total
  exact-match giảm nhẹ (0.935 → 0.931): sửa đúng 1 total nhưng làm hỏng 2 total vốn đúng (synth_0001, synth_0140) —
  dòng món bị OCR đọc sai, model đổi total cho khớp phép tính sai dù prompt dặn không sửa số chỉ để khớp.
- Luật làm tròn: siêu thị VN làm tròn số tiền phải trả (420.750 → 421.000; 196.081 → 196.100). Kiểm tra tổng chấp nhận
  total = (tiền hàng − giảm giá) làm tròn tới 100đ/1.000đ -> số hoá đơn bị đánh dấu sai giảm 10 → 7 (dev).
- Nhãn MC-OCR: phần lớn "lỗi merchant" là nhãn gốc sai (nhãn "THE COFFEE HQUSE", "Vit Commerce", chỉ "Xuân"...), agent
  đọc đúng. Không sửa nhãn cho khớp agent.
- Trùng ảnh: `mcocr_145014ykqth` (test) giống hệt từng byte `mcocr_145013xczvp` (dev); 2 cặp trùng trong dev. Khi báo cáo
  test sẽ ghi thêm điểm MC-OCR bỏ ảnh trùng.
- Postgres: 245 hoá đơn dev + 1.254 dòng món trong `public.receipts` / `public.receipt_items`.

## Tuần 4 — Retrieval (recall@5, test)

Kho hỏi đáp: 140 hoá đơn tổng hợp của dev (8–11/2026, 23 cửa hàng), 2 bản: `qa_agent` (agent trích xuất) và `qa_gold`
(nhãn gốc). Bộ câu hỏi `data/qa_questions.jsonl` (sinh bằng `scripts/make_qa.py`, đáp án tính từ nhãn): 60 câu,
**51 test** (16 tra cứu, 19 tính toán, 16 ngữ nghĩa) + 9 dev. Recall@5 chấm trên 32 câu tra cứu + ngữ nghĩa của test
(`python -m eval.retrieval --split test`); recall của 1 câu = |liên quan ∩ top-5| / min(5, số hoá đơn liên quan).

| Chế độ | Tra cứu (16) | Ngữ nghĩa (16) | Tất cả (32) |
|---|---|---|---|
| BM25 (vector thưa, IDF của Qdrant) | **0.917** | 0.478 | 0.697 |
| Dense (bge-m3, fp16) | 0.818 | **0.716** | 0.767 |
| Hybrid (RRF k = 60) | 0.901 | 0.694 | **0.797** |

- Hybrid hơn BM25 **+0.10 tổng**, gần như toàn bộ nhờ câu ngữ nghĩa (+0.22): "đồ uống có cồn", "đồ vệ sinh cá nhân"
  không trùng chữ với "Bia lon", "Kem đánh răng". Câu tra cứu có tên cửa hàng/món cụ thể thì BM25 đã đủ (0.917).
- Ở câu ngữ nghĩa, hybrid vẫn thua dense (0.694 vs 0.716): RRF cho BM25 trọng số ngang dense nên kéo kết quả xuống.
  KHÔNG chỉnh trọng số trên test; dev chỉ có 6 câu tìm kiếm, quá ít để chỉnh — cần thêm câu dev trước.
- `qa_agent` và `qa_gold` cho cùng recall sau khi chuẩn hoá tên cửa hàng (xem dưới).
- RRF tự tính phía client: `Fusion.RRF` của Qdrant xếp các điểm hoà ngẫu nhiên -> top-5 khác nhau giữa 2 lần chạy.

**Chuẩn hoá tên cửa hàng.** Agent đọc 23 cửa hàng thành 27 chuỗi khác nhau ("SIÊU THỊ MINI AN PHÚ", "Bún Bò Huế 0 Thoa",
"Bảy Hiển", "QUÁN LẦU BẾP LỪA") -> `GROUP BY merchant` tách 1 cửa hàng thành nhiều nhóm và câu "cửa hàng chi nhiều nhất"
sai. Phát hiện khi soi dữ liệu trong kho (chưa chạy Q&A, chưa chỉnh prompt nào). Sửa ở tầng lưu trữ: `merchant_raw` giữ
tên như đọc được, `merchant` = tên chuẩn (gom bỏ dấu, độ giống ≥ 90%, lấy cách viết nhiều nhất) -> đúng 23 cửa hàng.

## Q&A (answer accuracy) — CHƯA CHẠY (chờ quota Gemini)

Analyst agent (`app/agents/analyst.py`): 1 lời gọi LLM vừa chọn tool vừa viết SQL / truy vấn tìm kiếm, tool chạy,
1 lời gọi LLM trả lời kèm id hoá đơn (id không có trong kết quả tool bị loại). Tool SQL (`app/db/sql_tool.py`):
sqlglot chỉ cho 1 câu SELECT trên `receipts`, `receipt_items`, chặn hàm hệ thống, tự thêm LIMIT; chạy bằng user
`docai_ro` chỉ có quyền SELECT, read-only, timeout 3 s (19 test, gồm cả trường hợp vượt qua lớp ứng dụng).
Chấm: `python -m eval.qa --split test [--schema qa_gold] [--judge]`.

| Loại câu | Số câu | Accuracy (kho agent) | Accuracy (kho nhãn gốc) |
|---|---|---|---|
| Tra cứu | 16 | | |
| Tính toán | 19 | | |
| Ngữ nghĩa | 16 | | |

## Tuần 5 — Gemini API so với model mở tự host (test, n = 106)

Cùng prompt Baseline C (c-v1), cùng văn bản OCR; chỉ đổi model (`LLM_PROVIDER` / `--method ollama`).
Cấu hình: `eval/configs/week5.yaml`; báo cáo đầy đủ: `outputs/reports/week5_test.md`.

| Model | Field F1 tổng hợp (n=60) | Item F1 | Total EM tổng hợp / MC-OCR | Field F1 MC-OCR (n=46) | Output sai schema | Latency p50 / p95 | Chi phí / ảnh |
|---|---|---|---|---|---|---|---|
| Gemini 3.5 flash-lite (API) | **0.935** | **0.800** | **0.950** / 0.978 | **0.894** | 0 | 4.0 / 7.9 s | $0.00127 |
| Qwen2.5-7B-Instruct Q4_K_M (Ollama, **CPU**) | 0.724 | 0.180 | 0.883 / 0.978 | 0.890 | 4 | 50.7 / 122.1 s | $0 (tiền API) |

- **Trên 3 trường của ảnh thật (merchant, date, total) hai model gần như ngang nhau** (0.890 so với 0.894, total EM
  bằng nhau 0.978). Khoảng cách nằm ở **dòng món**: Qwen thường bỏ đơn giá ở dòng số lượng 1, sai dấu tên món, và tự
  điền subtotal khi hoá đơn không in (53 hoá đơn sai số lượng / đơn giá so với 17 của Gemini).
- 4 output sai schema của Qwen: `payment_method = "CK ngân hàng"` (thay vì `bank_transfer`, 2 lần) và ngày không tồn
  tại (`2026-19-19`, `2026-18-07`). Schema gửi cho 2 model như nhau (giá trị liệt kê nằm trong mô tả trường, không
  phải enum ràng buộc) — Gemini tuân thủ, Qwen 7B thì không.
- **Latency của Qwen là trên CPU, không đại diện cho GPU**: runner CUDA của Ollama 0.40.21 lỗi "device kernel image is
  invalid" với driver NVIDIA 546.92 (RTX 3060 Laptop 6 GB), backend Vulkan cho kết quả sai. Cần driver mới hơn để đo GPU.
- Kết luận: với khối lượng demo, Gemini rẻ (~$1.3 / 1000 hoá đơn), nhanh và chính xác hơn rõ ở dòng món → dùng API.
  Model tự host chỉ đáng cân nhắc khi dữ liệu không được rời máy, và khi đó nên giữ trường quan trọng
  (total, date, merchant) — chỗ Qwen 7B đã ngang Gemini — và chấp nhận item kém hơn, hoặc thêm bước self-check như agent.

### Hướng 1: Qwen2.5-7B + vòng self-check của agent + schema chặt (test, chạy trên Colab T4)

Prompt của agent (e-v1, bỏ các câu về ảnh vì Qwen chỉ đọc văn bản OCR), schema ràng buộc enum cho
payment_method / category và mẫu ngày. Lời gọi model chạy trên Colab T4 (`colab/agent_ollama.ipynb`), cache mang về
và chấm điểm trên máy bằng `scripts/run_agent.py --provider ollama --cache-only` (cùng OCR, cùng code eval).

| Cấu hình | F1 tổng hợp | Item F1 | Total EM tổng hợp / MC-OCR | F1 MC-OCR | Output sai schema | Lời gọi / ảnh | Cần kiểm tra |
|---|---|---|---|---|---|---|---|
| Gemini, prompt C | **0.935** | **0.800** | 0.950 / **0.978** | **0.894** | 0 | 1 | – |
| Qwen, prompt C | 0.724 | 0.180 | 0.883 / **0.978** | 0.890 | 4 | 1 | – |
| Qwen + agent, schema chặt, không retry | 0.736 | 0.092 | **0.950** / 0.957 | 0.879 | **0** | 1 | 39 |
| Qwen + agent, schema chặt, retry ≤ 2 | 0.731 | 0.114 | **0.950** / 0.913 | 0.861 | **0** | 1.57 | 17 |

Latency lời gọi Qwen trên T4: p50 7.7 s, p95 22.2 s / lời gọi (CPU: ~57 s) — vẫn chậm hơn Gemini (~3.5 s).

- **Schema chặt có tác dụng rõ**: hết output sai schema (4 → 0), total EM trên ảnh tổng hợp lên bằng Gemini
  (0.883 → 0.950), payment_method 0.800 → 0.876, category 0.948 → 0.983.
- **Dòng món tệ hơn** (item F1 0.180 → 0.092): prompt của agent dặn "chỉ điền đơn giá khi hoá đơn in", Qwen hiểu
  thành bỏ trống gần hết (unit_price F1 0.404 → 0.292). Prompt viết cho Gemini không chuyển nguyên sang model nhỏ.
- **Retry làm hại trên ảnh thật**: total EM MC-OCR 0.957 → 0.913 — sửa đúng 1 total nhưng làm hỏng 3 total đang đúng
  (vd. mcocr_145013jyghf 53000 → 77000, mcocr_145014yworm 33 212 050 → 33 182 050): dòng món OCR đọc thiếu/sai,
  self-check báo lệch, model **đổi total cho khớp phép cộng sai** dù prompt cấm. Cùng hiện tượng đã thấy ở Gemini
  khi không có ảnh (tuần 3), nhưng nặng hơn với model yếu. Self-check chỉ an toàn khi model đọc lại được nguồn
  (ảnh) để kiểm chứng; với model chỉ có văn bản, nên dùng kết quả kiểm tra để **gắn cờ cần người duyệt** thay vì retry.
- Kết luận: thay Gemini bằng Qwen 7B qua prompt + schema + retry **không thu hẹp được khoảng cách** (0.73 so với
  0.935). Muốn bỏ API cần hướng 2 (fine-tune trên dữ liệu tổng hợp) hoặc VLM đủ mạnh đọc thẳng ảnh.

### Observability (Langfuse, dev: 245 request của Extractor agent)

| Bước | p50 | p95 | TB / request |
|---|---|---|---|
| Lời gọi Gemini (extract_llm) | 3.49 s | 20.51 s | 7.15 s |
| OCR (PaddleOCR + VietOCR) | 2.73 s | 5.57 s | 3.11 s |
| validate, finalize, classify, save | < 0.01 s | < 0.01 s | < 0.01 s |

Chi phí TB $0.00171 / hoá đơn (p95 $0.00332; tăng so với C vì gửi kèm ảnh và có retry). Bước chậm nhất là lời gọi LLM;
p95 cao do chờ thử lại khi API báo 503. Giảm bằng: gọi song song OCR với tải ảnh lên model, thu nhỏ ảnh (đang 1600 px),
và retry khi 503 với thời gian chờ ngắn hơn.

## Nhật ký

- Tuần 1: khung repo + Docker (Postgres, Qdrant, Langfuse); 200 hoá đơn tổng hợp + 1 ảnh thật có nhãn; schema Pydantic; chia dev/test 141/60; `eval/extraction.py` (self-test = 1.0 trên dev và test); 49 unit test pass. Bổ sung 150 ảnh thật MC-OCR 2021 (nhãn một phần), eval hỗ trợ nhãn một phần; 53 unit test pass.
- Tuần 2: pipeline OCR (PaddleOCR + VietOCR, có cache); 3 baseline: A regex, B Qwen2.5-VL-3B (Colab T4 fp16), C OCR + Gemini 3.5 flash-lite (structured output, cache); `scripts/report_baselines.py` sinh bảng so sánh và top-5 lỗi. Kết quả trên test: C dẫn đầu (F1 0.935 tổng hợp / 0.894 MC-OCR), A 0.841 / 0.840, B 0.816 / 0.712 (12/106 output hỏng do tràn fp16). Sửa 2 nhãn total MC-OCR. 74 unit test pass.
- Tuần 3 (đang chạy): Extractor agent LangGraph (ảnh + OCR → Gemini, self-check tổng, retry ≤ 2, phân loại danh mục,
  lưu Postgres). Dev: F1 0.988, total EM 0.971, item F1 0.980 (C: 0.927 / 0.957 / 0.757 trên tổng hợp). Ablation dev:
  ảnh là yếu tố chính, retry +0.001 F1. Test dừng ở 44/106 do hết quota Gemini free tier.
- Tuần 4 (đang chạy): 60 câu Q&A (51 test) sinh từ nhãn; retriever BM25 / bge-m3 / hybrid trên Qdrant: recall@5 test
  0.697 / 0.767 / 0.797; tool SQL chỉ đọc 2 lớp; Analyst agent + API FastAPI (/upload, /chat, /health); chuẩn hoá tên
  cửa hàng. Q&A accuracy chờ quota. 113 unit test pass.
- Tuần 5: client LLM chung interface (`LLM_PROVIDER=gemini|ollama`); tracing Langfuse (trace / request, span / node,
  token + chi phí / lời gọi LLM) + `scripts/langfuse_report.py`; CI GitHub Actions (pytest + Postgres + eval tập con
  phát lại output đã ghi); Qwen2.5-7B Q4 trên CPU: F1 0.724 tổng hợp / 0.890 MC-OCR so với Gemini 0.935 / 0.894.
  Sửa: VietOCR không còn tải cấu hình từ vocr.vn (chứng chỉ hết hạn), thứ tự nạp torch/paddle (segfault).
  Tuần 6 (bắt đầu): UI Streamlit, Dockerfile + compose cho API/UI, giới hạn request theo IP, kho theo phiên.
  117 unit test pass.
- Tuần 5 (hướng 1): agent + Qwen2.5-7B (schema chặt, chạy trên Colab T4, chấm điểm trên máy từ cache):
  F1 0.736 không retry / 0.731 có retry so với Gemini 0.935; schema chặt hết output sai schema, total EM tổng hợp
  0.950; retry làm hỏng 3 total ảnh thật (đổi total cho khớp dòng món đọc sai).
