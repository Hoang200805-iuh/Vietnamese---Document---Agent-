# Dữ liệu

Không chụp được ảnh thật nên bộ dữ liệu kết hợp nhiều nguồn:

| Nguồn | ID | Vị trí | Nhãn | Commit? |
|---|---|---|---|---|
| **Tổng hợp** (sinh bằng code) | `synth_0001…` | `data/synth/` | Tự động, đúng 100% | Không, sinh lại bằng `--seed 42` |
| **Ảnh thật từ web** | `web_0001…` | `data/raw/web/` (gốc), `data/web/images/` (đã che) | Gán tay ở Buổi 4 | Chỉ commit nguồn (`web_manifest.csv`) và khung che (`redactions.json`) |
| **MC-OCR 2021** (ảnh thật chụp điện thoại, chủ yếu siêu thị) | `mcocr_145013xxxxx` | `data/mcocr/` | Nhãn **một phần**: merchant, date, total (từ nhãn gốc cuộc thi) | Không (license không rõ), tải lại bằng `scripts/import_mcocr.py` |
| *(sau này)* Ảnh tự chụp | `real_0001…` | `data/raw/real/` | Gán tay | Như trên |

## Sinh dữ liệu tổng hợp

```bash
python scripts/synth_receipts.py --n 200 --seed 42      # khoảng 80 giây
```

- 24 cửa hàng giả định (tên tự đặt) thuộc 4 loại: cà phê, quán ăn, siêu thị, tiện lợi.
- Ngày từ 08/2026 đến 11/2026.
- 3 kiểu bố cục bảng món, 7 kiểu ghi ngày, nhiều kiểu ghi tiền (`150.000`, `150,000đ`, `150.000 VND`).
- Có hàng bán theo cân (`0,452 x 179.900`), khoảng 30% hoá đơn có giảm giá.
- Có các con số gây nhiễu: tiền khách đưa, tiền thối, số hoá đơn, số bàn.
- Biến dạng ảnh theo 3 mức `easy` / `medium` / `hard`: nghiêng, phối cảnh, giấy nhàu, bóng đổ, ánh sáng lệch, mờ, rung tay, nhiễu, nén JPEG. Tham số của từng ảnh ghi trong `manifest.csv`.
- Bất biến luôn đúng: `subtotal = Σ line_total`, `total = subtotal − discount`.

**Hạn chế:** ảnh tổng hợp sạch hơn ảnh thật. Vì vậy RESULTS.md luôn ghi **tách riêng** điểm trên ảnh tổng hợp và điểm trên ảnh thật.

## Ảnh thật MC-OCR 2021

```bash
python scripts/import_mcocr.py --n 150 --seed 2026     # khoảng 1 phút, 33 MB
python scripts/split_dataset.py
```

- Nhãn lấy từ bản sao trên Hugging Face: `tqhuyen/MC_OCR2021`. Ảnh lấy từ `wuiynosuy/Bill_dataset_vietnamese`. Đã đối chiếu tận mắt 3 ảnh, nhãn khớp ảnh.
- Chỉ chọn ảnh có nhãn không mơ hồ (751/1155 ảnh): đúng 1 tên cửa hàng, ngày đọc được, mọi số tổng tiền cùng một giá trị.
- Tên cửa hàng bị bỏ tiền tố nhãn chữ ("Cửa hàng: X" thành "X"). Nhãn rác thì không chấm merchant ở ảnh đó (5 ảnh).
- Mỗi cửa hàng tối đa 12 ảnh, vì dữ liệu gốc lệch nặng (2 cửa hàng chiếm 2/3). Kết quả: 150 ảnh, 55 cửa hàng.
- Nhãn gốc có lỗi chính tả (`THE COFFEE HQUSE`), so khớp mờ chịu được. **Điểm merchant trên MC-OCR chỉ nên tham khảo. Total và date là chỉ số chính trên ảnh thật.**
- Eval tự bỏ qua các trường chưa có nhãn (khai báo trong `_meta.annotated_fields`).

## Thêm ảnh thật từ Internet

1. Tìm ảnh hoá đơn tiếng Việt: Google Images, review Foody, các nhóm Facebook… Ưu tiên ảnh rõ, đúng phạm vi: hoá đơn bán lẻ, siêu thị, quán ăn, cà phê. **Không** lấy hoá đơn viết tay hay hoá đơn VAT điện tử.
2. Đưa ảnh vào bằng một trong hai cách:
   - Lưu ảnh vào `data/inbox/`. Nếu muốn, ghi link trang gốc vào `data/inbox/sources.txt`.
   - Hoặc dán link ảnh trực tiếp vào `data/web_sources.csv`.
3. `python scripts/import_web_images.py`: đổi tên thành `web_XXXX.jpg`, loại ảnh trùng, ghi nguồn.
4. `python scripts/redact.py`: vẽ khung che số điện thoại, số thẻ, tên người, mã QR thanh toán.

Ảnh có giấy phép không rõ (`public_ok=false`) **chỉ dùng để đánh giá ở máy cá nhân**, không đưa lên repo và không đưa vào demo công khai.

## Quy ước gán nhãn (ảnh thật)

Tạo nháp bằng `python scripts/labels.py new web_XXXX`, sửa tay, rồi chạy `python scripts/labels.py check`.

| Trường | Quy ước |
|---|---|
| Thông tin **không thấy trên ảnh** | Ghi `null`, **không đoán**. Ví dụ ảnh bị cắt mất tên cửa hàng thì `merchant: null`. |
| `merchant` | Tên cửa hàng ở dòng tiêu đề, giữ nguyên cách viết (hoa hay thường không quan trọng vì bước chấm có chuẩn hoá). |
| `date` | `YYYY-MM-DD`. Chỉ lấy ngày, không lấy giờ. Hoá đơn Việt Nam luôn hiểu là ngày/tháng. |
| `items[].name` | Chép đúng như in, kể cả viết tắt. Không dịch, không sửa chính tả. |
| `items[].qty` | Số lượng, hàng cân thì dùng số lẻ (`0.452`). Không in số lượng thì để `1`. |
| `items[].unit_price` | Đơn giá. Không in thì để `null`. |
| Số tiền | Số nguyên VND, không dấu chấm, không đơn vị (`150000`). |
| `subtotal` | Chỉ điền khi hoá đơn **có in** dòng tổng tiền hàng hoặc tạm tính. |
| `discount` | Số dương. Không có giảm giá thì để `0`. |
| `total` | Số khách thực trả, tức dòng tổng cuối. Nếu hoá đơn in cả USD thì lấy VND. |
| `payment_method` | `cash`, `card`, `bank_transfer`, `e_wallet`, hoặc `null` nếu không in. |
| `category` | `food_and_drink` (quán ăn, cà phê), `groceries` (siêu thị, tạp hoá, tiện lợi), `shopping`, `other`. |
| Hoá đơn in sai số thật (tổng ≠ Σ dòng) | Giữ đúng như in. `labels.py check` sẽ cảnh báo, và bạn ghi lý do vào `web_manifest.csv`. |
