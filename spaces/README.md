---
title: Trợ lý hoá đơn tiếng Việt
emoji: 🧾
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
short_description: Đọc hoá đơn tiếng Việt (OCR + Gemini) và hỏi đáp chi tiêu
---

# Trợ lý hoá đơn tiếng Việt

Tải ảnh hoá đơn bán lẻ tiếng Việt lên để trích xuất cửa hàng, ngày, các món, tổng tiền; hỏi đáp chi tiêu bằng tiếng Việt.

- **Trích xuất**: OCR (PaddleOCR + VietOCR) + Gemini đọc cả ảnh lẫn văn bản OCR, tự kiểm tra tổng = Σ món − giảm giá,
  sai thì thử lại kèm phản hồi lỗi (LangGraph).
- **Hỏi đáp**: router chọn SQL (tính toán, qua user DB chỉ đọc) hoặc tìm kiếm hybrid BM25 + bge-m3 (câu hỏi ngữ nghĩa),
  câu trả lời kèm trích dẫn hoá đơn.

Kho mẫu gồm 140 hoá đơn **tổng hợp** (không có người thật). Ảnh bạn tải lên chỉ nằm trong phiên của bạn và mất khi
Space khởi động lại. Đừng tải ảnh có thông tin cá nhân. Giới hạn: 10 ảnh và 30 câu hỏi mỗi giờ.

Mã nguồn, bộ đánh giá và kết quả: https://github.com/Hoang200805-iuh/Vietnamese---Document---Agent-
