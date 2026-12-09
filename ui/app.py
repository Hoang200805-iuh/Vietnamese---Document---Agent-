"""UI Streamlit: upload ảnh hoá đơn -> xem dữ liệu trích xuất; hỏi đáp chi tiêu. Gọi API FastAPI (app/api/main.py).

    uvicorn app.api.main:app --port 8000
    streamlit run ui/app.py                       # API_URL=http://localhost:8000 (mặc định)
"""
from __future__ import annotations

import os
import uuid
from pathlib import Path

import httpx
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = sorted((ROOT / "data" / "samples" / "synth" / "images").glob("*.jpg"))   # hoá đơn tổng hợp, không có dữ liệu thật
API = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
CATEGORY_VI = {"food_and_drink": "Ăn uống", "groceries": "Đi chợ / siêu thị", "shopping": "Mua sắm", "other": "Khác"}
PAYMENT_VI = {"cash": "Tiền mặt", "card": "Thẻ", "bank_transfer": "Chuyển khoản", "e_wallet": "Ví điện tử"}
EXAMPLES = ["Tháng 11 tôi chi tổng cộng bao nhiêu?", "Cửa hàng nào tôi chi nhiều tiền nhất?",
            "Tôi đã mua đồ uống có cồn ở đâu?"]

st.set_page_config(page_title="Trợ lý hoá đơn", layout="wide")


def vnd(n) -> str:
    return "—" if n is None else f"{n:,.0f} đ".replace(",", ".")


def client_ip() -> str:
    """IP người dùng (Nginx ghi X-Forwarded-For) -> API giới hạn lượt theo từng người, không phải theo container UI."""
    h = st.context.headers
    return (h.get("X-Forwarded-For") or st.context.ip_address or "local").split(",")[0].strip()


def call(method: str, path: str, **kw) -> dict:
    try:
        # mã phiên ngẫu nhiên: API (MULTI_SESSION=1) tách kho hoá đơn theo phiên -> người khác không xem được
        sid = st.session_state.setdefault("sid", uuid.uuid4().hex)
        r = httpx.request(method, API + path, timeout=180,
                          headers={"X-Forwarded-For": client_ip(), "X-Session-Id": sid}, **kw)
    except httpx.HTTPError as e:
        st.error(f"Không kết nối được API ở {API}: {e}")
        st.stop()
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text[:300]
        st.error(f"API trả lỗi {r.status_code}: {detail}")
        st.stop()
    return r.json()


with st.sidebar:
    st.header("Trợ lý hoá đơn")
    h = {}
    try:
        h = httpx.get(API + "/health", timeout=5).json()
        st.caption(f"API: {h['status']} · Postgres {'✓' if h['postgres'] else '✗'} · Qdrant {'✓' if h['qdrant'] else '✗'}")
    except httpx.HTTPError:
        st.caption(f"API: không kết nối được ({API})")
    multi = bool(h.get("multi_session"))
    if multi:
        st.caption("Ảnh bạn tải lên chỉ nằm trong phiên này (mất khi đóng trang hoặc demo khởi động lại). "
                   "Đừng tải ảnh có thông tin cá nhân.")
    else:
        st.caption("Ảnh mẫu là hoá đơn tổng hợp. Ảnh bạn tải lên được lưu để trả lời câu hỏi; "
                   "đừng tải ảnh có thông tin cá nhân.")

tab_up, tab_chat = st.tabs(["Trích xuất hoá đơn", "Hỏi đáp chi tiêu"])

with tab_up:
    left, right = st.columns([2, 3], gap="large")
    with left:
        up = st.file_uploader("Ảnh hoá đơn (JPEG/PNG, tối đa 10 MB)", type=["jpg", "jpeg", "png"])
        sample = st.selectbox("…hoặc chọn hoá đơn mẫu", ["—"] + [p.name for p in SAMPLES])
        if up is not None:
            name, data, mime = up.name, up.getvalue(), up.type
        elif sample != "—":
            name, data, mime = sample, (SAMPLES[0].parent / sample).read_bytes(), "image/jpeg"
        else:
            name = data = mime = None
        if data:
            st.image(data, width="stretch")
        go = st.button("Trích xuất", type="primary", disabled=not data)
    with right:
        if go:
            with st.spinner("OCR + Gemini đang đọc hoá đơn…"):
                st.session_state["last"] = call("POST", "/upload", files={"file": (name, data, mime)})
        res = st.session_state.get("last")
        if res:
            r = res["receipt"]
            if res["needs_review"]:
                st.warning("Cần người kiểm tra: số liệu chưa khớp sau khi đã thử lại.\n\n"
                           + "\n".join(f"- {e}" for e in res["errors"]))
            else:
                st.success(f"Đã lưu (id {res['receipt_id']}) · {res['attempts']} lần gọi model · số liệu khớp")
            c1, c2, c3 = st.columns(3)
            c1.metric("Tổng thanh toán", vnd(r.get("total")))
            c2.metric("Ngày", r.get("date") or "—")
            c3.metric("Danh mục", CATEGORY_VI.get(r.get("category"), r.get("category") or "—"))
            st.markdown(f"**{r.get('merchant') or 'Không rõ cửa hàng'}** · "
                        f"{PAYMENT_VI.get(r.get('payment_method'), 'không rõ hình thức thanh toán')}"
                        + (f" · giảm giá {vnd(r['discount'])}" if r.get("discount") else ""))
            st.dataframe([{"Món": it["name"], "SL": it["qty"], "Đơn giá": vnd(it.get("unit_price")),
                           "Thành tiền": vnd(it["line_total"])} for it in r.get("items", [])],
                         width="stretch", hide_index=True)
            with st.expander("JSON"):
                st.json(r)

with tab_chat:
    store = "mine"
    if multi:
        label = st.radio("Hỏi trên", ["Kho hoá đơn mẫu (140 hoá đơn tổng hợp)", "Hoá đơn tôi đã tải lên"],
                         horizontal=True)
        store = "demo" if label.startswith("Kho") else "mine"
    hist = st.session_state.setdefault("chat", [])
    for m in hist:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("detail"):
                with st.expander("Cách trả lời"):
                    st.json(m["detail"])
    cols = st.columns(len(EXAMPLES))
    picked = next((q for c, q in zip(cols, EXAMPLES) if c.button(q, width="stretch")), None)
    q = st.chat_input("Hỏi về chi tiêu của bạn…") or picked
    if q:
        hist.append({"role": "user", "content": q})
        with st.spinner("Đang tra cứu…"):
            a = call("POST", "/chat", json={"question": q, "store": store})
        detail = {k: a.get(k) for k in ("route", "sql", "search_query", "citations") if a.get(k)}
        hist.append({"role": "assistant", "content": a.get("answer") or "(không có câu trả lời)", "detail": detail})
        st.rerun()
