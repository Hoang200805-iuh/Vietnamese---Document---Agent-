"""UI Streamlit: upload ảnh hoá đơn -> xem dữ liệu trích xuất; hỏi đáp chi tiêu. Gọi API FastAPI (app/api/main.py).

    uvicorn app.api.main:app --port 8000
    streamlit run ui/app.py                       # API_URL=http://localhost:8000 (mặc định)

Giao diện (theme) ở .streamlit/config.toml — chạy streamlit từ thư mục gốc dự án.
"""
from __future__ import annotations

import html
import json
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
EXAMPLES = ["Tôi đã chi tổng cộng bao nhiêu?", "Cửa hàng nào tôi chi nhiều tiền nhất?",
            "Tháng 11 tôi chi tổng cộng bao nhiêu?", "Tôi đã mua đồ uống có cồn ở đâu?"]

st.set_page_config(page_title="Trợ lý hoá đơn", page_icon=":material/receipt_long:", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1380px;}
header[data-testid="stHeader"] {background: transparent;}
.hero {display:flex; justify-content:space-between; align-items:center; gap:1rem; flex-wrap:wrap;
       padding:1.2rem 1.5rem; margin-bottom:.6rem; border:1px solid #252E48; border-radius:16px;
       background:linear-gradient(120deg, rgba(99,102,241,.20) 0%, rgba(20,27,47,.6) 55%, rgba(16,185,129,.10) 100%);}
.brand {display:flex; align-items:center; gap:.9rem;}
.logo {width:46px; height:46px; border-radius:12px; display:flex; align-items:center; justify-content:center;
       background:linear-gradient(135deg,#6366F1,#22C55E); box-shadow:0 6px 20px rgba(99,102,241,.35);}
.brand .t {font-size:1.45rem; font-weight:700; letter-spacing:-.01em; line-height:1.2;}
.brand .s {font-size:.9rem; opacity:.7; margin-top:.15rem;}
.pills {display:flex; gap:.45rem; flex-wrap:wrap;}
.pill {display:inline-flex; align-items:center; gap:.4rem; padding:.28rem .75rem; border-radius:999px;
       font-size:.78rem; border:1px solid #2A3454; background:rgba(15,21,40,.8); white-space:nowrap;}
.dot {width:7px; height:7px; border-radius:50%; display:inline-block;}
.ok {background:#22C55E; box-shadow:0 0 6px #22C55E;} .bad {background:#EF4444; box-shadow:0 0 6px #EF4444;}
.sec {font-size:.72rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase; opacity:.55; margin:.2rem 0 .4rem;}
.empty {text-align:center; padding:4.5rem 1.5rem; border:1px dashed #2A3454; border-radius:16px; opacity:.9;}
.empty .i {font-size:2.6rem; opacity:.5;}
.empty .h {font-size:1.1rem; font-weight:600; margin:.6rem 0 .3rem;}
.empty .d {opacity:.6; font-size:.9rem; line-height:1.6;}
.rhead {display:flex; justify-content:space-between; align-items:flex-start; gap:1rem; flex-wrap:wrap;}
.merchant {font-size:1.35rem; font-weight:700; line-height:1.25;}
.meta {opacity:.65; font-size:.88rem; margin-top:.2rem;}
.tag {display:inline-block; padding:.22rem .65rem; border-radius:999px; font-size:.78rem; font-weight:600;}
.tag.good {background:rgba(34,197,94,.14); color:#4ADE80; border:1px solid rgba(34,197,94,.35);}
.tag.warn {background:rgba(245,158,11,.14); color:#FBBF24; border:1px solid rgba(245,158,11,.35);}
div[data-testid="stMetric"] {background:#111830; border:1px solid #252E48; border-radius:12px; padding:.75rem 1rem;}
div[data-testid="stMetricLabel"] p {font-size:.78rem; opacity:.7;}
div[data-testid="stMetricValue"] {font-size:1.25rem;}
button[data-baseweb="tab"] p {font-size:1rem; font-weight:600;}
</style>
""", unsafe_allow_html=True)

LOGO = ('<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round"><path d="M4 2v20l3-2 3 2 3-2 3 2 3-2 1 .7V2l-1 .7-3-2-3 2-3-2-3 '
        '2-3-2z"/><path d="M8 7h8M8 11h8M8 15h5"/></svg>')


def vnd(n) -> str:
    return "—" if n is None else f"{n:,.0f} đ".replace(",", ".")


def esc(s) -> str:
    return html.escape(str(s))


def client_ip() -> str:
    """IP người dùng (Nginx ghi X-Forwarded-For) -> API giới hạn lượt theo từng người, không phải theo container UI."""
    h = st.context.headers
    return (h.get("X-Forwarded-For") or st.context.ip_address or "local").split(",")[0].strip()


def call(method: str, path: str, **kw) -> dict:
    try:
        # mã phiên ngẫu nhiên: API (MULTI_SESSION=1) tách kho hoá đơn theo phiên -> người khác không xem được
        sid = st.session_state.setdefault("sid", uuid.uuid4().hex)
        r = httpx.request(method, API + path, timeout=kw.pop("timeout", 180),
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


@st.cache_data(ttl=60, show_spinner=False)
def api_health() -> dict:
    """/health kiểm tra Postgres + Qdrant (vài giây) -> nhớ 60 s để mỗi lần bấm không phải chờ lại."""
    return httpx.get(API + "/health", timeout=30).json()


h: dict = {}
try:
    h = api_health()
except httpx.HTTPError:
    pass
multi = bool(h.get("multi_session"))
counts = h.get("stores") or {}
choices = h.get("extractors") or {}


def pill(label: str, ok: bool | None) -> str:
    dot = "" if ok is None else f'<span class="dot {"ok" if ok else "bad"}"></span>'
    return f'<span class="pill">{dot}{esc(label)}</span>'


# ---------------- Thanh đầu trang ----------------
pills = [pill("API", bool(h)), pill("PostgreSQL", h.get("postgres", False)), pill("Qdrant", h.get("qdrant", False))]
if not multi and counts:
    pills.append(pill(f"{counts.get('mine', 0)} hoá đơn của tôi", None))
st.markdown(f"""
<div class="hero">
  <div class="brand"><div class="logo">{LOGO}</div>
    <div><div class="t">Trợ lý hoá đơn</div>
    <div class="s">Đọc hoá đơn tiếng Việt bằng OCR + LLM · hỏi đáp chi tiêu bằng ngôn ngữ tự nhiên</div></div></div>
  <div class="pills">{''.join(pills)}</div>
</div>""", unsafe_allow_html=True)
if not h:
    st.error(f"Không kết nối được API ở {API}. Hãy chạy `scripts/start_local.ps1` rồi tải lại trang.",
             icon=":material/cloud_off:")

# ---------------- Thanh bên ----------------
with st.sidebar:
    st.markdown("### :material/info: Thông tin")
    if h.get("extract_model"):
        st.markdown(f"**Trích xuất mặc định**  \n`{h['extract_model']}`")
        st.markdown(f"**Hỏi đáp**  \n`{h['chat_model']}`")
    if counts:
        st.markdown("**Kho dữ liệu**")
        c1, c2 = st.columns(2)
        c1.metric("Của tôi", counts.get("mine", 0))
        c2.metric("Mẫu", counts.get("demo", 0))
    st.divider()
    if multi:
        st.caption(":material/lock: Ảnh bạn tải lên chỉ nằm trong phiên này (mất khi đóng trang hoặc demo khởi động lại). "
                   "Đừng tải ảnh có thông tin cá nhân.")
    else:
        st.caption(":material/lock: Ảnh mẫu là hoá đơn tổng hợp. Ảnh bạn tải lên được lưu vào *Hoá đơn của tôi* "
                   "để trả lời câu hỏi; đừng tải ảnh có thông tin cá nhân.")

tab_up, tab_chat = st.tabs([":material/document_scanner: Trích xuất hoá đơn", ":material/forum: Hỏi đáp chi tiêu"])

# ---------------- Trích xuất ----------------
with tab_up:
    left, right = st.columns([5, 7], gap="large")
    with left:
        with st.container(border=True):
            st.markdown('<div class="sec">1 · Model</div>', unsafe_allow_html=True)
            model_key = st.selectbox(
                "Model trích xuất", list(choices), format_func=choices.get, label_visibility="collapsed",
                help="Model chạy trên máy: lần đầu chọn một model đọc ảnh sẽ mất thêm thời gian nạp lên GPU.",
            ) if choices else None
            st.markdown('<div class="sec">2 · Ảnh hoá đơn</div>', unsafe_allow_html=True)
            src = st.segmented_control("Nguồn ảnh", ["Tải ảnh lên", "Hoá đơn mẫu"], default="Tải ảnh lên",
                                       label_visibility="collapsed") or "Tải ảnh lên"
            name = data = mime = None
            if src == "Tải ảnh lên":
                up = st.file_uploader("Ảnh hoá đơn (JPEG/PNG, tối đa 10 MB)", type=["jpg", "jpeg", "png"],
                                      label_visibility="collapsed")
                if up is not None:
                    name, data, mime = up.name, up.getvalue(), up.type
                st.caption("JPEG/PNG, tối đa 10 MB. Chụp thẳng, đủ sáng, thấy rõ cả hoá đơn.")
            else:
                sample = st.selectbox("Hoá đơn mẫu", [p.name for p in SAMPLES], index=None,
                                      placeholder="Chọn một hoá đơn tổng hợp…", label_visibility="collapsed")
                if sample:
                    name, data, mime = sample, (SAMPLES[0].parent / sample).read_bytes(), "image/jpeg"
            if data:
                with st.container(height=420, border=False):
                    st.image(data, width="stretch")
            go = st.button("Trích xuất hoá đơn", type="primary", icon=":material/auto_awesome:",
                           disabled=not data or not h, width="stretch")

    with right:
        if go:
            label = (choices.get(model_key) or h.get("extract_model") or "LLM").split(" — ")[0]
            with st.spinner(f"{label} đang đọc hoá đơn… (model chạy trên máy có thể mất 1–3 phút)"):
                st.session_state["last"] = call("POST", "/upload", files={"file": (name, data, mime)},
                                                data={"model": model_key} if model_key else None, timeout=900)
            api_health.clear()                               # cập nhật số hoá đơn trong kho
        res = st.session_state.get("last")
        if not res:
            st.markdown("""
<div class="empty"><div class="i">🧾</div><div class="h">Chưa có kết quả</div>
<div class="d">Chọn model, tải ảnh hoá đơn hoặc chọn hoá đơn mẫu, rồi bấm <b>Trích xuất hoá đơn</b>.<br>
Kết quả gồm cửa hàng, ngày, từng món hàng, tổng tiền và danh mục chi tiêu.</div></div>""", unsafe_allow_html=True)
        else:
            r = res["receipt"]
            items = r.get("items", [])
            with st.container(border=True):
                status = ('<span class="tag warn">⚠ Cần kiểm tra</span>' if res["needs_review"]
                          else '<span class="tag good">✓ Số liệu khớp</span>')
                meta = " · ".join(x for x in [
                    PAYMENT_VI.get(r.get("payment_method"), "Không rõ hình thức thanh toán"),
                    CATEGORY_VI.get(r.get("category"), r.get("category") or ""),
                    f"Mã hoá đơn #{res['receipt_id']}" if res.get("receipt_id") else "",
                ] if x)
                st.markdown(f"""<div class="rhead"><div>
<div class="merchant">{esc(r.get('merchant') or 'Không rõ cửa hàng')}</div>
<div class="meta">{esc(meta)}</div></div><div>{status}</div></div>""", unsafe_allow_html=True)
                st.write("")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Tổng thanh toán", vnd(r.get("total")))
                c2.metric("Ngày", r.get("date") or "—")
                c3.metric("Số món", len(items))
                c4.metric("Thời gian xử lý", f"{res['latency']} s" if res.get("latency") else "—")
                if res["needs_review"]:
                    st.warning("Số liệu chưa khớp, hãy đối chiếu với ảnh:\n\n"
                               + "\n".join(f"- {e}" for e in res["errors"]), icon=":material/rule:")

            with st.container(border=True):
                st.markdown('<div class="sec">Chi tiết món hàng</div>', unsafe_allow_html=True)
                st.dataframe(
                    [{"Món": it["name"], "SL": it["qty"], "Đơn giá": vnd(it.get("unit_price")),
                      "Thành tiền": vnd(it["line_total"])} for it in items],
                    width="stretch", hide_index=True,
                    column_config={"Món": st.column_config.TextColumn(width="large"),
                                   "SL": st.column_config.NumberColumn(width="small")})
                extra = []
                if r.get("subtotal") is not None:
                    extra.append(f"Tạm tính **{vnd(r['subtotal'])}**")
                if r.get("discount"):
                    extra.append(f"Giảm giá **{vnd(r['discount'])}**")
                extra.append(f"Tổng thanh toán **{vnd(r.get('total'))}**")
                st.markdown(" · ".join(extra))

            d1, d2 = st.columns([3, 1])
            d1.caption(f":material/memory: {choices.get(res.get('model'), res.get('model') or '—')} · "
                       f"{res['attempts']} lần gọi model"
                       + ("" if res["needs_review"] else " · đã lưu vào *Hoá đơn của tôi*"))
            d2.download_button("JSON", json.dumps(r, ensure_ascii=False, indent=2), file_name="hoa_don.json",
                               mime="application/json", icon=":material/download:", width="stretch")
            with st.expander("Xem dữ liệu JSON"):
                st.json(r)

# ---------------- Hỏi đáp ----------------
with tab_chat:
    if multi:
        opts = {"demo": "Kho hoá đơn mẫu", "mine": "Hoá đơn trong phiên này"}
    else:
        opts = {"mine": f"Hoá đơn của tôi · {counts.get('mine', '?')}",
                "demo": f"Kho hoá đơn mẫu · {counts.get('demo', '?')}"}
    top_l, top_r = st.columns([4, 1])
    with top_l:
        store = st.segmented_control("Hỏi trên", list(opts), format_func=opts.get, default=list(opts)[0]) \
            or list(opts)[0]
    hist = st.session_state.setdefault("chat", [])
    with top_r:
        st.write("")
        if st.button("Cuộc trò chuyện mới", icon=":material/refresh:", disabled=not hist, width="stretch"):
            hist.clear()
            st.rerun()
    if store == "mine" and counts.get("mine") == 0:
        st.info("Bạn chưa tải hoá đơn nào lên. Hãy tải ảnh ở tab Trích xuất hoặc hỏi trên kho mẫu.",
                icon=":material/inbox:")

    def _pick() -> None:                                     # bấm gợi ý -> hỏi một lần rồi bỏ chọn
        st.session_state["pending_q"] = st.session_state.get("ex")
        st.session_state["ex"] = None

    if not hist:
        st.markdown('<div class="sec">Gợi ý câu hỏi</div>', unsafe_allow_html=True)
    st.pills("Gợi ý", EXAMPLES, key="ex", on_change=_pick, label_visibility="collapsed")

    for m in hist:
        with st.chat_message(m["role"], avatar=":material/person:" if m["role"] == "user" else ":material/smart_toy:"):
            st.markdown(m["content"])
            d = m.get("detail")
            if d:
                with st.expander("Cách trả lời"):
                    st.caption(f"Công cụ: **{'Truy vấn SQL' if d.get('route') == 'sql' else 'Tìm kiếm hoá đơn'}**"
                               + (f" · trích dẫn hoá đơn {', '.join(f'#{c}' for c in d['citations'])}"
                                  if d.get("citations") else ""))
                    if d.get("sql"):
                        st.code(d["sql"], language="sql")
                    if d.get("search_query"):
                        st.caption(f"Truy vấn tìm kiếm: {d['search_query']}")

    q = st.chat_input("Hỏi về chi tiêu của bạn…") or st.session_state.pop("pending_q", None)
    if q:
        hist.append({"role": "user", "content": q})
        with st.spinner("Đang tra cứu…"):
            a = call("POST", "/chat", json={"question": q, "store": store})
        detail = {k: a.get(k) for k in ("route", "sql", "search_query", "citations") if a.get(k)}
        hist.append({"role": "assistant", "content": a.get("answer") or "(không có câu trả lời)", "detail": detail})
        st.rerun()
