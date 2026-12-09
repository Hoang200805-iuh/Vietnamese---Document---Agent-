"""Dữ liệu SFT cho fine-tune Qwen: đúng định dạng, không rò rỉ dev/test, mẫu tự sửa lỗi bị validator bắt được."""
import copy
import json
import random

from app.agents.extractor import SYSTEM_TEXT
from app.agents.graph import validate_receipt
from datagen import catalog as C
from scripts.build_sft_data import (FIELDS, TRAIN_MERCHANTS, corrupt, make_messages, ordered,
                                    recoverability)

GOLD = {
    "category": "food_and_drink", "merchant": "Phở Gánh Hàng Chiếu", "date": "2026-03-02",
    "items": [{"line_total": 90000, "name": "Phở bò tái", "qty": 2, "unit_price": 45000},
              {"name": "Trà đá", "qty": 2, "unit_price": 5000, "line_total": 10000}],
    "subtotal": 100000, "discount": 10000, "total": 90000, "payment_method": "cash",
}
OCR = """PHỞ GÁNH HÀNG CHIẾU
02/03/2026 12:10
Phở bò tái      2 x 45.000      90.000
Trà đá          2 x 5.000       10.000
Tổng tiền hàng:                 100.000
Giảm giá:                        10.000
THANH TOÁN:                      90.000
Tiền mặt"""


def test_ordered_follows_strict_schema_order():
    o = ordered(GOLD)
    assert list(o) == FIELDS
    assert list(o["items"][0]) == ["name", "qty", "unit_price", "line_total"]


def test_train_merchants_disjoint_from_eval_merchants():
    train = {n.lower() for v in TRAIN_MERCHANTS.values() for n in v}
    evals = {n.lower() for v in C.MERCHANT_NAMES.values() for n in v}
    assert not train & evals
    assert set(TRAIN_MERCHANTS) == set(C.MERCHANT_NAMES)


def test_corruptions_are_caught_by_validator():
    gold = ordered(GOLD)
    _, errs = validate_receipt(copy.deepcopy(gold))
    assert errs == []                                   # nhãn vàng nhất quán
    caught = {}
    for seed in range(60):
        c = corrupt(gold, random.Random(seed))
        assert c is not None
        bad, kind = c
        assert bad != gold
        caught.setdefault(kind, []).append(bool(validate_receipt(copy.deepcopy(bad))[1]))
    assert set(caught) == {"digit_line", "drop_item", "digit_total", "subtotal_as_total", "forgot_discount"}
    assert all(any(v) for v in caught.values())         # mỗi loại hỏng đều có lúc bị bắt


def test_recoverability_detects_missing_information():
    assert recoverability(OCR, GOLD) == (1.0, 1.0)
    m, n = recoverability("HOÁ ĐƠN\n### ###\nxx", GOLD)
    assert m == 0.0 and n < 0.5


def test_messages_match_inference_prompt():
    msgs = make_messages(OCR, ordered(GOLD))
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    assert msgs[0]["content"] == SYSTEM_TEXT
    assert msgs[1]["content"] == f"Văn bản OCR của hoá đơn:\n<<<\n{OCR}\n>>>"
    assert json.loads(msgs[2]["content"]) == ordered(GOLD)
    retry = make_messages(OCR, ordered(GOLD), ({"total": 1}, ["Tổng sai."]))
    assert "Lần trích xuất trước" in retry[1]["content"] and "- Tổng sai." in retry[1]["content"]
