"""Tổng hợp trace Langfuse: latency p50/p95 từng node, token và chi phí / request.

    python scripts/langfuse_report.py --name extract:agent          # trace của run_agent.py
    python scripts/langfuse_report.py --name qa --limit 200

Latency dùng thời gian THẬT đã ghi: generation -> metadata.latency_s (lời gọi model đầu tiên, kể cả khi
lần chạy này lấy từ cache); node ocr -> ocr_seconds; node khác -> thời lượng span. Nhờ vậy chạy lại từ
cache vẫn ra đúng bước nào chậm.
"""
from __future__ import annotations

import argparse
import base64
import json
import statistics
import sys
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import dotenv_values  # noqa: E402


def api(path: str, params: dict | None = None):
    env = dotenv_values(ROOT / ".env")
    auth = base64.b64encode(f"{env['LANGFUSE_PUBLIC_KEY']}:{env['LANGFUSE_SECRET_KEY']}".encode()).decode()
    url = env.get("LANGFUSE_HOST", "http://localhost:3000") + path + ("?" + urllib.parse.urlencode(params) if params else "")
    with urllib.request.urlopen(urllib.request.Request(url, headers={"Authorization": "Basic " + auth})) as r:
        return json.loads(r.read())


def paged(path: str, params: dict, limit: int) -> list[dict]:
    out, page = [], 1
    while len(out) < limit:
        data = api(path, {**params, "page": page, "limit": min(100, limit - len(out))})
        out += data["data"]
        if page >= data["meta"]["totalPages"]:
            break
        page += 1
    return out


def seconds(o: dict) -> float:
    meta, output = o.get("metadata") or {}, o.get("output") or {}
    if o["type"] == "GENERATION" and meta.get("latency_s") is not None:
        return float(meta["latency_s"])
    if o["name"] == "ocr" and isinstance(output, dict) and output.get("ocr_seconds") is not None:
        return float(output["ocr_seconds"])
    t0 = datetime.fromisoformat(o["startTime"].replace("Z", "+00:00"))
    t1 = datetime.fromisoformat((o.get("endTime") or o["startTime"]).replace("Z", "+00:00"))
    return (t1 - t0).total_seconds()


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="tên trace, vd extract:agent | qa | chat | upload")
    ap.add_argument("--limit", type=int, default=500)
    a = ap.parse_args()
    traces = paged("/api/public/traces", {"name": a.name}, a.limit)
    if not traces:
        raise SystemExit(f"Không có trace tên {a.name!r}")
    by_node, cost, tin, tout = defaultdict(list), [], [], []
    for t in traces:
        obs = paged("/api/public/observations", {"traceId": t["id"]}, 200)
        c = i = o_ = 0
        for o in obs:
            if o.get("parentObservationId") is None:      # span gốc của request
                continue
            by_node[o["name"]].append(seconds(o))
            if o["type"] == "GENERATION":
                c += (o.get("costDetails") or {}).get("total", 0) or 0
                i += (o.get("usageDetails") or {}).get("input", 0) or 0
                o_ += (o.get("usageDetails") or {}).get("output", 0) or 0
        cost.append(c), tin.append(i), tout.append(o_)
    n = len(traces)
    print(f"== Langfuse | trace {a.name!r} | {n} request")
    print(f"{'bước':<16}{'lần':>6}{'p50 (s)':>10}{'p95 (s)':>10}{'tổng/request (s)':>18}")
    for name, xs in sorted(by_node.items(), key=lambda kv: -sum(kv[1])):
        print(f"{name:<16}{len(xs):>6}{statistics.median(xs):>10.3f}{pct(xs, 0.95):>10.3f}{sum(xs) / n:>18.3f}")
    print(f"Token / request: vào {statistics.mean(tin):.0f}, ra {statistics.mean(tout):.0f}")
    print(f"Chi phí / request: TB ${statistics.mean(cost):.5f}, p95 ${pct(cost, 0.95):.5f}, "
          f"tổng ${sum(cost):.4f}")


if __name__ == "__main__":
    main()
