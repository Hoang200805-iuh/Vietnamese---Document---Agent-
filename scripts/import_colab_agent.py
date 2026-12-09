"""Nhập cache lời gọi model từ Colab vào .cache/<namespace>/ rồi chấm điểm trên máy.

    python scripts/import_colab_agent.py <agent-ollama-cache.zip>     # .cache/agent_ollama/
    python scripts/import_colab_agent.py <vintern-cache.zip>          # .cache/vintern/
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / ".cache"
NAMESPACES = {"agent_ollama", "vintern"}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    n, seen = 0, set()
    with zipfile.ZipFile(sys.argv[1]) as z:
        for m in z.namelist():
            p = Path(m)
            # chỉ nhận file JSON trong các namespace cho phép, không cho đường dẫn thoát ra ngoài (../)
            if m.endswith("/") or p.parts[0] not in NAMESPACES or ".." in p.parts or p.suffix != ".json"                     or p.is_absolute():
                continue
            data = z.read(m)
            json.loads(data)                                   # file hỏng -> báo lỗi thay vì nhập rác
            out = DEST / p
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
            n += 1
            seen.add(p.parts[0])
    print(f"Nhập {n} lời gọi model vào {', '.join(str(DEST / s) for s in sorted(seen)) or '(không có gì)'}")
    if "agent_ollama" in seen:
        print("Chấm điểm: python scripts/run_agent.py --provider ollama --split test --cache-only  (và --retries 0)")
    if "vintern" in seen:
        print("Chấm điểm: python scripts/run_baseline.py --method vintern --split dev")


if __name__ == "__main__":
    main()
