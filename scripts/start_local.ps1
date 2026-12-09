# Bật toàn bộ demo trên máy (Windows), chạy tách khỏi terminal -> không tắt khi đóng cửa sổ/phiên.
#   powershell -ExecutionPolicy Bypass -File scripts/start_local.ps1          # bật
#   powershell -ExecutionPolicy Bypass -File scripts/start_local.ps1 -Stop    # tắt API + UI + Ollama (cổng 11435)
# Log: outputs/logs/{ollama,api,ui}.log
param([switch]$Stop)
$ErrorActionPreference = "Continue"   # docker in cảnh báo ra stderr: không phải lỗi
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$logs = Join-Path $root "outputs\logs"
New-Item -ItemType Directory -Force $logs | Out-Null

function Stop-Port($port) {
    Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue |
        ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }
}
if ($Stop) { Stop-Port 8501; Stop-Port 8000; Stop-Port 11435; "Đã tắt."; return }

# Docker: Postgres + Qdrant
docker info 2>&1 | Out-Null
if ($LASTEXITCODE -ne 0) {
    Start-Process "C:\Program Files\Docker\Docker\Docker Desktop.exe"
    for ($i = 0; $i -lt 60; $i++) { Start-Sleep 5; docker info *> $null; if ($LASTEXITCODE -eq 0) { break } }
}
docker compose up -d postgres qdrant 2>&1 | Out-Null

# Ollama chạy CPU ở cổng riêng 11435 (driver NVIDIA 546.92 quá cũ cho bản CUDA của Ollama 0.40)
if (-not (Get-NetTCPConnection -LocalPort 11435 -State Listen -ErrorAction SilentlyContinue)) {
    $env:OLLAMA_HOST = "127.0.0.1:11435"; $env:CUDA_VISIBLE_DEVICES = "-1"; $env:OLLAMA_VULKAN = "0"
    Start-Process ollama -ArgumentList "serve" -WindowStyle Hidden `
        -RedirectStandardOutput "$logs\ollama.out.log" -RedirectStandardError "$logs\ollama.log"
    Remove-Item Env:OLLAMA_HOST, Env:CUDA_VISIBLE_DEVICES, Env:OLLAMA_VULKAN
}

# API: model chạy trên máy, nạp sẵn Qwen-7B (RAM) + Vintern (GPU) để lần bấm đầu không phải chờ
Stop-Port 8000
$env:PYTHONIOENCODING = "utf-8"; $env:HF_HUB_OFFLINE = "1"; $env:LLM_PROVIDER = "ollama"
$env:OLLAMA_URL = "http://127.0.0.1:11435"; $env:OLLAMA_MODEL = "qwen2.5:7b-instruct-q4_K_M"
$env:EXTRACT_MAX_RETRIES = "0"; $env:LANGFUSE_ENABLED = "0"; $env:PRELOAD_MODELS = "ollama,vintern-1b"
Start-Process "$root\.venv\Scripts\python.exe" -ArgumentList "-m", "uvicorn", "app.api.main:app", "--port", "8000" `
    -WindowStyle Hidden -RedirectStandardOutput "$logs\api.out.log" -RedirectStandardError "$logs\api.log"

# UI
Stop-Port 8501
$env:API_URL = "http://localhost:8000"
Start-Process "$root\.venv\Scripts\python.exe" -ArgumentList "-m", "streamlit", "run", "ui/app.py", "--server.port", "8501",
    "--server.headless", "true", "--browser.gatherUsageStats", "false" `
    -WindowStyle Hidden -RedirectStandardOutput "$logs\ui.out.log" -RedirectStandardError "$logs\ui.log"
"Đang khởi động: giao diện http://localhost:8501 (API nạp sẵn model trong 1-3 phút, xem outputs\logs\api.log)"
