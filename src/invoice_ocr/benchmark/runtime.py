"""Molab benchmark runtime. Optional SDKs are loaded on demand."""
def stream_command(args, log_path, emit, *, cwd, env, timeout=None,
                   heartbeat_seconds=15, emit_interval=0):
    """Drain merged stdout/stderr live; keep heartbeat and clean up on interruption."""
    import queue
    import re
    import subprocess
    import threading
    import time

    events = queue.Queue()
    process = subprocess.Popen(args, cwd=cwd, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                               errors="replace", bufsize=1)

    def read_output():
        try:
            for line in process.stdout:
                events.put(line)
        finally:
            events.put(None)

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    started = time.monotonic()
    last_heartbeat = started
    last_emit = float("-inf")
    pending = None
    try:
        with log_path.open("w", encoding="utf-8", buffering=1) as log:
            while True:
                now = time.monotonic()
                if timeout is not None and now - started > timeout:
                    raise subprocess.TimeoutExpired(args, timeout)
                try:
                    item = events.get(timeout=min(1, heartbeat_seconds))
                except queue.Empty:
                    item = ""
                if item is None:
                    if pending:
                        emit(f"[{log_path.name}] {pending}")
                    break
                if item:
                    clean = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", item).strip()
                    log.write(clean + "\n")
                    if clean:
                        pending = clean
                now = time.monotonic()
                if pending and now - last_emit >= emit_interval:
                    emit(f"[{log_path.name}] {pending}")
                    pending = None
                    last_emit = now
                if now - last_heartbeat >= heartbeat_seconds:
                    emit(f"[{log_path.name}] vẫn đang chạy — {now - started:.0f}s")
                    last_heartbeat = now
            code = process.wait(timeout=15)
        emit(f"[{log_path.name}] kết thúc, exit code = {code}")
        return code
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        reader.join(timeout=2)
        process.stdout.close()

def validate_bf16_config(config):
    if config.get("model") != "google/gemma-4-31B-it":
        raise ValueError("Notebook này dùng bản gốc google/gemma-4-31B-it. Import notebook BF16 mới, không dùng tên model Ollama cũ.")
    if config.get("weights_format", "bf16") != "bf16":
        raise ValueError("Đã chọn bản gốc BF16; không tự đổi sang checkpoint lượng tử hóa.")
    for key in ("max_tokens", "max_edge", "max_input_tokens", "vision_soft_tokens"):
        if int(config.get(key, {"max_input_tokens": 8192, "vision_soft_tokens": 1120}.get(key, 0))) < 1:
            raise ValueError(key + " phải là số nguyên dương.")
    if int(config.get("vision_soft_tokens", 1120)) not in (70, 140, 280, 560, 1120):
        raise ValueError("vision_soft_tokens không được hỗ trợ.")
    if int(config.get("limit", 0)) < 0:
        raise ValueError("limit phải >= 0.")

def runtime_probe():
    """Probe in a short child so notebook kernel never imports torch or owns model memory."""
    import json
    import subprocess
    import sys
    snippet = '''import json,torch
from pathlib import Path
if not torch.cuda.is_available():
    raise RuntimeError("PyTorch không truy cập được CUDA; chọn runtime GPU trước.")
free,total=torch.cuda.mem_get_info(0)
info={"torch":torch.__version__,"cuda":torch.version.cuda,"gpu":torch.cuda.get_device_name(0),
      "vram_total_gib":total/1024**3,"vram_free_gib":free/1024**3,"bf16":torch.cuda.is_bf16_supported()}
for name in ("memory.max","memory.current","memory.events"):
    path=Path("/sys/fs/cgroup")/name
    if path.exists(): info[name]=path.read_text().strip()
print(json.dumps(info))
'''
    process = subprocess.run([sys.executable, "-c", snippet], capture_output=True, text=True, timeout=90)
    if process.returncode:
        raise RuntimeError("CUDA probe thất bại: " + process.stderr[-3000:])
    return json.loads(process.stdout.strip().splitlines()[-1])

def require_bf16_hardware(hardware):
    if not hardware.get("bf16"):
        raise RuntimeError("GPU hiện tại không hỗ trợ BF16.")
    # Original 31B is about 70 GB before context/runtime headroom. Never CPU-offload on 32 GiB RAM.
    if hardware.get("vram_free_gib", 0) < 80:
        raise RuntimeError(f"Gemma 4 31B BF16 cần GPU lớn: yêu cầu tối thiểu 80 GiB VRAM trống trong cấu hình này; đang có {hardware.get('vram_free_gib', 0):.1f} GiB. 32 GiB RAM hệ thống khác với VRAM. Không tự offload CPU hoặc đổi sang 4-bit.")

def install_dependencies(requirements_url, github_token=""):
    """Keep Molab's working CUDA torch build, install the BF16 backend dependencies."""
    import os
    from pathlib import Path
    import platform
    import sys
    from urllib.request import Request, urlopen
    if sys.version_info < (3, 12) or platform.system() != "Linux":
        raise RuntimeError("Chọn Linux GPU runtime với Python >= 3.12.")
    print("Kiểm tra PyTorch CUDA hiện có; không tự thay CUDA wheel...", flush=True)
    print(runtime_probe(), flush=True)
    headers = {"User-Agent": "invoice-ocr-molab"}
    if github_token:
        headers["Authorization"] = "Bearer " + github_token
    print("Tải requirements Molab từ cùng commit GitHub...", flush=True)
    requirements = Path.cwd() / "molab-requirements.txt"
    with urlopen(Request(requirements_url, headers=headers), timeout=60) as response:
        requirements.write_bytes(response.read())
    code = stream_command([sys.executable, "-m", "pip", "install", "-r", str(requirements)],
                          Path.cwd() / "molab-dependencies.log", print,
                          cwd=Path.cwd(), env=os.environ.copy())
    if code:
        raise RuntimeError("Cài thư viện thất bại; xem log phía trên.")
    print("Backend Transformers BF16 sẵn sàng.", flush=True)

