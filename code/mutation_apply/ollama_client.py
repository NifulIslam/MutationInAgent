from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_MODEL = "codellama:7b-instruct"
NUM_GPU = int(os.environ.get("OLLAMA_NUM_GPU", "999"))


class OllamaError(RuntimeError):
    pass


_GPU_PORT = 11435
_resolved_host: str | None = None


def _host_from(raw: str) -> str:
    raw = raw.rstrip("/")
    if "://" not in raw:
        raw = "http://" + raw
    return raw


def _default_host() -> str:
    return _host_from(os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"))


def _port_open(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(0.3)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _unconfined_binary() -> Path | None:
    current = Path("/snap/ollama/current/bin/ollama")
    if current.is_file() and os.access(current, os.X_OK):
        return current
    return None


def _start_unconfined_server() -> None:
    binary = _unconfined_binary()
    if binary is None:
        raise OllamaError(
            "CUDA is available, but /snap/ollama/current/bin/ollama is not executable"
        )
    if _port_open(_GPU_PORT):
        return
    env = os.environ.copy()
    env["OLLAMA_HOST"] = f"127.0.0.1:{_GPU_PORT}"
    env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0")
    models = Path("/var/snap/ollama/common/models")
    if models.is_dir():
        env["OLLAMA_MODELS"] = str(models)
    log_path = Path("/tmp/mutation-apply-ollama.log")
    log = log_path.open("ab")
    subprocess.Popen(
        [str(binary), "serve"],
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    for _ in range(40):
        if _port_open(_GPU_PORT):
            return
        time.sleep(0.25)
    raise OllamaError(f"GPU ollama server did not listen on {_GPU_PORT}. See {log_path}")


def ensure_gpu_host() -> str:
   
    global _resolved_host
    if _resolved_host is not None:
        return _resolved_host
    if os.environ.get("OLLAMA_HOST"):
        _resolved_host = _default_host()
        return _resolved_host
    if gpu_report().get("cuda_device") and _unconfined_binary() is not None:
        _start_unconfined_server()
        _resolved_host = f"http://127.0.0.1:{_GPU_PORT}"
        return _resolved_host
    _resolved_host = _default_host()
    return _resolved_host


def gpu_report() -> dict:
    pass
    report: dict = {"cuda_device": None, "nvidia_smi": None, "num_gpu": NUM_GPU}
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        report["cuda_visible_devices"] = visible
    nvidia = shutil.which("nvidia-smi")
    if not nvidia:
        report["nvidia_smi"] = "nvidia-smi not on PATH"
        return report
    try:
        completed = subprocess.run(
            [
                nvidia,
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        report["nvidia_smi"] = str(exc)
        return report
    report["nvidia_smi"] = (completed.stdout or completed.stderr).strip()
    if completed.returncode == 0 and completed.stdout.strip():
        report["cuda_device"] = completed.stdout.strip().splitlines()[0]
    return report


def ollama_ps(host: str | None = None) -> str:
    target = host or ensure_gpu_host()
    request = urllib.request.Request(target + "/api/ps")
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            body = json.loads(response.read().decode())
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        return f"{target}: {exc}"
    lines = [f"host: {target}", "NAME\tPROCESSOR\tCONTEXT\tUNTIL"]
    for model in body.get("models") or []:
        size = int(model.get("size") or 0)
        vram = int(model.get("size_vram") or 0)
        if size and vram >= size:
            processor = "100% GPU"
        elif vram:
            processor = f"GPU {vram}/{size} bytes"
        else:
            processor = "CPU"
        lines.append(
            f"{model.get('name')}\t{processor}\t{model.get('context_length')}\t{model.get('expires_at')}"
        )
    if len(lines) == 2:
        lines.append("(no model loaded)")
    return "\n".join(lines)


def ensure_model(model: str) -> None:
    ollama = shutil.which("ollama")
    if ollama is None:
        raise OllamaError("ollama is not installed")
    try:
        completed = subprocess.run(
            [ollama, "list"],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise OllamaError(str(exc)) from exc
    if completed.returncode != 0:
        raise OllamaError(completed.stderr.strip() or "ollama list failed")
    names = []
    for line in completed.stdout.splitlines()[1:]:
        parts = line.split()
        if parts:
            names.append(parts[0])
    if model not in names:
        raise OllamaError(
            f"ollama model {model!r} is not pulled. Available: {', '.join(names) or '(none)'}"
        )


def _extract_json(text: str) -> dict:
    text = text.strip()
    if not text:
        raise OllamaError("model returned an empty message")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise OllamaError(f"model did not return JSON: {text[:400]}")
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise OllamaError(f"model returned invalid JSON: {text[:400]}") from exc
    if not isinstance(parsed, dict):
        raise OllamaError("model JSON was not an object")
    return parsed


LLM_CALLS = 0


def llm_calls() -> int:
    return LLM_CALLS


def chat_json(model: str, system: str, user: str, *, temperature: float = 0.0) -> dict:
    global LLM_CALLS
    LLM_CALLS += 1
    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "format": "json",
        "keep_alive": "10m",
        "options": {
            "temperature": temperature,
            "num_gpu": NUM_GPU,
            "main_gpu": 0,
            "num_ctx": 8192,
        },
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    host = ensure_gpu_host()
    data = json.dumps(payload).encode()
    request = urllib.request.Request(
        host + "/api/chat",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            body = json.loads(response.read().decode())
    except urllib.error.URLError as exc:
        raise OllamaError(
            f"could not reach ollama at {host}: {exc}."
        ) from exc
    message = body.get("message") or {}
    content = message.get("content") or ""
    if not content.strip() and message.get("thinking"):
        raise OllamaError("model spent the reply in thinking mode and returned no JSON")
    return _extract_json(content)
