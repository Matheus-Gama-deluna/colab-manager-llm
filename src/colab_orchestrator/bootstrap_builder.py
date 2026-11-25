"""Generates llama-swap.yaml and the ephemeral Colab worker bootstrap script."""

from __future__ import annotations

import json
import shlex
from typing import Iterable

import yaml

from colab_orchestrator.db import ModelProfile


def build_llama_swap_yaml(
    profiles: Iterable[ModelProfile],
    models_dir: str = "/content/models",
    idle_unload_seconds: int = 900,
) -> str:
    """Build llama-swap config with Hermes-ready flags (>=64k context, --jinja, q8_0 KV)."""
    models_block: dict[str, dict] = {}

    for p in profiles:
        if not p.enabled:
            continue

        if p.engine == "vllm":
            cmd_parts = [
                "vllm",
                "serve",
                p.hf_repo,
                "--host",
                "127.0.0.1",
                "--port",
                "${PORT}",
                "--max-model-len",
                str(p.context_length),
                "--gpu-memory-utilization",
                "0.92",
                "--enable-auto-tool-choice",
                "--tool-call-parser",
                p.tool_call_parser or "hermes",
            ]
            if p.extra_args.strip():
                cmd_parts.extend(shlex.split(p.extra_args))
            models_block[p.slug] = {
                "cmd": " ".join(cmd_parts),
                "ttl": idle_unload_seconds,
            }
            continue

        model_path = f"{models_dir}/{p.slug}.gguf"
        cmd_parts = [
            "/content/bin/llama-server",
            "-m",
            model_path,
            "--host",
            "127.0.0.1",
            "--port",
            "${PORT}",
            "--no-webui",
            "-ngl",
            "999",
            "-c",
            str(p.context_length),
            "-np",
            str(p.parallel_slots),
            "-fa",
            "on",
            "-ctk",
            p.kv_cache_type or "q8_0",
            "-ctv",
            p.kv_cache_type or "q8_0",
        ]
        if p.enable_jinja:
            cmd_parts.append("--jinja")
        if p.extra_args.strip():
            cmd_parts.extend(shlex.split(p.extra_args))

        models_block[p.slug] = {
            "cmd": " ".join(cmd_parts),
            "ttl": idle_unload_seconds,
        }

    config = {
        "healthCheckTimeout": 300,
        "logLevel": "info",
        "models": models_block,
    }
    return yaml.safe_dump(config, sort_keys=False, allow_unicode=True)


_BOOTSTRAP_TEMPLATE = r'''
import fnmatch
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

CFG = json.loads(__PAYLOAD_JSON__)
MODELS_DIR = Path("/content/models")
BIN_DIR = Path("/content/bin")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
BIN_DIR.mkdir(parents=True, exist_ok=True)


def run(cmd, env=None, check=True):
    print(f"[bootstrap] $ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, env=env, check=check)


def lru_cleanup(max_gb: int):
    limit_bytes = max_gb * (1024 ** 3)
    files = sorted(MODELS_DIR.glob("*.gguf"), key=lambda p: p.stat().st_atime)
    total = sum(p.stat().st_size for p in files)
    while total > limit_bytes and files:
        victim = files.pop(0)
        size = victim.stat().st_size
        print(f"[bootstrap] LRU evicting {victim.name} ({size / 1e9:.2f} GB)", flush=True)
        victim.unlink(missing_ok=True)
        total -= size


def ensure_llama_swap():
    target = BIN_DIR / "llama-swap"
    if target.exists():
        return
    shell_cmd = (
        'curl -fsSL https://api.github.com/repos/mostlygeek/llama-swap/releases/latest '
        '| grep -oE "https://[^\\"]+linux_amd64\\.tar\\.gz" | head -n1 '
        '| xargs -r curl -fsSL -o /tmp/llama-swap.tar.gz '
        '&& tar -xzf /tmp/llama-swap.tar.gz -C /content/bin llama-swap '
        '&& chmod +x /content/bin/llama-swap'
    )
    run(["bash", "-lc", shell_cmd])


def ensure_engine():
    if CFG["engine"] == "vllm":
        run([sys.executable, "-m", "pip", "install", "-q", "vllm"])
        return

    server_bin = BIN_DIR / "llama-server"
    if server_bin.exists():
        return
    shell_cmd = (
        'curl -fsSL https://api.github.com/repos/ggml-org/llama.cpp/releases/latest '
        '| grep -oE "https://[^\\"]+bin-ubuntu-x64\\.zip" | head -n1 '
        '| xargs -r curl -fsSL -o /tmp/llama.zip '
        '&& unzip -qo /tmp/llama.zip -d /tmp/llama_extract '
        '&& find /tmp/llama_extract -name "llama-server" -exec cp {} /content/bin/llama-server \\; '
        '&& find /tmp/llama_extract -name "*.so*" -exec cp {} /content/bin/ \\; '
        '&& chmod +x /content/bin/llama-server'
    )
    run(["bash", "-lc", shell_cmd])


def download_gguf():
    if CFG["engine"] != "llama-server":
        return
    dest = MODELS_DIR / f"{CFG['slug']}.gguf"
    if dest.exists() and dest.stat().st_size > 100_000_000:
        print(f"[bootstrap] Model already cached on NVMe: {dest}", flush=True)
        return

    lru_cleanup(int(CFG["max_nvme_gb"]))
    run([sys.executable, "-m", "pip", "install", "-q", "-U", "huggingface_hub[hf_xet]"])

    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=CFG["hf_token"] or None)
    repo_files = api.list_repo_files(CFG["hf_repo"])
    matches = [
        f
        for f in repo_files
        if fnmatch.fnmatch(os.path.basename(f), CFG["hf_filename"])
        or fnmatch.fnmatch(f, CFG["hf_filename"])
    ]
    if not matches:
        raise RuntimeError(f"No file matching {CFG['hf_filename']} in {CFG['hf_repo']}")
    chosen = sorted(matches)[0]
    print(f"[bootstrap] Downloading {CFG['hf_repo']}/{chosen} via hf_xet...", flush=True)

    try:
        downloaded = hf_hub_download(
            repo_id=CFG["hf_repo"],
            filename=chosen,
            token=CFG["hf_token"] or None,
            local_dir=str(MODELS_DIR / "_hf_dl"),
        )
    except Exception as exc:
        print(f"[bootstrap] hf_xet failed ({exc}), retrying with HF_HUB_DISABLE_XET=1...", flush=True)
        os.environ["HF_HUB_DISABLE_XET"] = "1"
        downloaded = hf_hub_download(
            repo_id=CFG["hf_repo"],
            filename=chosen,
            token=CFG["hf_token"] or None,
            local_dir=str(MODELS_DIR / "_hf_dl"),
        )

    shutil.move(downloaded, dest)
    print(f"[bootstrap] Ready on NVMe: {dest} ({dest.stat().st_size / 1e9:.2f} GB)", flush=True)


def start_llama_swap():
    run(["bash", "-lc", "pkill -f '/content/bin/llama-swap' || true"], check=False)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"/content/bin:{env.get('LD_LIBRARY_PATH', '')}"
    if CFG["hf_token"]:
        env["HF_TOKEN"] = CFG["hf_token"]
    log_file = open("/content/llama-swap.log", "w")
    subprocess.Popen(
        [
            "/content/bin/llama-swap",
            "-config",
            "/content/llama-swap.yaml",
            "-listen",
            f"127.0.0.1:{CFG['remote_port']}",
        ],
        stdout=log_file,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )
    time.sleep(2)
    print(f"[bootstrap] llama-swap started on 127.0.0.1:{CFG['remote_port']}", flush=True)


ensure_llama_swap()
ensure_engine()
download_gguf()
start_llama_swap()
'''.strip()


def build_worker_bootstrap_script(
    target_profile: ModelProfile,
    remote_port: int,
    max_nvme_gb: int,
    hf_token: str = "",
) -> str:
    """Return a self-contained Python script executed inside the ephemeral Colab runtime."""
    payload = {
        "slug": target_profile.slug,
        "hf_repo": target_profile.hf_repo,
        "hf_filename": target_profile.hf_filename,
        "engine": target_profile.engine,
        "remote_port": remote_port,
        "max_nvme_gb": max_nvme_gb,
        "hf_token": hf_token,
    }
    payload_json = json.dumps(payload)
    return _BOOTSTRAP_TEMPLATE.replace("__PAYLOAD_JSON__", repr(payload_json))
