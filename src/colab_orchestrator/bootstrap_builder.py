"""Generates llama-swap.yaml and the ephemeral Colab worker bootstrap script."""

from __future__ import annotations

import json
import shlex
from typing import Iterable

import yaml

from colab_orchestrator.db import ModelProfile


LLAMA_CPP = "b12644"
LLAMA_SWAP = "275"
CUDA_ASSETS = {
    f"llama-{LLAMA_CPP}-bin-ubuntu-cuda-12.8-x64.tar.gz":
        "4c568a29e243757e27d64ab021490a32362975544f81e5950d3cc1ee3797dd34",
    f"cudart-llama-{LLAMA_CPP}-bin-ubuntu-cuda-12.8-x64.tar.gz":
        "41fd62b03509633c3b4b249fc3b1fabd7356832b99bd4774eeae83e9f589c8a2",
}
SWAP_ASSET = (
    f"llama-swap_{LLAMA_SWAP}_linux_amd64.tar.gz",
    "a7fa5946e054783d4c4a5e2ab8f3ddd467de0805519f6b6f2a41508ae453fbe8",
)
WORKER_STARTED = "COLAB_MANAGER_WORKER_STARTED"
WORKER_ERROR = "COLAB_MANAGER_WORKER_ERROR:"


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
            if p.hf_revision:
                cmd_parts.extend(["--revision", p.hf_revision])
            if p.extra_args.strip():
                cmd_parts.extend(shlex.split(p.extra_args))
            models_block[p.slug] = {
                "cmd": shlex.join(cmd_parts),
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
            "cmd": shlex.join(cmd_parts),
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
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

CFG = json.loads(__PAYLOAD_JSON__)
MODELS_DIR = Path("/content/models")
BIN_DIR = Path("/content/bin")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
BIN_DIR.mkdir(parents=True, exist_ok=True)
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ.pop("HF_TOKEN", None)
os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)


def extract_asset(url, digest, destination):
    with tempfile.TemporaryDirectory(dir=BIN_DIR) as temp:
        archive = Path(temp) / "release.tar.gz"
        subprocess.run(["curl", "-fsSL", "--retry", "2", "--connect-timeout", "15",
                        "--max-time", "120", "-o", str(archive), url], check=True)
        with archive.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                raise RuntimeError("A integridade do artefato não foi confirmada.")
        with tarfile.open(archive) as package:
            package.extractall(destination, filter="data")


def ensure_llama_swap():
    version = CFG["llama_swap"]
    filename, digest = CFG["swap_asset"]
    base = f"https://github.com/mostlygeek/llama-swap/releases/download/v{version}"
    with tempfile.TemporaryDirectory(dir=BIN_DIR) as temp:
        directory = Path(temp)
        extract_asset(f"{base}/{filename}", digest, directory)
        binary = next(directory.rglob("llama-swap"), None)
        if binary is None or not binary.is_file():
            raise RuntimeError("Binário do llama-swap não encontrado.")
        shutil.copy2(binary, BIN_DIR / "llama-swap")


def ensure_engine(env):
    if CFG["engine"] == "vllm":
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], check=True)
        return
    version = CFG["llama_cpp"]
    directory = BIN_DIR / f"llama-{version}-cuda"
    directory.mkdir()
    base = f"https://github.com/ggml-org/llama.cpp/releases/download/{version}"
    for filename, digest in CFG["cuda_assets"].items():
        extract_asset(f"{base}/{filename}", digest, directory)
    binary = next(directory.rglob("llama-server"), None)
    if binary is None or not binary.is_file():
        raise RuntimeError("Binário CUDA do llama-server não encontrado.")
    library_dirs = {str(binary.parent), *(str(path.parent) for path in directory.rglob("*.so*"))}
    existing_libraries = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join(
        [*sorted(library_dirs), *[entry for entry in existing_libraries.split(":") if entry]]
    )
    devices = subprocess.run([str(binary), "--list-devices"], env=env, capture_output=True,
                             text=True, check=True, timeout=30)
    if not re.search(r"\bCUDA\d+:", devices.stdout + devices.stderr):
        diagnostic = " ".join((devices.stdout + devices.stderr).split())[-400:]
        raise RuntimeError("O engine não reconheceu uma GPU CUDA. " + diagnostic)
    (BIN_DIR / "llama-server").symlink_to(binary)


def lru_cleanup(max_gb, incoming_size):
    limit = max_gb * (1024 ** 3)
    files = sorted(MODELS_DIR.glob("*.gguf"), key=lambda path: path.stat().st_atime)
    used = sum(path.stat().st_size for path in files)
    while used + incoming_size > limit and files:
        victim = files.pop(0)
        used -= victim.stat().st_size
        victim.unlink()
    if used + incoming_size > limit:
        raise RuntimeError("Os pesos excedem o limite de disco do perfil.")


def download_gguf():
    if CFG["engine"] != "llama-server":
        return
    try:
        import huggingface_hub
    except ModuleNotFoundError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                        "huggingface_hub[hf_xet]"], check=True)
        import huggingface_hub

    model = huggingface_hub.HfApi(token=False).model_info(
        CFG["hf_repo"], revision=CFG["hf_revision"], files_metadata=True,
    )
    candidates = [
        item for item in model.siblings or []
        if (fnmatch.fnmatchcase(item.rfilename, CFG["hf_filename"])
            or fnmatch.fnmatchcase(Path(item.rfilename).name, CFG["hf_filename"]))
        and item.rfilename.lower().endswith(".gguf")
        and not Path(item.rfilename).name.lower().startswith("mmproj")
        and not re.search(r"-\d{5}-of-\d{5}\.gguf$", item.rfilename)
    ]
    if len(candidates) != 1:
        raise RuntimeError("Escolha um único arquivo GGUF de texto, sem fragmentação.")
    weights = candidates[0]
    if weights.size is None:
        raise RuntimeError("O tamanho dos pesos não foi confirmado.")
    lru_cleanup(CFG["max_nvme_gb"], weights.size)

    downloader = (
        "import sys; from huggingface_hub import hf_hub_download; "
        "print(hf_hub_download(sys.argv[1], filename=sys.argv[2], revision=sys.argv[3], "
        "token=False, local_dir=sys.argv[4]))"
    )
    command = [sys.executable, "-c", downloader, CFG["hf_repo"], weights.rfilename,
               model.sha, str(MODELS_DIR / "_hf_dl")]
    try:
        result = subprocess.check_output(command, text=True)
    except subprocess.CalledProcessError:
        result = subprocess.check_output(command, text=True,
                                         env={**os.environ, "HF_HUB_DISABLE_XET": "1"})
    downloaded = Path(result.strip().splitlines()[-1])
    with downloaded.open("rb") as handle:
        if handle.read(4) != b"GGUF" or downloaded.stat().st_size != weights.size:
            raise RuntimeError("O arquivo baixado não corresponde aos pesos GGUF.")
    shutil.move(downloaded, MODELS_DIR / f"{CFG['slug']}.gguf")


def run_worker():
    if platform.system() != "Linux" or platform.machine() not in {"x86_64", "amd64"}:
        raise RuntimeError("O bootstrap do worker requer Linux x86_64.")
    env = os.environ.copy()
    ensure_llama_swap()
    ensure_engine(env)
    download_gguf()
    with open("/content/llama-swap.log", "w", encoding="utf-8") as log:
        engine = subprocess.Popen(
            [str(BIN_DIR / "llama-swap"), "-config", "/content/llama-swap.yaml",
             "-listen", f"127.0.0.1:{CFG['remote_port']}"],
            stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True,
        )
    try:
        engine.wait(timeout=2)
    except subprocess.TimeoutExpired:
        print(CFG["started_marker"], flush=True)
    else:
        raise RuntimeError(f"llama-swap encerrou durante o bootstrap ({engine.returncode}).")


try:
    run_worker()
except Exception as exc:
    diagnostic = " ".join(str(exc).split())[:500]
    print(f"{CFG['error_marker']} {type(exc).__name__}: {diagnostic}", flush=True)
    raise
'''.strip()


def build_worker_bootstrap_script(
    target_profile: ModelProfile, remote_port: int, max_nvme_gb: int, hf_token: str = "",
) -> str:
    """Return the worker script. The legacy hf_token argument is never serialized."""
    payload = {
        "slug": target_profile.slug,
        "hf_repo": target_profile.hf_repo,
        "hf_filename": target_profile.hf_filename,
        "hf_revision": target_profile.hf_revision,
        "engine": target_profile.engine,
        "remote_port": remote_port,
        "max_nvme_gb": max_nvme_gb,
        "llama_cpp": LLAMA_CPP,
        "llama_swap": LLAMA_SWAP,
        "cuda_assets": CUDA_ASSETS,
        "swap_asset": SWAP_ASSET,
        "started_marker": WORKER_STARTED,
        "error_marker": WORKER_ERROR,
    }
    return _BOOTSTRAP_TEMPLATE.replace("__PAYLOAD_JSON__", repr(json.dumps(payload)))
