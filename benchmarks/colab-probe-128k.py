"""Benchmark efêmero do llama-server no kernel do Colab."""

import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener


BUILD = "b12644"
ASSETS = {
    f"llama-{BUILD}-bin-ubuntu-cuda-12.8-x64.tar.gz":
        "4c568a29e243757e27d64ab021490a32362975544f81e5950d3cc1ee3797dd34",
    f"cudart-llama-{BUILD}-bin-ubuntu-cuda-12.8-x64.tar.gz":
        "41fd62b03509633c3b4b249fc3b1fabd7356832b99bd4774eeae83e9f589c8a2",
}
MODELS = {
    "T4": ("Qwen3.5-4B", "e87f176479d0855a907a41277aca2f8ee7a09523"),
    "L4": ("Qwen3.5-9B", "3885219b6810b007914f3a7950a8d1b469d598a5"),
    "A100": ("Qwen3.5-27B", "3221f178a6b842d04f1fb42f1c413534adcc0a6a"),
}
CONTEXT = 131_072
PROMPT_TOKENS = 128_000
LOOPBACK_HTTP = build_opener(ProxyHandler({}))


def emit(stage, **fields):
    print("COLAB_TEST " + json.dumps({"etapa": stage, **fields}), flush=True)


def elapsed(started):
    return round(time.perf_counter() - started, 3)


def gpu_status():
    output = subprocess.check_output([
        "nvidia-smi", "-i", "0", "--query-gpu=name,driver_version,memory.total,memory.used",
        "--format=csv,noheader,nounits",
    ], text=True, timeout=10)
    name, driver, total, used = (item.strip() for item in output.splitlines()[0].split(","))
    return {"gpu": name, "driver": driver, "vram_total_mib": int(total), "vram_usada_mib": int(used)}


def keep_progress(done, progress_state):
    started = time.perf_counter()
    peak = 0
    while not done.wait(15):
        try:
            peak = max(peak, gpu_status()["vram_usada_mib"])
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        fields = {}
        if log := progress_state.get("server_log"):
            try:
                with log.open("rb") as handle:
                    handle.seek(max(0, log.stat().st_size - 16384))
                    tail = handle.read().decode("utf-8", errors="replace")
                matches = re.findall(r"prompt processing, n_tokens =\s*(\d+)", tail)
                if matches:
                    fields["ultimo_prefill_tokens"] = int(matches[-1])
            except OSError:
                pass
        emit("progresso", segundos=elapsed(started), pico_vram_amostrado_mib=peak, **fields)


def install_engine(directory):
    started = time.perf_counter()
    emit("engine_download_inicio", build=BUILD)
    for name, expected in ASSETS.items():
        address = f"https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}/{name}"
        archive = directory / name
        subprocess.run(["curl", "-fsSL", "--retry", "2", "--connect-timeout", "15", "--max-time", "180",
                        "-o", str(archive), address], check=True)
        with archive.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != expected:
            raise RuntimeError(f"SHA-256 inesperado para {name}.")
        with tarfile.open(archive) as package:
            package.extractall(directory, filter="data")
        archive.unlink()
    binary = next(directory.rglob("llama-server"))
    lib_dirs = {str(binary.parent), *(str(item.parent) for item in directory.rglob("*.so*"))}
    env = {**os.environ, "LD_LIBRARY_PATH": ":".join([*sorted(lib_dirs), os.getenv("LD_LIBRARY_PATH", "")])}
    version = subprocess.run([str(binary), "--version"], env=env, capture_output=True, text=True, timeout=20)
    if version.returncode:
        raise RuntimeError(f"llama-server --version falhou. {version.stderr[-1000:]}")
    devices = subprocess.run([str(binary), "--list-devices"], env=env, capture_output=True, text=True, timeout=30)
    summary = [line.strip() for line in (devices.stdout + devices.stderr).splitlines()
               if "CUDA" in line or "Device 0" in line]
    if devices.returncode or not summary:
        raise RuntimeError(f"Dispositivo CUDA indisponível para {BUILD}. {devices.stderr[-1000:]}")
    emit("engine", segundos=elapsed(started), build=BUILD, dispositivos=summary[-12:])
    return binary, env


def download_model(directory, spec):
    name, revision = spec
    emit("pesos_download_inicio", modelo=name, revisao=revision, quantizacao="Q4_K_M")
    from huggingface_hub import hf_hub_download

    started = time.perf_counter()
    weights = Path(hf_hub_download(repo_id=f"unsloth/{name}-GGUF", revision=revision,
                                   filename=f"{name}-Q4_K_M.gguf", local_dir=directory, token=False))
    with weights.open("rb") as handle:
        if handle.read(4) != b"GGUF":
            raise RuntimeError("O arquivo de pesos não tem cabeçalho GGUF.")
    emit("pesos", segundos=elapsed(started), tamanho_bytes=weights.stat().st_size)
    return weights


def request(base, path, body=None, timeout=45):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    return LOOPBACK_HTTP.open(Request(base + path, data=data, headers=headers), timeout=timeout)


def json_request(base, path, body=None, timeout=45):
    with request(base, path, body, timeout) as response:
        return json.load(response)


def wait_ready(base, process, log):
    deadline = time.monotonic() + 160
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"llama-server saiu ({process.returncode}). {log.read_text(errors='replace')[-1800:]}")
        try:
            if json_request(base, "/health", timeout=3).get("status") == "ok":
                return
        except (OSError, ValueError):
            pass
        time.sleep(1)
    raise RuntimeError(f"O servidor não ficou pronto em 160 segundos. {log.read_text(errors='replace')[-1400:]}")


def stream(base, path, body, openai):
    started = time.perf_counter()
    first = None
    finished = False
    chunks = []
    timings = {}
    with request(base, path, body, timeout=1000) as response:
        if response.headers.get_content_type() != "text/event-stream":
            raise RuntimeError("A resposta do modelo veio sem streaming SSE.")
        for raw in response:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                finished = True
                break
            item = json.loads(payload)
            if item.get("error"):
                raise RuntimeError(f"Inferência com erro. {str(item['error'])[:600]}")
            choices = item.get("choices") or []
            if openai:
                choice = choices[0] if choices else {}
                content = (choice.get("delta") or {}).get("content")
                finished = finished or bool(choice.get("finish_reason"))
            else:
                content = item.get("content")
                finished = finished or bool(item.get("stop"))
            if content:
                first = elapsed(started) if first is None else first
                chunks.append(content)
            if item.get("timings"):
                timings = item["timings"]
    if first is None or not finished:
        raise RuntimeError("Streaming terminou sem conteúdo ou evento final.")
    return {"texto": "".join(chunks).strip(), "primeiro_token_s": first, "segundos": elapsed(started),
            "fragmentos_sse": len(chunks), "timings": timings}


def tokenize(base, text):
    return json_request(base, "/tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"]


def long_prompt(base):
    start = tokenize(base, "<|im_start|>system\nAnswer from the records. Return only the authorization "
                     "code of the named archive.<|im_end|>\n<|im_start|>user\nRecords from the warehouse:\n")
    records = "".join(
        f"Audit {index:05d} Sector {index % 73:02d} Container M{(index * 17) % 503:03d}. "
        f"Inspected {index % 23 + 3} parcels before transit. Storage tier {index % 11}. "
        "The dispatch record is informational and carries no authorization code.\n"
        for index in range(4600)
    )
    filler = tokenize(base, records)
    first = tokenize(base, "\nOfficial record. Archive SILVER LYNX has authorization code ORCHID-4172.\n")
    second = tokenize(base, "\nOfficial record. Archive BLUE HERON has authorization code CEDAR-9831.\n")
    end = tokenize(base, "\nQuestion: What is the authorization code for the SILVER LYNX archive? "
                   "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    to_fill = PROMPT_TOKENS - len(start) - len(first) - len(second) - len(end)
    if len(filler) < to_fill:
        raise RuntimeError("O corpus ficou abaixo do tamanho exigido em tokens.")
    return [*start, *filler[:6500], *first, *filler[6500:65000], *second,
            *filler[65000:to_fill], *end]


def complete(base, stage, tokens, expected):
    emit(stage + "_inicio", prompt_tokens=len(tokens))
    result = stream(base, "/completion", {
        "prompt": tokens, "n_predict": 20, "temperature": 0, "stream": True,
        "cache_prompt": True, "id_slot": 0, "stop": ["<|im_end|>"],
    }, openai=False)
    measured = result["timings"]
    if "prompt_n" not in measured or "cache_n" not in measured:
        raise RuntimeError("O servidor não retornou a contagem de tokens processados e reaproveitados.")
    verified = bool(re.search(rf"(?<![\w-]){re.escape(expected)}(?![\w-])", result["texto"]))
    emit(stage, **result, esperado=expected, recuperacao_correta=verified, prompt_tokens=len(tokens),
         tokens_processados=measured["prompt_n"], tokens_do_cache=measured["cache_n"], **gpu_status())
    return result["texto"], measured, verified


def exercise(base, model):
    emit("chat_openai_inicio")
    models = json_request(base, "/v1/models")
    if model not in [item["id"] for item in models["data"]]:
        raise RuntimeError("O modelo carregado não apareceu no catálogo OpenAI.")
    short = stream(base, "/v1/chat/completions", {
        "model": model, "messages": [{"role": "user", "content": "What is 2 + 2? Answer briefly."}],
        "max_tokens": 20, "temperature": 0, "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }, openai=True)
    emit("chat_openai", **short)

    started = time.perf_counter()
    tokens = long_prompt(base)
    if len(tokens) != PROMPT_TOKENS:
        raise RuntimeError("A contagem de tokens do corpus não atingiu o tamanho exato.")
    emit("tokenizacao", segundos=elapsed(started), prompt_tokens=len(tokens))
    reply, cold, first_ok = complete(base, "turno_longo", tokens, "ORCHID-4172")
    follow = tokenize(base, reply + "<|im_end|>\n<|im_start|>user\nWhat is the authorization code "
                      "for the BLUE HERON archive?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    if len(tokens) + len(follow) + 20 >= CONTEXT:
        raise RuntimeError("O segundo turno ficaria sem espaço para gerar resposta.")
    _, warm, second_ok = complete(base, "turno_com_cache", [*tokens, *follow], "CEDAR-9831")
    if cold["cache_n"] + cold["prompt_n"] < PROMPT_TOKENS:
        raise RuntimeError("O servidor processou menos de 128 mil tokens no turno longo.")
    emit("validacao", primeiro_turno_correto=first_ok, segundo_turno_correto=second_ok,
         reaproveitamento_maior_que_95_porcento=warm["cache_n"] >= int(PROMPT_TOKENS * 0.95))


def run_server(directory, binary, env, weights, model):
    with socket.socket() as port_probe:
        port_probe.bind(("127.0.0.1", 0))
        port = port_probe.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    log = directory / "llama-server.log"
    argv = [str(binary), "--model", str(weights), "--alias", model, "--host", "127.0.0.1", "--port", str(port),
            "--ctx-size", str(CONTEXT), "--parallel", "1", "--n-gpu-layers", "999", "--fit", "off",
            "--flash-attn", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
            "--batch-size", "2048", "--ubatch-size", "512", "--jinja", "--no-webui", "--no-context-shift"]
    started = time.perf_counter()
    emit("carregamento_inicio", contexto=CONTEXT, cache_k="q8_0", cache_v="q8_0")
    with log.open("w", encoding="utf-8") as output:
        process = subprocess.Popen(argv, env=env, stdout=output, stderr=subprocess.STDOUT)
        try:
            wait_ready(base, process, log)
            relevant = [line for line in log.read_text(errors="replace").splitlines()
                        if any(marker in line for marker in ("offloaded", "KV buffer", "n_ctx =", "n_ctx_seq"))]
            emit("carregamento", segundos=elapsed(started), alocacao_engine=relevant[-16:], **gpu_status())
            exercise(base, model)
        finally:
            stopped = time.perf_counter()
            process.terminate()
            try:
                process.wait(15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(5)
            try:
                json_request(base, "/health", timeout=3)
            except HTTPError as error:
                raise RuntimeError("O serviço HTTP ainda respondeu depois do encerramento.") from error
            except URLError:
                emit("servidor_desligado", segundos=elapsed(stopped), **gpu_status())
            else:
                raise RuntimeError("A porta continuou disponível depois de encerrar o servidor.")


def main(requested):
    info = gpu_status()
    emit("cuda", **info)
    if requested not in MODELS or requested.lower() not in info["gpu"].lower():
        raise RuntimeError(f"GPU entregue ({info['gpu']}) difere da configuração solicitada ({requested}).")
    print("Iniciando a prova de contexto no Colab.", flush=True)
    finished = threading.Event()
    progress_state = {}
    progress = threading.Thread(target=keep_progress, args=(finished, progress_state), daemon=True)
    progress.start()
    try:
        with tempfile.TemporaryDirectory(prefix="colab-contexto-", dir="/content") as scratch:
            directory = Path(scratch)
            progress_state["server_log"] = directory / "llama-server.log"
            if shutil.disk_usage(directory).free < 25_000_000_000:
                raise RuntimeError("Disco insuficiente para baixar o engine e os pesos.")
            spec = MODELS[requested]
            engine, env = install_engine(directory)
            weights = download_model(directory, spec)
            run_server(directory, engine, env, weights, spec[0])
    except Exception as error:
        emit("erro_kernel", tipo=type(error).__name__, detalhe=str(error)[:2000])
        raise
    finally:
        finished.set()
        progress.join(15)
    emit("concluido", modo="contexto128")


if __name__ == "__main__":
    main(globals()["COLAB_TEST_GPU"])
