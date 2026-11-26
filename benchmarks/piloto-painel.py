"""Exercise the panel and real Colab gateway for the reference 128k profiles."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import httpx
import uvicorn

PROFILES = {"T4": "qwen3.5-4b-t4-128k", "L4": "qwen3.5-9b-l4-128k"}
TARGET = 128_000


def measure_turn(client, thread, message):
    started = time.perf_counter()
    chunks = []
    metrics = {}
    event = ""
    result = {}
    first = None
    with client.stream("POST", f"/api/chat/conversations/{thread}/turns", json={
        "request_id": str(uuid4()), "text": message, "max_tokens": 32,
    }) as response:
        if response.is_error:
            response.read()
            raise RuntimeError(f"Chat HTTP {response.status_code}: {response.text[:260]}")
        for line in response.iter_lines():
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data = json.loads(line[5:])
                if event == "delta":
                    if first is None:
                        first = round(time.perf_counter() - started, 3)
                    chunks.append(data["text"])
                elif event == "metrics":
                    metrics.update(data.get("timings", {}))
                elif event == "done":
                    result = data
                elif event == "error":
                    raise RuntimeError(data["message"])
    if not result or first is None:
        raise RuntimeError("Chat terminou sem conteúdo ou confirmação final.")
    return {"response": "".join(chunks), "first_token_seconds": first, "timings": metrics,
            "chunks": len(chunks), **result}


def build_prompt(tunnel, profile):
    # Synthetic records and identifiers from the independent engine benchmark.
    records = [
        f"Audit {i:05d} Sector {i % 73:02d} Container M{(i * 17) % 503:03d}. "
        f"Inspected {i % 23 + 3} parcels before transit. Storage tier {i % 11}. "
        "The dispatch record is informational and carries no authorization code."
        for i in range(4600)
    ]
    records[200] = "Official record. Archive SILVER LYNX has authorization code ORCHID-4172."
    records[1600] = "Official record. Archive BLUE HERON has authorization code CEDAR-9831."

    def count(text):
        options = json.loads(profile["extra_body_json"])
        template = tunnel.post(f"/upstream/{profile['slug']}/apply-template", json={
            **options, "messages": [{"role": "user", "content": text}],
        }).raise_for_status().json()["prompt"]
        tokens = tunnel.post(f"/upstream/{profile['slug']}/tokenize", json={
            "content": template, "add_special": True, "parse_special": True,
        }).raise_for_status().json()["tokens"]
        return len(tokens)

    def prompt(rows, padding=0):
        return (
            "Answer from the records. Return only the authorization code of the named archive.\n"
            + "\n".join(records[:rows])
            + " archive" * padding
            + "\nQuestion: What is the authorization code for the SILVER LYNX archive?"
        )

    low, high = 1601, len(records)
    while high - low > 1:
        middle = (low + high) // 2
        if count(prompt(middle)) <= TARGET:
            low = middle
        else:
            high = middle
    missing = TARGET - count(prompt(low))
    if not 0 <= missing <= 100:
        raise RuntimeError("O tokenizer não conseguiu enquadrar o corpus em 128 mil tokens.")
    for padding in range(max(0, missing - 4), missing + 5):
        text = prompt(low, padding)
        if count(text) == TARGET:
            return text
    raise RuntimeError("O template não confirmou a contagem exata de 128 mil tokens.")


def status(client):
    return client.get("/api/status").raise_for_status().json()


def create_thread(client, profile):
    return client.post("/api/chat/conversations", json={
        "profile_slug": profile,
    }).raise_for_status().json()["id"]


def stop(client):
    response = client.post("/api/runtime/down")
    if response.is_error:
        raise RuntimeError(f"Desligamento HTTP {response.status_code}: {response.text[:400]}")
    state = response.json()["status"]
    if state["status"] != "SLEEPING" or state["tunnel_alive"]:
        raise RuntimeError("O gerenciador não confirmou a liberação do runtime.")


def run(client, tunnel, gpu, report):
    state = status(client)
    if state["dry_run"] or state["status"] != "SLEEPING":
        raise RuntimeError("O benchmark exige uma instância real e inativa.")
    usage = client.post("/api/usage/refresh").raise_for_status().json()["usage"]
    if usage["balance_cu"] < usage["hard_cap_min_balance"]:
        raise RuntimeError("O saldo está abaixo do limite configurado.")
    report["saldo_inicial"] = usage["balance_cu"]
    slug = PROFILES[gpu]
    profile = next(p for p in client.get("/api/profiles").raise_for_status().json() if p["slug"] == slug)
    report["perfil"] = {k: profile[k] for k in (
        "slug", "hf_revision", "hf_filename", "context_length", "kv_cache_type",
    )}

    def wake():
        started = time.perf_counter()
        response = client.post("/api/runtime/up", json={"profile_slug": slug})
        if response.is_error:
            raise RuntimeError(f"Provisionamento HTTP {response.status_code}: {response.text[:500]}")
        state = response.json()["status"]
        if state["active_gpu"] != gpu:
            raise RuntimeError(f"GPU efetivamente alocada: {state['active_gpu']}")
        report.setdefault("provisionamentos", []).append(round(time.perf_counter() - started, 3))

    try:
        wake()
        print(f"{gpu}: runtime pronto", flush=True)
        short = create_thread(client, slug)
        report["turno_curto"] = measure_turn(client, short, "What is 2+2? Answer briefly.")
        print(f"{gpu}: turno curto concluído", flush=True)
        client.post("/api/runtime/unlock").raise_for_status()
        thread = create_thread(client, slug)
        message = build_prompt(tunnel, profile)
        report["entrada_template"] = TARGET
        print(f"{gpu}: entrada calibrada, aguardando resposta de 128 mil tokens", flush=True)
        cold = measure_turn(client, thread, message)
        report["frio"] = cold
        measured = cold["timings"]
        if measured.get("prompt_n", 0) + measured.get("cache_n", 0) != TARGET:
            raise RuntimeError("A entrada medida pelo gateway divergiu dos 128 mil tokens esperados.")
        if "ORCHID-4172" not in cold["response"]:
            raise RuntimeError("O modelo não encontrou o primeiro código no corpus.")
        warm = measure_turn(client, thread, "Return only the authorization code for the BLUE HERON archive.")
        report["quente"] = warm
        if "CEDAR-9831" not in warm["response"] or warm["timings"].get("cache_n", 0) < TARGET * .95:
            raise RuntimeError("O segundo turno não atingiu o critério de resposta e cache.")
        print(f"{gpu}: aceite de contexto e cache concluído", flush=True)

        # A separate short conversation checks persistence without reprocessing the large corpus.
        client.post("/api/runtime/unlock").raise_for_status()
        saved = create_thread(client, slug)
        report["antes_de_recriar"] = measure_turn(
            client, saved, "Remember the test reference VIOLET-1927. Reply OK.",
        )
        stop(client)
        wake()
        restored = client.get(f"/api/chat/conversations/{saved}").raise_for_status().json()
        if len(restored["turns"]) != 1 or restored["turns"][0]["status"] != "complete":
            raise RuntimeError("O histórico não foi preservado.")
        report["apos_recriar"] = measure_turn(client, saved, "Return only the test reference I gave you.")
        if "VIOLET-1927" not in report["apos_recriar"]["response"]:
            raise RuntimeError("O novo runtime não respondeu usando o histórico salvo.")
    except Exception:
        try:
            stop(client)
            report["liberacao_confirmada"] = True
        except (httpx.HTTPError, RuntimeError) as cleanup_error:
            report["erro_de_liberacao"] = str(cleanup_error)
        raise
    else:
        stop(client)
        report["liberacao_confirmada"] = True
        try:
            final = client.post("/api/usage/refresh").raise_for_status().json()["usage"]
            report["saldo_final"] = final["balance_cu"]
        except httpx.HTTPError:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", choices=PROFILES, required=True)
    parser.add_argument("--porta", type=int, default=8093)
    parser.add_argument("--porta-tunel", type=int, default=8181)
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent / "resultados-colab"
    folder.mkdir(exist_ok=True)
    label = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    session = "painel-teste-" + uuid4().hex[:10]
    key = "sk-pilot-" + secrets.token_urlsafe(32)
    os.environ.update(
        DRY_RUN="false", MASTER_API_KEY=key,
        INFERENCE_API_KEY="sk-pilot-" + secrets.token_urlsafe(32),
        DATA_DIR=str(folder / ("gerenciador-" + label)), DATABASE_PATH="",
        ORCHESTRATOR_PORT=str(args.porta), TUNNEL_LOCAL_PORT=str(args.porta_tunel),
        COLAB_SESSION_NAME=session, COLAB_HIGH_MEM="false", WEB_SEARCH_VERIFIED_PROFILES="",
    )
    from colab_orchestrator.main import app

    server = uvicorn.Server(uvicorn.Config(
        app, host="127.0.0.1", port=args.porta, access_log=False, log_level="warning",
    ))
    worker = threading.Thread(target=server.run, daemon=True)
    worker.start()
    report = {"gpu": args.gpu, "inicio": label, "sessao": session, "aprovado": False}
    print(f"{args.gpu}: sessão de teste {session}", flush=True)
    try:
        deadline = time.monotonic() + 30
        while not server.started and worker.is_alive() and time.monotonic() < deadline:
            time.sleep(.1)
        if not server.started:
            raise RuntimeError("O gerenciador de teste não iniciou.")
        with (
            httpx.Client(base_url=f"http://127.0.0.1:{args.porta}", trust_env=False,
                         timeout=httpx.Timeout(900, connect=5),
                         headers={"Authorization": f"Bearer {key}"}) as client,
            httpx.Client(base_url=f"http://127.0.0.1:{args.porta_tunel}", trust_env=False,
                         timeout=httpx.Timeout(60, connect=5)) as tunnel,
        ):
            run(client, tunnel, args.gpu, report)
        report["aprovado"] = True
    except (httpx.HTTPError, KeyError, RuntimeError, ValueError) as exc:
        report["erro"] = str(exc)
        print(report["erro"], flush=True)
    finally:
        server.should_exit = True
        worker.join(timeout=45)
        output = folder / f"{label}-painel-{args.gpu}.json"
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Relatório: {output}", flush=True)
    return 0 if report["aprovado"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
