"""Testa acesso e execução no Google Colab com o CLI oficial."""

import argparse
import importlib.metadata
import json
import math
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path


HERE = Path(__file__).resolve().parent
PROBE = HERE / "colab-probe.py"
PROBE_LONG = HERE / "colab-probe-128k.py"
SESSION_LINE = re.compile(r"^\[([^\]]+)\]\s+(\S+)\s+\|\s+Hardware:", re.MULTILINE)
NUMBER = r"(-?\d+(?:\.\d+)?)"
BALANCE = re.compile(rf"^Current balance:\s*{NUMBER}\s+compute units", re.MULTILINE)
RATE = re.compile(rf"^Usage rate:\s*{NUMBER}/hr", re.MULTILINE)
ASSIGNMENTS = re.compile(r"^Active assignments:\s*(\d+)", re.MULTILINE)
PROBE_PREFIX = "COLAB_TEST "


class ProbeError(Exception):
    pass


def classify(message):
    message = message.lower()
    known = (
        (("authorization code", "authorize colab-cli", "invalid_grant"),
         "Autorização Google pendente ou expirada. Execute login no terminal."),
        (("defaultcredentialserror", "default credentials were not found"),
         "Credenciais ADC indisponíveis para este usuário."),
        (("could not read the oauth token", "keyring is locked"),
         "Falha ao ler a credencial do cofre do sistema."),
        (("proxyerror", "connection refused", "connectionerror", "connecttimeout",
          "getaddrinfo", "failed to establish", "timed out"),
         "Falha de conectividade ou timeout com o Colab."),
        (("allocation refused", "too many active sessions", "backend rejected accelerator"),
         "O Colab recusou a alocação por disponibilidade, cota ou acesso ao acelerador."),
        (("publickey", "no ssh public key", "invalid format", "permission denied"),
         "Falha de permissão ou autenticação SSH."),
        (("no module named",), "Dependência ausente no Python que executou a etapa."),
    )
    for fragments, reason in known:
        if any(fragment in message for fragment in fragments):
            return reason
    return "O CLI não concluiu a etapa. Consulte o comando indicado no terminal local."


class ColabTest:
    def __init__(self, args):
        self.args = args
        self.cli = [sys.executable, "-m", "colab_cli.cli", f"--auth={args.auth}"]
        self.report = {
            "modo": args.modo,
            "inicio_utc": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(),
            "sistema_local": platform.system(),
            "autenticacao": args.auth,
            "etapas": [],
        }

    def call_kernel(self, args, code, timeout):
        command = [*self.cli, *args]
        events = self.report.setdefault("eventos_no_kernel", [])
        lines = []
        with subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            encoding="utf-8", errors="replace",
        ) as process:
            def read():
                for line in process.stdout:
                    lines.append(line)
                    if not line.startswith(PROBE_PREFIX):
                        continue
                    try:
                        event = json.loads(line[len(PROBE_PREFIX):])
                        events.append(event)
                        label = event.get("etapa")
                        if label == "progresso":
                            tokens = event.get("ultimo_prefill_tokens")
                            prefill = f" Último prefill: {tokens:,} tokens." if tokens is not None else ""
                            print(f"Kernel ativo há {event['segundos']:.0f}s. "
                                  f"Pico de VRAM amostrado: {event['pico_vram_amostrado_mib']} MiB."
                                  + prefill, flush=True)
                        else:
                            detail = f" {event['detalhe']}" if label == "erro_kernel" else ""
                            print(f"Kernel: {label}.{detail}", flush=True)
                    except (ValueError, KeyError, TypeError):
                        continue

            reader = threading.Thread(target=read, daemon=True)
            reader.start()
            try:
                process.stdin.write(code)
                process.stdin.close()
                process.wait(timeout=timeout)
            except BaseException:
                process.kill()
                process.wait()
                raise
            finally:
                reader.join()
        return subprocess.CompletedProcess(command, process.returncode, "".join(lines), "")

    def call(self, stage, args, timeout=45, code=None):
        started = time.perf_counter()
        record = {"etapa": stage, "comando": f"colab {args[0]}"}
        self.report["etapas"].append(record)
        try:
            stdin = {"stdin": subprocess.DEVNULL} if code is None else {"input": code}
            if self.args.modo == "contexto128" and stage == "execucao":
                result = self.call_kernel(args, code, timeout)
            else:
                result = subprocess.run(
                    [*self.cli, *args], **stdin, capture_output=True,
                    encoding="utf-8", errors="replace", timeout=timeout,
                )
            record["saida"] = result.returncode
            if result.returncode != 0:
                record["diagnostico"] = classify(result.stderr + result.stdout)
                raise ProbeError(f"{stage} (código {result.returncode}). {record['diagnostico']}")
            return result.stdout
        except subprocess.TimeoutExpired:
            record["timeout"] = True
            raise ProbeError(f"{stage} excedeu {timeout}s.") from None
        finally:
            record["segundos"] = round(time.perf_counter() - started, 3)
            print(f"{stage}: {record['segundos']:.3f}s", flush=True)

    def usage(self, stage):
        output = self.call(stage, ["usage"])
        balance, rate, assignments = (pattern.search(output) for pattern in (BALANCE, RATE, ASSIGNMENTS))
        if balance is None or rate is None or assignments is None:
            raise ProbeError("O formato de colab usage não corresponde ao CLI de referência.")
        return {"saldo_cu": float(balance[1]), "taxa_cu_h": float(rate[1]), "ativos": int(assignments[1])}

    def sessions(self, stage):
        output = self.call(stage, ["sessions"])
        sessions = {endpoint: name for name, endpoint in SESSION_LINE.findall(output)}
        if not sessions and "No active sessions found on server." not in output:
            raise ProbeError("O formato de colab sessions não permite confirmar os runtimes ativos.")
        return sessions

    def check_ssh(self):
        ssh = shutil.which("ssh")
        if ssh is None:
            raise ProbeError("Instale o cliente OpenSSH para usar --ssh.")
        try:
            result = subprocess.run([ssh, "-V"], stdin=subprocess.DEVNULL,
                                    capture_output=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise ProbeError("O cliente OpenSSH local falhou no pré-teste.") from error
        if result.returncode != 0 or b"OpenSSH" not in result.stderr + result.stdout:
            raise ProbeError("O cliente OpenSSH está indisponível neste ambiente.")

    def cleanup(self, session, baseline, endpoint):
        started = time.perf_counter()
        for attempt in (1, 2):
            try:
                self.call(f"desligamento_{attempt}", ["stop", "-s", session], timeout=30)
            except ProbeError:
                pass
            try:
                active = self.sessions(f"confirmacao_desligamento_{attempt}")
            except ProbeError:
                continue
            unknown = sum(name == "?" and key not in baseline for key, name in active.items())
            self.report["novos_runtimes_sem_nome"] = unknown
            if session not in active.values() and endpoint not in active and (endpoint or not unknown):
                self.report["desligamento_confirmado_s"] = round(time.perf_counter() - started, 3)
                return True
            if attempt == 1:
                time.sleep(2)
        return False

    def runtime(self, baseline):
        session = f"colab-teste-{uuid.uuid4().hex[:12]}"
        self.report["sessao_de_teste"] = session
        print(f"Sessão de teste: {session}", flush=True)
        endpoint = None
        gpu = self.args.gpu if self.args.modo in {"gpu", "llm", "contexto128"} else None
        self.report["gpu_solicitada"] = gpu
        try:
            new = ["new", "-s", session]
            if gpu:
                new += ["--gpu", gpu]
            self.call("provisionamento", new, timeout=150)
            running = self.sessions("sessao_provisionada")
            endpoint = next((key for key, name in running.items() if name == session), None)
            if endpoint is None:
                raise ProbeError("Sessão criada sem confirmação em colab sessions.")

            remote = f"/content/{session}.py"
            long_context = self.args.modo == "contexto128"
            probe = PROBE_LONG if long_context else PROBE
            self.call("upload", ["upload", "-s", session, str(probe), remote], timeout=40)
            settings = {"COLAB_TEST_MODE": self.args.modo, "COLAB_TEST_GPU": gpu}
            loader = (f"import runpy\nrunpy.run_path({remote!r}, run_name='__main__', "
                      f"init_globals={settings!r})\n")
            limit = 1150 if long_context else (180 if self.args.modo == "llm" else 90)
            remote_timeout = 0 if long_context else limit
            output = self.call("execucao", ["exec", "-s", session, "--timeout", str(remote_timeout)],
                               timeout=limit + 20, code=loader)
            events = [json.loads(line[len(PROBE_PREFIX):]) for line in output.splitlines()
                      if line.startswith(PROBE_PREFIX)]
            self.report["eventos_no_kernel"] = events
            if not events or events[-1].get("etapa") != "concluido":
                last = events[-1].get("etapa") if events else "nenhuma"
                raise ProbeError(f"O kernel não confirmou a conclusão. Última etapa registrada: {last}.")
            if gpu and not any(event.get("etapa") == "cuda" and gpu.lower() in event.get("gpu", "").lower()
                               for event in events):
                raise ProbeError(f"A GPU entregue difere da GPU solicitada ({gpu}).")

            if self.args.ssh:
                ssh = ["ssh", "-s", session]
                if self.args.identidade:
                    ssh += ["-i", str(self.args.identidade)]
                result = self.call("ssh", [*ssh, "--", "echo", "COLAB_TEST_SSH"], timeout=30)
                if "COLAB_TEST_SSH" not in result.splitlines():
                    raise ProbeError("O comando SSH não devolveu o resultado esperado.")
        finally:
            self.report["desligamento_confirmado"] = self.cleanup(session, baseline, endpoint)
            if not self.report["desligamento_confirmado"]:
                print(f"Desligamento sem confirmação. Confira colab sessions e a sessão {session} no Colab.",
                      file=sys.stderr, flush=True)

    def run(self):
        self.report["google_colab_cli"] = importlib.metadata.version("google-colab-cli")
        self.call("cli_local", ["version"], timeout=25)
        if self.args.modo == "local":
            self.call("ajuda_exec", ["exec", "--help"], timeout=25)
            self.call("ajuda_ssh", ["ssh", "--help"], timeout=25)
            return True
        if self.args.ssh:
            self.check_ssh()

        before = self.usage("consumo_antes")
        self.report["consumo_antes"] = before
        baseline = self.sessions("sessoes_antes")
        self.report["sessoes_antes"] = len(baseline)
        print(f"Saldo da conta: {before['saldo_cu']:.2f} CUs. Sessões visíveis: {len(baseline)}.", flush=True)
        if self.args.modo == "acesso":
            return True
        if self.args.saldo_minimo is not None and before["saldo_cu"] < self.args.saldo_minimo:
            raise ProbeError(f"Saldo abaixo do mínimo informado de {self.args.saldo_minimo:g} CUs.")

        try:
            self.runtime(baseline)
        finally:
            try:
                after = self.usage("consumo_depois")
                self.report["consumo_depois"] = after
                self.report["variacao_saldo_conta_cu"] = round(after["saldo_cu"] - before["saldo_cu"], 2)
            except ProbeError as error:
                self.report["erro_consumo_depois"] = str(error)
        return self.report.get("desligamento_confirmado") and "consumo_depois" in self.report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modo", nargs="?", default="local",
                        choices=("local", "login", "acesso", "cpu", "gpu", "llm", "contexto128"))
    parser.add_argument("--auth", default="oauth2", choices=("oauth2", "adc"))
    parser.add_argument("--gpu", default="T4", choices=("T4", "L4", "A100"))
    parser.add_argument("--saldo-minimo", type=float, help="Saldo em CUs exigido antes de provisionar.")
    parser.add_argument("--ssh", action="store_true", help="Prova adicional de SSH na sessão do teste.")
    parser.add_argument("--identidade", type=Path, help="Caminho para uma chave OpenSSH existente.")
    parser.add_argument("--relatorios", type=Path, default=HERE / "resultados-colab")
    args = parser.parse_args()
    if args.saldo_minimo is not None and (not math.isfinite(args.saldo_minimo) or args.saldo_minimo < 0):
        parser.error("O saldo mínimo deve ser um número finito e não negativo.")
    if args.ssh and args.modo not in {"cpu", "gpu", "llm", "contexto128"}:
        parser.error("--ssh requer um teste remoto.")
    if args.identidade and (not args.ssh or not args.identidade.expanduser().is_file()):
        parser.error("--identidade requer --ssh e uma chave existente.")
    if args.identidade:
        args.identidade = args.identidade.expanduser().resolve()
    required_probe = PROBE_LONG if args.modo == "contexto128" else PROBE
    if args.modo in {"cpu", "gpu", "llm", "contexto128"} and not required_probe.is_file():
        parser.error(f"Arquivo da prova não encontrado em {required_probe}.")

    test = ColabTest(args)
    if args.modo == "login":
        if not sys.stdin.isatty():
            parser.error("Abra um terminal interativo para autorizar sua conta Google.")
        return subprocess.call([*test.cli, "usage"])

    args.relatorios.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_file = args.relatorios / f"{stamp}-{args.modo}-{uuid.uuid4().hex[:8]}.json"
    ok = False
    try:
        ok = bool(test.run())
    except KeyboardInterrupt:
        test.report["erro"] = "Teste interrompido no terminal. Confira a confirmação de desligamento."
    except importlib.metadata.PackageNotFoundError:
        test.report["erro"] = "google-colab-cli ausente no Python que executou o roteiro."
    except (ProbeError, OSError, ValueError) as error:
        test.report["erro"] = str(error)
    finally:
        test.report["ok"] = ok
        report_file.write_text(json.dumps(test.report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if error := test.report.get("erro"):
            print(error, file=sys.stderr)
        print(f"Relatório: {report_file}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
