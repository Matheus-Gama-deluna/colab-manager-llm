"""Código curto enviado ao kernel do Colab pelo roteiro de teste."""

import json
import platform
import re
from pathlib import Path
from time import perf_counter


MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"


def emit(stage, **values):
    print("COLAB_TEST " + json.dumps({"etapa": stage, **values}), flush=True)


class FirstTokenTimer:
    def __init__(self, started):
        self.started = started
        self.prompt_seen = False
        self.seconds = None

    def put(self, _tokens):
        if self.prompt_seen and self.seconds is None:
            self.seconds = perf_counter() - self.started
        self.prompt_seen = True

    def end(self):
        pass


def infer(torch):
    emit("download_inicio", modelo=MODEL, revisao=REVISION)
    from huggingface_hub import snapshot_download

    started = perf_counter()
    files = snapshot_download(
        repo_id=MODEL,
        revision=REVISION,
        token=False,
        allow_patterns=[
            "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
            "special_tokens_map.json", "merges.txt", "vocab.json", "model.safetensors",
        ],
        max_workers=2,
    )
    emit("download", segundos=round(perf_counter() - started, 3),
         pesos_bytes=(Path(files) / "model.safetensors").stat().st_size)

    emit("carregamento_inicio")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    started = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    tokenizer = AutoTokenizer.from_pretrained(files, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        files, local_files_only=True, use_safetensors=True, torch_dtype=torch.float16,
    ).to("cuda").eval()
    torch.cuda.synchronize()
    emit("carregamento", segundos=round(perf_counter() - started, 3))

    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "What is 2 + 2? Reply with only the number."}],
        tokenize=False, add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to("cuda")
    torch.cuda.synchronize()
    started = perf_counter()
    timer = FirstTokenTimer(started)
    with torch.inference_mode():
        output = model.generate(
            **inputs, do_sample=False, max_new_tokens=8,
            pad_token_id=tokenizer.eos_token_id, streamer=timer,
        )
    torch.cuda.synchronize()
    count = output.shape[-1] - inputs.input_ids.shape[-1]
    if count <= 0 or timer.seconds is None:
        raise RuntimeError("A inferência terminou sem entregar tokens.")
    answer = tokenizer.decode(output[0, inputs.input_ids.shape[-1]:], skip_special_tokens=True).strip()
    mentions_expected_answer = bool(re.search(r"\b(?:4|four)\b", answer, flags=re.IGNORECASE))
    emit("inferencia", tokens=count, resposta=answer, menciona_resposta_esperada=mentions_expected_answer,
         primeiro_token_s=round(timer.seconds, 3),
         segundos=round(perf_counter() - started, 3),
         pico_vram_pytorch_bytes=torch.cuda.max_memory_allocated())


def main(mode):
    emit("kernel", python=platform.python_version(), sistema=platform.system())
    if mode == "cpu":
        emit("cpu", checksum=sum(range(100_000)))
    else:
        emit("cuda_importacao_inicio")
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA indisponível no runtime entregue.")
        device = torch.cuda.get_device_properties(0)
        matrix = torch.ones((256, 256), device="cuda")
        if (matrix @ matrix)[0, 0].item() != 256.0:
            raise RuntimeError("Resultado inesperado no teste CUDA.")
        emit("cuda", gpu=device.name, vram_bytes=device.total_memory,
             torch=str(torch.__version__), cuda=torch.version.cuda)
        if mode == "llm":
            infer(torch)
    emit("concluido", modo=mode)


if __name__ == "__main__":
    main(globals().get("COLAB_TEST_MODE", "cpu"))
