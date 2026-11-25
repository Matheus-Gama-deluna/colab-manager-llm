# Benchmark Colab com 128 mil tokens

Prova independente do gerenciador executada no Colab em 25 de novembro de 2026. A sessão usou `google-colab-cli` 0.8.0 e `llama.cpp` b12644 com o pacote CUDA 12.8. Os modelos Qwen3.5 quantizados em `Q4_K_M` foram obtidos do catálogo público da Unsloth. As revisões e os hashes dos artefatos do engine estão no [código da prova](../../benchmarks/colab-probe-128k.py).

## Protocolo

1. Consultar saldo e sessões. Provisionar uma sessão única e confirmar que aparece na listagem.
2. Transferir a prova. Verificar os arquivos do engine por SHA-256 e baixar os pesos da revisão fixada.
3. Subir o `llama-server` em loopback com 131.072 tokens de janela, um slot e cache K/V `q8_0`. Executar um chat curto em `/v1/chat/completions` com SSE.
4. Enviar exatamente 128.000 tokens de um corpus sintético e pedir um código presente no trecho inicial. Enviar o segundo turno com o mesmo prefixo e uma pergunta sobre um código diferente, presente mais adiante.
5. Medir tempo até o primeiro fragmento SSE, memória da GPU e contadores do engine. Encerrar o servidor local da sessão, executar `colab stop` e confirmar a liberação na listagem.

## Resultados

| Métrica | Tesla T4 · Qwen3.5 4B | NVIDIA L4 · Qwen3.5 9B |
| --- | ---: | ---: |
| Provisionamento | 12,60 s | 5,58 s |
| Pesos GGUF | 2,74 GB | 5,68 GB |
| Download dos pesos | 23,07 s | 16,98 s |
| Carregamento até o healthcheck | 72,24 s | 3,01 s |
| Primeiro token do chat curto | 132,59 s | 0,10 s |
| Primeiro token do turno de 128.000 tokens | 189,45 s | 71,34 s |
| Primeiro token do turno com cache | 0,30 s | 0,25 s |
| VRAM máxima observada | 5,54 GiB | 7,85 GiB |
| Duração do ciclo | 8 min 26 s | 2 min 15 s |

Os dois modelos devolveram os dois códigos esperados. O primeiro turno processou 128.000 tokens com cache vazio. O segundo reutilizou 128.008 e processou 26 novos. O consumo em execução indicado pelo CLI foi de 1,24 CU/h na T4 e 2,33 CU/h na L4. Ao final, a listagem confirmou que as sessões de teste foram liberadas.

Os tempos descrevem as duas combinações observadas de GPU, modelo e runtime. A VRAM foi amostrada com `nvidia-smi`. O tempo até o primeiro token é medido a partir do envio de cada requisição. O ciclo inclui chamadas do CLI e confirmação da liberação. A taxa de CUs é da conta no instante da leitura. As medições são de uma execução por combinação e não caracterizam variabilidade de desempenho.

## Reproduzir

```bash
uv sync --locked
uv run --locked python benchmarks/testar-colab.py login
uv run --locked python benchmarks/testar-colab.py acesso
uv run --locked python benchmarks/testar-colab.py cpu
uv run --locked python benchmarks/testar-colab.py contexto128 --gpu T4 --saldo-minimo 15
uv run --locked python benchmarks/testar-colab.py contexto128 --gpu L4 --saldo-minimo 15
```

Execute uma GPU por vez e cole o código de autorização no terminal quando solicitado pelo Google. `--saldo-minimo 15` é um piso de saldo antes de provisionar. Escolha o valor adequado à sua conta. As provas remotas podem consumir CUs. Os JSONs são gravados em `benchmarks/resultados-colab`, pasta ignorada pelo Git. O relatório identifica a sessão de teste se for necessário acompanhar um desligamento pendente.

O roteiro também aceita `--gpu A100` e usa o Qwen3.5 27B nessa combinação. A medição em A100 segue pendente.
