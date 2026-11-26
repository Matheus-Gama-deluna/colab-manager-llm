# Colab Manager LLM

Gerenciador experimental de runtimes para inferência de modelos no Google Colab. O projeto reúne um painel FastAPI, um catálogo SQLite, um adaptador para o CLI oficial do Colab e um gateway com rotas compatíveis com OpenAI. O código de teste também permite medir o ciclo de uma GPU diretamente no Colab, do provisionamento à liberação.

## Abrir o painel local

Use Python 3.12 ou superior e [uv](https://docs.astral.sh/uv/). A configuração de exemplo inicia em `DRY_RUN=true`, com saldo, respostas e ações de runtime simulados.

```bash
uv sync --locked
cp .env.example .env
uv run python -c "import secrets; print('sk-colab-' + secrets.token_urlsafe(32))"
```

No PowerShell, use `Copy-Item .env.example .env` para criar o arquivo. Substitua `MASTER_API_KEY` no `.env` pela chave gerada e inicie o servidor.

```bash
uv run --locked uvicorn colab_orchestrator.main:app --host 127.0.0.1 --port 8090 --env-file .env
```

Abra [o painel local](http://127.0.0.1:8090/) e informe a chave no campo `MASTER_API_KEY` para usar os botões de controle. O painel reúne status, perfis, TTL, saldo e eventos. A API interativa está em [Swagger UI](http://127.0.0.1:8090/docs). Consulte o [guia de operação](docs/03-OPERACAO-E-INTEGRACOES.md) para os detalhes de configuração.

## Chat e catálogo no painel

1. Abra o painel e informe a chave de administração. Em **Chat no Colab**, escolha um perfil e clique em **Nova conversa**.
2. Clique em **Ligar perfil da conversa**. Assim que o modelo estiver pronto, envie uma mensagem. A resposta aparece em tempo real.
3. Reabra uma conversa pela lista. O gerenciador guarda mensagens, fontes e preferência de busca no SQLite. Para retomar em outro runtime, inicie o perfil da conversa.
4. Em **Importar GGUF do Hugging Face**, confira o tamanho, a revisão e a quantização pelo link de um arquivo público. Escolha GPU, contexto e cache e adicione o perfil experimental.

O catálogo inclui Qwen3.5 4B para T4 e Qwen3.5 9B para L4. **Benchmark no motor** indica a prova direta documentada. **Validado pelo gateway** depende de evidência do piloto para a configuração exata. [Benchmark de 128 mil tokens](docs/benchmarks/contexto-128k.md)

Em `DRY_RUN`, digite “Pesquise quais GPUs o Colab oferece hoje” para exercitar o fluxo com uma fonte simulada. Em modo real, configure a chave do provedor no servidor e use os perfis certificados. [Guia de operação](docs/03-OPERACAO-E-INTEGRACOES.md#piloto-do-chat-e-da-busca-web)

## Resultados reais de 128 mil tokens

Dois testes no Colab usaram `llama-server`, GGUF `Q4_K_M`, janela de 131.072 tokens e cache KV `q8_0`. Ambos os modelos recuperaram a informação esperada nos dois turnos.

| GPU e modelo | Primeiro token, 128.000 tokens novos | Primeiro token, segundo turno | Pico observado de VRAM |
| --- | ---: | ---: | ---: |
| T4 · Qwen3.5 4B | 189,45 s | 0,30 s | 5,54 GiB |
| L4 · Qwen3.5 9B | 71,34 s | 0,25 s | 7,85 GiB |

Nos dois testes, o segundo turno aproveitou 128.008 tokens de cache e processou 26 novos. As medições foram feitas dentro do runtime, com o servidor em loopback. Veja o [protocolo, resultados e comandos de reprodução](docs/benchmarks/contexto-128k.md).

## Estado do projeto

O gerenciador confirma o saldo antes de alocar, persiste a identidade do runtime no SQLite e confirma sua liberação. No modo real, configure `MASTER_API_KEY` e uma `INFERENCE_API_KEY` distinta. O perfil inicial de um banco novo é `qwen3.5-9b-l4-128k`. Bancos existentes preservam o perfil padrão escolhido pelo operador.

Os ensaios com GPU cobrem o CLI, o `llama-server`, streaming, contexto longo e liberação pelo benchmark direto. Consulte o [status do projeto](docs/04-ROADMAP-E-STATUS.md) para os critérios de aceite do gateway em um backend autorizado.

## Testar em uma VPS Linux

O Compose valida a imagem e expõe o painel em loopback na VPS. O teste real usa credenciais ADC e uma identidade SSH dedicada. [Guia de teste na VPS](docs/05-TESTE-NA-VPS.md)

## Desenvolvimento

```bash
uv sync --locked
uv run --locked python -m unittest discover -s tests -v
```

- [Objetivo, componentes e ciclo de vida](docs/01-OBJETIVO-E-ARQUITETURA.md)
- [Decisões técnicas](docs/02-DECISOES-TECNICAS-ADR.md)
- [Operação, painel e integração](docs/03-OPERACAO-E-INTEGRACOES.md)
- [Status e próximas validações](docs/04-ROADMAP-E-STATUS.md)
