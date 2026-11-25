# Operação, painel e integração

## Painel local

Siga o [início rápido](../README.md#abrir-o-painel-local) e abra [127.0.0.1:8090](http://127.0.0.1:8090/). Informe `MASTER_API_KEY` para usar os controles. O banner identifica quando a aplicação está em `DRY_RUN`.

| Área | O que aparece |
| --- | --- |
| Torre de controle | Estado, GPU e perfil ativos, saldo e ociosidade. Permite acionar o runtime e atualizar o saldo. |
| Economia e cold-start | Limite mínimo de saldo, TTL por GPU, política de ativação e duração do Session Lock. |
| Catálogo e logs | Perfis, parâmetros do modelo, eventos e exemplos de integração. |

O processo lê variáveis de ambiente. Ao usar o comando do README, `--env-file .env` carrega o arquivo explicitamente. `DATA_DIR` indica onde ficam o SQLite e a chave do cofre local por padrão. O valor `DATABASE_PATH`, quando definido, tem precedência para o caminho do banco. Mantenha estado e credenciais fora do Git.

## Teste real controlado

O [benchmark](benchmarks/contexto-128k.md) cobre autenticação, consulta de saldo, prova em CPU, CUDA, inferência e encerramento. Ele usa sessões próprias e não depende da API FastAPI. GPU e disponibilidade são decididas pelo Colab. O modo `acesso` consulta a conta e não aloca runtime.

Para o bootstrap experimental do gerenciador, inicialize com pesos públicos. O código atual pode incorporar `HF_TOKEN` no código enviado a `colab exec`, cujo histórico pode registrar a entrada. O painel permanece em loopback por padrão. Confirme se a finalidade se enquadra nas regras do Colab antes de operar um gateway em runtime gerenciado. [Restrições do Colab](https://research.google.com/colaboratory/faq.html)

## Rotas e clientes

| Rota | Uso |
| --- | --- |
| `/`, `/health`, `/docs` | Painel, saúde do processo e documentação OpenAPI local. |
| `/api/status`, `/api/settings`, `/api/profiles` | Estado, configuração e catálogo de controle. |
| `/api/runtime/up`, `/api/runtime/down` | Provisionar ou encerrar pelo gerenciador. |
| `/v1/models`, `/v1/chat/completions` | Catálogo para o cliente e prova de chat. |

As rotas de API e gateway usam `Authorization: Bearer <MASTER_API_KEY>`. Para um teste do gateway, configure o cliente compatível com OpenAI com base URL `http://127.0.0.1:8090/v1` e escolha um slug retornado por `/v1/models`. A política `fail_fast_warmup` responde `503` com `Retry-After` enquanto inicia a preparação do runtime. O comportamento de fallback do Hermes Agent e do OmniRouter depende da configuração e deve ser confirmado no deployment que usará esses clientes.
