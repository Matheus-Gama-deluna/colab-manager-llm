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

O bootstrap usa pesos públicos sem enviar um token do Hugging Face. Em um ambiente atualizado a partir da v0.1, revise e troque credenciais que já tenham sido enviadas em código a `colab exec`. O painel permanece em loopback por padrão. Confirme se a finalidade se enquadra nas regras do Colab antes de operar um gateway em runtime gerenciado. [Restrições do Colab](https://research.google.com/colaboratory/faq.html)

## Rotas e clientes

| Rota | Uso |
| --- | --- |
| `/`, `/health`, `/docs` | Painel, saúde do processo e documentação OpenAPI local. |
| `/api/status`, `/api/settings`, `/api/profiles` | Estado, configuração e catálogo de controle. |
| `/api/runtime/up`, `/api/runtime/down` | Provisionar ou encerrar pelo gerenciador. |
| `/v1/models`, `/v1/chat/completions` | Catálogo para o cliente e prova de chat. |

A API de controle usa `Authorization: Bearer <MASTER_API_KEY>`. O gateway em modo real exige uma `INFERENCE_API_KEY` diferente. Em simulação, deixar a chave de inferência vazia permite usar a chave do painel para os dois grupos. Configure a base `http://127.0.0.1:8090/v1` e escolha um slug retornado por `/v1/models`.

Cada runtime serve um perfil. A troca libera a alocação anterior antes de preparar a seguinte. Para preservar o slot, envie o mesmo `X-Session-Id` em todos os turnos. Quando há uma reserva ativa, outra sessão recebe HTTP `409`. A política `fail_fast_warmup` pode devolver `503` e `Retry-After` enquanto o runtime prepara o modelo ou restaura o túnel.

Se a listagem do Colab não confirmar a liberação, o painel exibe `DRAINING` e o watchdog repete a checagem. Para uma sessão sem identidade verificável, confira a alocação no painel do provedor. A reconexão usa o modo de comando do proxy SSH do CLI 0.8.0 para resolver a sessão existente sem autoalocação.

O estilo do painel é servido localmente. Após alterar classes nos templates, gere o CSS com `npm exec --yes --package=tailwindcss@3.4.17 -- tailwindcss -i src/colab_orchestrator/static/panel.input.css -o src/colab_orchestrator/static/panel.css --content 'src/colab_orchestrator/templates/**/*.html' --minify`.

### Controle e inferência para agentes

| Função | Credencial | Endpoints |
| --- | --- | --- |
| Gerenciar o runtime | `MASTER_API_KEY` | `GET /api/status`, `GET /api/profiles`, `POST /api/runtime/up`, `POST /api/runtime/down` |
| Usar o modelo | `INFERENCE_API_KEY` | `GET /v1/models`, `POST /v1/chat/completions` com JSON ou SSE |

O corpo de `/api/runtime/up` pode trazer `profile_slug` e `gpu_override`. A requisição aguarda o runtime ficar pronto. Use um timeout adequado ao carregamento inicial e consulte `/api/status` em paralelo para acompanhar o ciclo. A especificação da API está em `/openapi.json`.

Em Hermes, configure o provedor customizado com a base `/v1`, `transport: chat_completions`, a chave de inferência e `session_affinity_header: X-Session-Id`. Em um roteador, adicione a mesma base como provedor compatível com OpenAI e escolha o slug retornado em `GET /v1/models`. Quando o cliente puder encaminhar cabeçalhos, mantenha o mesmo ID por conversa. [Provedores do Hermes Agent](https://github.com/NousResearch/hermes-agent/blob/main/website/docs/integrations/providers.md)

Cada instalação gerenciada usa um runtime por vez. O modo de inicialização rápida devolve `503` com `Retry-After` durante a preparação. Uma sessão que já reservou a GPU pode bloquear outras com `409`. Um agente de controle pode coordenar o provisionamento e a liberação pelo plano administrativo enquanto agentes consumidores usam a chave do gateway.

### Identidade do serviço SSH

Defina `COLAB_SSH_IDENTITY` para o caminho da chave privada dedicada e mantenha o arquivo `.pub` ao lado. O OpenSSH e o CLI usam a mesma identidade. Para um processo sem terminal, a assinatura precisa funcionar de forma não interativa. Use uma identidade dedicada com permissões locais restritas ou uma chave protegida já carregada no agente SSH. O diretório da chave fica fora do repositório.

No Windows, configure `COLAB_SSH_LOG` para guardar o diagnóstico local. O gerenciador usa uma ponte TCP em loopback no Windows. O suporte oficial do CLI é Linux e macOS. [Documentação do Colab CLI](https://github.com/googlecolab/google-colab-cli#readme)

## Piloto do chat e da busca web

O painel usa a chave de administração para salvar e ler conversas. A chave de inferência continua exclusiva dos clientes de `/v1`. As conversas persistem em `DATABASE_PATH`. Preserve o volume do SQLite entre reinícios.

A importação aceita um arquivo GGUF público de texto, sem shards. A prévia no host mostra tamanho, revisão fixada e uma indicação de quantização quando ela faz parte do nome. O arquivo é baixado no Colab durante a preparação.

### Configurar a busca real

- Configure `BRAVE_SEARCH_API_KEY` no ambiente do serviço. O gerenciador envia a consulta do modelo ao Brave LLM Context e apresenta os links retornados.
- Consulte `GET /api/profiles` com autenticação de administração e obtenha `search_fingerprint`. Após comprovar `tool_choice: auto` e o retorno do resultado da ferramenta no mesmo turno, configure `WEB_SEARCH_VERIFIED_PROFILES=slug=fingerprint`. Para vários perfis, separe as entradas por vírgula.
- Após comprovar o ciclo real pelo gateway, use o mesmo formato em `CATALOG_VERIFIED_PROFILES` para registrar a validação no catálogo. Alterações na revisão do GGUF, GPU, contexto, cache, template ou build do motor invalidam a correspondência.
- Reinicie o serviço após editar o ambiente. Novas conversas em perfis certificados começam com busca ativada na GPU preferida registrada no perfil. O operador pode desligá-la por conversa. Em `DRY_RUN`, o gerenciador simula a resposta e a busca localmente.

### Executar o aceite

Comece em `DRY_RUN=true`. Selecione um preset, inicie o runtime, envie uma mensagem curta e depois peça uma pesquisa. Desligue o runtime, reabra a conversa e ligue o perfil novamente. O botão **Desbloquear sessão** permite alternar entre conversas após o fim da geração ativa. A importação consulta os metadados públicos do Hugging Face mesmo em simulação.

No Colab real, confirme elegibilidade, saldo e disponibilidade antes de rodar uma GPU por vez. Em T4 e L4, registre GPU alocada, revisão do GGUF, contexto, cache, tempo até pronto, primeiro token, pico de VRAM e liberação na listagem do Colab. No protocolo de referência, a entrada formatada tem 128.000 tokens. O segundo turno repete o prefixo na mesma conversa e deve mostrar pelo menos 95% de reaproveitamento em `cache_n`. Recrie o runtime e verifique a retomada pelo histórico em um teste separado. [FAQ do Colab](https://research.google.com/colaboratory/faq.html#restricted-activities) · [Benchmark de referência](benchmarks/contexto-128k.md)

O endpoint de turnos recebe `request_id` (UUID), `text` e, opcionalmente, `max_tokens`. A resposta SSE contém `delta`, `search` e `metrics` quando disponíveis. A geração termina em `done` ou `error`. Repetir o mesmo ID após a conclusão devolve a resposta gravada. Uma falha do provedor fica visível e o turno pode ser tentado novamente.

O benchmark pelo gerenciador pode subir uma instalação isolada em loopback e registrar as etapas em JSON. Rode com a mesma conta do CLI e uma GPU por vez.

```bash
uv run --locked python benchmarks/piloto-painel.py --gpu L4
uv run --locked python benchmarks/piloto-painel.py --gpu T4
```

O benchmark confirma o saldo, provisiona, testa SSE, mede cache e encerra cada runtime criado. O resultado fica em `benchmarks/resultados-colab`. Para a busca real, execute o percurso do painel com um perfil certificado e a chave do Brave configurada.
