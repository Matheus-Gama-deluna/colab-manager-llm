# Status e próximas validações

| Área | Estado |
| --- | --- |
| Painel, perfil e operações de controle | Exercitados localmente em simulação. |
| Autenticação e consulta de consumo | Validadas com o CLI oficial após login interativo. |
| Provisionamento, upload, execução e desligamento | Validados em CPU e GPU pelos roteiros diretos. |
| GGUF em CUDA, streaming e cache de 128 mil tokens | Validados em T4 com Qwen3.5 4B e em L4 com Qwen3.5 9B. |
| A100 com Qwen3.5 27B | Combinação preparada no roteiro. Medição pendente. |
| Gateway com `llama-swap`, túnel, Hermes e OmniRouter | Integração experimental. Ciclo real completo pendente. |

## Prioridades

1. Persistir a identidade do runtime e verificar seu encerramento. Repetir o `stop` quando a liberação ainda não tiver sido confirmada. Adotar a leitura das sessões entre colchetes também no driver do gerenciador.
2. Fixar os binários CUDA usados pelo bootstrap e incluir uma inferência de aquecimento na transição para `READY`. O [benchmark](benchmarks/contexto-128k.md) demonstra a diferença entre saúde do servidor e latência do primeiro turno.
3. Validar a preservação do slot por sessão e a troca de modelo com pesos já disponíveis. Exercitar túnel interrompido, retomada, streaming, rotas de fallback e expiração do TTL.
4. Revisar a entrega de segredos ao runtime e a separação entre credenciais do gateway e do plano de controle antes de ampliar o acesso ao serviço.
