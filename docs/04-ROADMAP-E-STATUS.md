# Status e próximas validações

| Área | Estado |
| --- | --- |
| Painel, perfil e operações de controle | Exercitados localmente em simulação. |
| Chat integrado e histórico persistente | Exercitados no navegador com streaming simulado, desligamento, reabertura e retomada em outro runtime simulado. |
| Importação GGUF | Metadados públicos e gravação do perfil experimental validados com um arquivo real do Hugging Face. |
| Busca web automática | Protocolo de ferramenta e fontes exercitados em simulação. O aceite do provedor real e a certificação dos perfis seguem em validação. |
| Autenticação e consulta de consumo | Validadas com o CLI oficial após login interativo. |
| Provisionamento, upload, execução e desligamento | Validados em CPU e GPU pelos roteiros diretos. |
| GGUF em CUDA, streaming e cache de 128 mil tokens | Validados diretamente no motor em T4 com Qwen3.5 4B e em L4 com Qwen3.5 9B. |
| A100 com Qwen3.5 27B | Combinação preparada no roteiro. Medição pendente. |
| Controle e gateway de inferência para agentes | Validados em T4 com Qwen3.5 4B em conversa curta, SSE, chamada de ferramenta e desligamento. O teste de 128 mil tokens pelo gateway segue pendente. |

## Melhorias em validação local

- O SQLite persiste a sessão gerenciada, o watchdog repete a liberação pendente e o provisionamento exige saldo confirmado.
- O CLI 0.8.0 e os artefatos CUDA são fixados. O primeiro perfil L4 usa Qwen3.5 9B, janela de 131.072 tokens e pesos públicos com revisão fixa.
- O gateway exige inferência para entrar em `READY`, restaura o túnel para uma sessão identificada e repassa o status HTTP e `Retry-After` antes de abrir o streaming.
- A reserva do slot pertence à sessão que a obteve. O gateway e o painel têm chaves separadas no modo real.

## Aceite em backend autorizado

Exercitar provisionamento, aquecimento, streaming, segundo turno com o mesmo `X-Session-Id` e confirmação de liberação pelo gateway. Incluir queda do túnel, falha temporária no desligamento e reinício do processo. Comparar T4 e L4 com o [benchmark direto](benchmarks/contexto-128k.md) pelo roteiro do piloto descrito no [guia de operação](03-OPERACAO-E-INTEGRACOES.md#executar-o-aceite).
