# Objetivo e arquitetura

O Colab Manager LLM explora um fluxo em que GPU, modelo e contexto podem ser provisionados sob demanda. O gerenciador local concentra o catálogo, a configuração e o estado exibido no painel. O runtime remoto executa o modelo e pode ser liberado após o uso.

```text
Painel / cliente HTTP → FastAPI → SQLite (perfis, preferências e eventos)
                          │
                          ├─ driver → google-colab-cli → ciclo de vida do runtime
                          └─ gateway → túnel SSH → llama-swap → engine de inferência
```

O último caminho descreve a integração experimental. As medições de contexto usam um caminho direto, com o CLI oficial executando uma prova e o cliente HTTP dentro do mesmo runtime do Colab. Veja o [benchmark](benchmarks/contexto-128k.md).

| Componente | Responsabilidade |
| --- | --- |
| Painel e API de controle | Exibir o estado, consultar eventos e administrar perfis e preferências. |
| Orquestrador | Coordenar provisionamento, preparação, disponibilidade e desligamento de um runtime. |
| Driver Colab | Executar o CLI para provisionar, transferir arquivos, consultar consumo e liberar sessões. |
| Gateway | Listar perfis em `/v1/models` e encaminhar requisições para o engine quando disponível. |

O ciclo atual passa por `SLEEPING`, `PROVISIONING`, `BOOTSTRAPPING`, `READY` e `DRAINING`. Erros podem levar ao estado `ERROR`. O SQLite guarda perfis, configurações, eventos e a identidade do runtime para reconciliar alocações após reinícios. O estado transitório fica em memória. A operação suportada usa um único processo por banco e conta.

No teste de contexto longo, separar servidor disponível, modelo pronto e cache preenchido fez diferença. O painel pode indicar uma preparação em curso enquanto a primeira inferência termina. O segundo turno se beneficia do mesmo prefixo e do mesmo slot no engine.
