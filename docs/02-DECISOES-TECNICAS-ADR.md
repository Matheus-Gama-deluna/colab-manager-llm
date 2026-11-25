# Decisões técnicas

## ADR 01 · Python, FastAPI e SQLite

O painel e a API compartilham um processo Python e um banco SQLite local. A instalação com `uv sync --locked` preserva o conjunto de dependências usado para validar o painel. Este desenho é destinado a uma instância do gerenciador por banco e runtime.

## ADR 02 · Ciclo de vida pelo CLI oficial

O adaptador usa `google-colab-cli` para provisionamento, upload, execução, listagem, consumo e encerramento. O roteiro de teste lista os runtimes após o `stop` e verifica a ausência da sessão criada. A versão do CLI usada nas provas está registrada no relatório de benchmark.

## ADR 03 · Separar a prova do engine da integração

O roteiro de 128 mil tokens usa diretamente o `llama-server` CUDA em loopback, com release, hashes e revisões GGUF fixos. O código do gerenciador mantém `llama-swap` como componente de supervisão e troca de modelos. A validação em separado permite reproduzir os números sem depender de roteador, túnel ou painel.

## ADR 04 · Tratar prontidão de inferência como uma condição própria

Na T4, o primeiro chat curto levou mais de dois minutos para entregar o primeiro token após o carregamento. A próxima validação do gateway deve exigir uma inferência curta bem-sucedida antes de anunciar `READY`, além de medir separadamente provisionamento, bootstrap e aquecimento.

## ADR 05 · Preservar o cache ao longo de uma conversa

Os testes usaram um slot, janela de 131.072 tokens e cache KV `q8_0`. Um segundo turno com o prefixo preservado reaproveitou mais de 99,9% dos tokens de entrada. A política de afinidade do orquestrador deve ser validada com clientes concorrentes, mudanças de perfil e expiração por ociosidade.
