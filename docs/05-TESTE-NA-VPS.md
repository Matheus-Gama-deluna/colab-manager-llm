# Teste em uma VPS Linux

A VPS executa o gerenciador, o gateway e o túnel. A GPU é alocada no Colab. O Compose mantém a porta 8090 em loopback na VPS.

## Subir em simulação com Docker Compose

Na VPS, com Docker Engine, o plugin Docker Compose, OpenSSH e Python 3 instalados, clone o repositório:

```bash
git clone https://github.com/Matheus-Gama-deluna/colab-manager-llm.git
cd colab-manager-llm
umask 077
mkdir -p credentials/gcloud credentials/ssh data/colab-cli
python3 - <<'PY'
from pathlib import Path
from secrets import token_urlsafe

config = Path('.env.example').read_text()
with Path('.env').open('x') as file:
    file.write(config.replace('MASTER_API_KEY=sk-colab-troque-esta-chave-antes-de-usar',
                              'MASTER_API_KEY=sk-colab-' + token_urlsafe(32))
               .replace('INFERENCE_API_KEY=\n', 'INFERENCE_API_KEY=sk-colab-' + token_urlsafe(32) + '\n'))
PY
docker compose up --build -d --wait
curl -fsS http://127.0.0.1:8090/health
```

Se a pasta já tiver um `.env`, preserve esse arquivo e confira suas chaves. A resposta inicial deve indicar `SLEEPING`. Para abrir o painel a partir do seu computador, mantenha este túnel SSH aberto e acesse `http://127.0.0.1:18090`:

```bash
ssh -N -L 18090:127.0.0.1:8090 usuario@vps
```

Use `MASTER_API_KEY` no painel. Na simulação, o ciclo de provisionamento e a inferência não usam CUs.

## Habilitar o teste real

Instale o Google Cloud CLI na VPS para obter as credenciais ADC. Faça o login com a conta que tem acesso ao Colab e a modalidade necessária para o runtime. A configuração abaixo guarda a credencial apenas no diretório que o contêiner recebe. [Autenticação do Colab CLI](https://github.com/googlecolab/google-colab-cli/blob/main/skills/colab-operator/SKILL.md#authentication-the-1-thing-that-blocks-agents)

```bash
CLOUDSDK_CONFIG="$PWD/credentials/gcloud" gcloud auth application-default login \
  --no-launch-browser \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory

# Gere esta identidade dedicada só uma vez.
ssh-keygen -t ed25519 -N '' -f credentials/ssh/colab_ed25519
chmod 600 credentials/ssh/colab_ed25519

docker compose run --rm --no-deps colab-orchestrator colab --auth=adc usage
docker compose run --rm --no-deps colab-orchestrator colab --auth=adc sessions
```

Edite estas linhas no `.env` sem alterar as chaves já geradas:

```dotenv
COLAB_AUTH=adc
COLAB_SSH_IDENTITY=/run/colab-ssh/colab_ed25519
COLAB_HIGH_MEM=false
COLAB_SSH_LOG=/app/data/ssh.log
DRY_RUN=false
```

Execute `docker compose up -d --wait`. No painel, selecione **Qwen3.5 4B · T4 · 128k**, ligue o perfil, aguarde **Runtime pronto** e envie uma mensagem curta. Ao terminar, desligue o runtime pelo painel e confirme a liberação com `docker compose exec colab-orchestrator colab --auth=adc sessions`.

Para um agente executado no host da VPS, use `http://127.0.0.1:8090/v1`, a `INFERENCE_API_KEY` e o modelo `qwen3.5-4b-t4-128k`. Confira a separação entre controle e inferência no [guia de operações](03-OPERACAO-E-INTEGRACOES.md#controle-e-inferência-para-agentes).

Em caso de falha, `docker compose logs --tail=100 colab-orchestrator` mostra o estado do serviço. Quando configurado, `data/ssh.log` guarda o diagnóstico do túnel. Confirme a situação da sessão no Colab antes de derrubar a aplicação.
