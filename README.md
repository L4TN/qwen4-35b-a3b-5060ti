# Qwen4-35B-A3B na RTX 5060 Ti 16 GB (Blackwell): WSL2 + Docker, Basalt

Este guia roda o **Qwen4-35B-A3B** (MoE, 35B no total e ~3B ativos por token, contexto nativo de 1M) numa **RTX 5060 Ti 16 GB**, com 16 ou 32 GB de RAM. O alvo é o máximo de tok/s, de contexto e de qualidade que cabe nesse hardware. A API é compatível com OpenAI, em `http://127.0.0.1:18080/v1`, e tem página web em `http://127.0.0.1:18080/`. Funciona em **Windows 11 (via WSL2)** e em **Linux nativo** com a mesma imagem Docker.

O motor padrão agora é o [Basalt](https://github.com/jesdga95/basalt) 0.11.0, feito só para RTX 50. A primeira versão, com [Betelgeuse](https://github.com/Betelgeuse-AI/Betelgeuse), continua disponível com `Q4_ENGINE=betelgeuse`.

> **Medido nesta máquina em 2026-12-24** (16 GB de RAM, pack STQ 3.0 bpw, contexto de 256K, amostragem real):
>
> | | Código | Raciocínio | Prosa |
> |---|---|---|---|
> | **Basalt 0.11.0** | **207 tok/s** | **268 tok/s** | **143 tok/s** |
> | Betelgeuse, o motor anterior | 34 | 43 | 31 |
>
> Com 218 mil tokens já no contexto: 162 tok/s em código e 110 em prosa. O ganho tem um preço: o pack de 3 bits acerta o mesmo próximo token que o original em 92,0% dos casos, contra 93,9% do usado antes. Tabelas completas em [RESULTS.md](RESULTS.md).

## Por que essa combinação

| Escolha | Motivo |
|---|---|
| **Basalt** no lugar do Betelgeuse | Kernels próprios para `sm_120`. Os experts mais usados ficam na VRAM e o resto na RAM, com trocas ajustadas à velocidade do PCIe |
| **Pack NVFP4 oficial** com 32 GB de RAM | 4 bits, acerta o mesmo próximo token que o original em 93,7% dos casos ([medição do Basalt](https://github.com/jesdga95/basalt/blob/main/docs/precision/qwen4-35b-a3b.md)). Deixa ~7 a 10 GB de experts na RAM |
| **Pack STQ 3.0 bpw** com 16 GB de RAM | Os experts cabem quase todos na VRAM. Perde qualidade: 92,0% na mesma medição |
| KV `int8` | Quase não perde nada contra `fp16`. O `nvfp4` libera ~1,2 GB em 256K, mas o autor dos packs STQ não recomenda |
| DFlash 2, que já vem no pack | Decodificação especulativa sem perda de qualidade |
| Tabela n-gram lida do SSD (`ple-io direct`) | Economiza 10,7 GB de RAM. Em SSD SATA a leitura de prompt é mais lenta: aqui ficou entre 1.700 e 3.800 tok/s (`filled.py`) |
| `xhigh` por padrão | É o que mais melhora a resposta neste modelo, e gasta bem mais tokens |

## Requisitos

| Item | Mínimo | Observação |
|---|---|---|
| GPU | RTX 50 (`sm_120`) com 16 GB | O Betelgeuse aceita também RTX 30/40 com ≥ 12 GiB |
| Driver | 580+ (Linux) / 620+ (Windows) | No WSL2 vale o driver do Windows. Nunca instale driver Linux dentro do WSL2. No Linux, evite os 615 anteriores ao 615.71.09: o modelo repete respostas sem parar |
| RAM | 16 GB | Com 16 GB: `memory=13GB`, `swap=4GB` e pack STQ. Com 32 GB: `memory=26GB` e pack NVFP4 |
| Disco | ~40 GB livres | 28,5 GB (STQ) ou 34,4 GB (NVFP4) + ~5 GB de imagem. SSD, de preferência NVMe |
| PCIe | 4.0 recomendado | Experts e KV vêm da RAM pelo PCIe. Ryzen 5 5500 e as APUs 5600G/5700G ficam em PCIe 3.0 mesmo numa B550 |
| BIOS | SVM / VT-x ligado no Windows | Ligue também o **XMP/DOCP**: a máquina de teste tem um kit 3200 rodando a 2400 |

**Um modelo por vez na GPU.** O `qwen4.service` declara `Conflicts=` com outro serviço de LLM (ex.: `muse.service` do [muse-glimmer-5060ti](https://github.com/L4TN/muse-glimmer-5060ti)): subir um derruba o outro.

## Passo a passo

### Windows 11: preparar o WSL2 (uma vez)

```powershell
wsl --install -d Ubuntu-24.04
```

Crie `%UserProfile%\.wslconfig` com `memory=13GB` (ou `26GB`, se o PC tiver 32 GB) e `swap=4GB` na seção `[wsl2]`, rode `wsl --shutdown` e continue **dentro do Ubuntu**.

### Ubuntu (WSL2 ou nativo)

```bash
mkdir -p ~/llm-qwen4 && cd ~/llm-qwen4
git clone https://github.com/L4TN/qwen4-35b-a3b-5060ti.git && cd qwen4-35b-a3b-5060ti

./scripts/setup-wsl2-ubuntu.sh                       # Docker Engine + NVIDIA Container Toolkit; abra um shell novo depois
docker build -t basalt:0.11.0 docker/basalt/         # baixa o pacote oficial com hash conferido; não compila nada
./scripts/download-model.sh                          # escolhe o pack pela RAM (stq3 ou nvfp4) e confere o SHA-256
./scripts/install-service.sh                         # qwen4.service (--enable = sobe no boot; --conflicts muse.service)
./scripts/start-qwen4.sh                             # espera o modelo carregar e mostra /v1/models
```

### Já usa a primeira versão deste repositório?

O padrão mudou de motor, então o serviço só sobe depois de criar a imagem e baixar o pack:

```bash
git pull
docker build -t basalt:0.11.0 docker/basalt/
./scripts/download-model.sh && ./scripts/start-qwen4.sh
```

Para ficar no motor antigo, ponha `Q4_ENGINE=betelgeuse` em `~/llm-qwen4/qwen4.env`.

### Quando a RAM passar de 16 para 32 GB

1. Ligue o XMP/DOCP na BIOS e confira a velocidade da memória no Windows.
2. No `.wslconfig`, use `memory=26GB`, e rode `wsl --shutdown`.
3. Rode `./scripts/download-model.sh nvfp4` e `./scripts/start-qwen4.sh`. O pack NVFP4 passa a ser usado sozinho.

### Voltar para o Betelgeuse

A imagem `ghcr.io/l4tn/qwen4-35b-a3b-5060ti:sm120` é a do `muse-glimmer-5060ti` (Betelgeuse `6ead97b` + patches 1–3 para `sm_120`) mais o patch 4, sem o qual o Qwen4 não sobe em RTX 40/50. A imagem `betelgeuse-glimmer:sm120` do Muse não serve.

```bash
docker pull ghcr.io/l4tn/qwen4-35b-a3b-5060ti:sm120
docker tag ghcr.io/l4tn/qwen4-35b-a3b-5060ti:sm120 betelgeuse:sm120-q4      # ou: docker build -t betelgeuse:sm120-q4 docker/
./scripts/download-model.sh betelgeuse
echo 'Q4_ENGINE=betelgeuse' >> ~/llm-qwen4/qwen4.env && ./scripts/start-qwen4.sh
```

### Trocar de modelo

```bash
./scripts/switch-model.sh qwen4           # derruba o outro serviço e sobe o Qwen4
./scripts/switch-model.sh muse --boot     # volta para o Muse e deixa ele no boot
```

### Windows: subir com o Windows

A partir de `scripts\windows` do clone:

```powershell
.\install-logon-task.ps1   # liga o WSL2 no logon e o mantém vivo (não precisa se a tarefa do Muse já existe)
.\start-qwen4.ps1          # sobe agora
.\stop-qwen4.ps1           # para (-ReleaseWsl libera a RAM do WSL2)
```

## Configuração do agente

| Campo | Valor |
|---|---|
| Base URL | `http://127.0.0.1:18080/v1` |
| Model ID | `Qwen4-35B-A3B` |
| API key | qualquer (o servidor não confere) |
| Amostragem | `temperature 1.0`, `top_p 0.95`, `top_k 20`, `min_p 0` |
| Raciocínio | `reasoning_effort`: `xhigh` (padrão do servidor) / `high` / `low` / `off` |

### Usar de outro computador da rede

Por padrão a API só responde no próprio PC. Para abrir para a rede local:

```bash
echo 'Q4_HOST=0.0.0.0' >> ~/llm-qwen4/qwen4.env
sudo systemctl restart qwen4
```

No WSL2 faltam dois passos no Windows. No `.wslconfig`, ponha `networkingMode=mirrored` na seção `[wsl2]` e rode `wsl --shutdown`. Depois libere a porta no PowerShell **como administrador**, trocando a faixa pela da sua rede:

```powershell
$lan = '<faixa da sua rede>/24'
New-NetFirewallRule -DisplayName 'Qwen4 18080 (LAN)' -Direction Inbound -Action Allow -Protocol TCP -LocalPort 18080 -RemoteAddress $lan
New-NetFirewallHyperVRule -Name 'Qwen4-18080-LAN' -DisplayName 'Qwen4 18080 (LAN)' -Direction Inbound -Action Allow -Protocol TCP -LocalPorts 18080 -RemoteAddresses $lan -VMCreatorId '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}'
```

Nos outros computadores a Base URL passa a ser `http://<IP do PC>:18080/v1` (o IP aparece no `ipconfig`). No próprio PC, continue usando `127.0.0.1`. **A API não tem senha:** qualquer aparelho dessa rede pode usar. Não abra a porta no roteador nem use em rede pública.

## Configuração do servidor

`scripts/qwen4-run.sh` lê `~/llm-qwen4/qwen4.env` (opcional):

| Variável | Padrão | |
|---|---|---|
| `Q4_ENGINE` | `basalt` | `betelgeuse` volta para o motor da primeira versão |
| `Q4_PACK` | `auto` | `nvfp4`, `stq3` ou um arquivo em `models/basalt`. `auto` usa o NVFP4 se o WSL tiver 22 GB ou mais |
| `Q4_HOST` | `127.0.0.1` | `0.0.0.0` aceita também os outros computadores da rede local, sem senha |
| `Q4_CTX` | `262144` | |
| `Q4_KV` | `int8` | `nvfp4` guarda mais experts na VRAM em contexto longo, com perda de qualidade |
| `Q4_ADAPT_EVERY` | vazio (1) | `8` troca experts com menos frequência. Deu ~8% em outro PC, numa versão antiga |
| `Q4_SPEC` | vazio (8) | `32` só ajuda em texto muito repetitivo |
| `Q4_VRAM_RESERVE` | `700` | MiB livres na placa. Use `1024` se a área de trabalho travar |
| `Q4_CKPT_POOL` | `1024` | MiB de RAM para retomar conversas |
| `Q4_PLE_IO` | `direct` | `ram` carrega a tabela n-gram na RAM (10,7 GB). O autor dos packs só recomenda com 48 GB ou mais |
| `Q4_VISION` | `off` | `dynamic` aceita imagens |
| `Q4_REASONING_EFFORT` | `xhigh` | o cliente pode mandar outro por requisição |
| `Q4_TEMP`, `Q4_TOP_P`, `Q4_TOP_K`, `Q4_MIN_P` | `1.0`, `0.95`, `20`, `0` | |
| `Q4_BASALT_MEM_LIMIT` | RAM do WSL menos 2 GB | teto de RAM do container |

As variáveis do Betelgeuse (`Q4_NCMOE`, `Q4_MOE_CACHE`, `Q4_CPU_SHARE`, `Q4_KV_HOST`, `Q4_DRAFT`, `Q4_LOAD_MODE`, `Q4_MEM_LIMIT`, `Q4_SAMPLING`...) estão comentadas em `scripts/qwen4-run.sh` e só valem com `Q4_ENGINE=betelgeuse`.

## Validação

```bash
python3 bench/bench_qwen4.py speed --label "basalt stq3"    # o mesmo teste das tabelas do RESULTS.md
python3 bench/filled.py "basalt stq3"                       # velocidade com 32K, 64K, 128K e 200K já preenchidos
python3 bench/bench_qwen4.py tools
python3 bench/bench_qwen4.py code
python3 bench/bench_qwen4.py long --long-tokens 220000
python3 bench/summarize.py
```

**Achar os melhores ajustes para o seu PC:**

```bash
python3 bench/tune.py --list      # o que será testado
python3 bench/tune.py --apply     # mede tudo, repete a disputa entre o melhor e o atual, e grava o vencedor
```

Ele só troca a configuração com ganho de 5% ou mais e sem piorar código, raciocínio ou prosa. O que custa qualidade é medido, mas nunca escolhido sozinho.

## Problemas comuns do Basalt

| Sintoma | Causa e solução |
|---|---|
| `missing .../models/basalt/...` | falta o pack: `./scripts/download-model.sh` |
| Não sobe por falta de VRAM | feche navegador e jogos, ou use `Q4_CTX=131072` |
| `page-locked` ou `GPADL` no log, e lento | o WSL2 limita a RAM travada. Use `Q4_CKPT_POOL=512`, ou rode o Basalt [direto no Windows](https://github.com/jesdga95/basalt/blob/main/docs/platforms.md) |
| Morre no início com `SIGSEGV` | há um driver NVIDIA de Linux dentro do WSL2: remova o pacote |
| Resposta em repetição sem fim | driver Linux 615 anterior ao 615.71.09 |

## Créditos e licenças

- [Basalt](https://github.com/jesdga95/basalt) (MIT); packs [NVFP4](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) e [STQ](https://huggingface.co/florian862-art/Qwen4-35B-A3B-STQ-Basalt) (comunidade).
- [Betelgeuse](https://github.com/Betelgeuse-AI/Betelgeuse) (MIT), baseado no llama.cpp; [BasinKV](https://github.com/zellige-ai/basinkv) (Apache-2.0).
- Modelo [Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (licença do Qwen); draft [Sagittarius-A](https://huggingface.co/Betelgeuse-AI/sagittarius-a).

Este repositório, com scripts e docs: MIT.
