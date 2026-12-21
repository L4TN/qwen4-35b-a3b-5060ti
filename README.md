# Qwen4-35B-A3B na RTX 5060 Ti 16 GB (Blackwell): WSL2 + Docker, Betelgeuse

Este guia roda o **Qwen4-35B-A3B** (MoE, 35B no total e ~3B ativos por token, contexto nativo de 1M) numa **RTX 5060 Ti 16 GB** com **16 GB de RAM**. O alvo é o máximo de tok/s, de contexto e de qualidade que cabe nesse hardware. A API é compatível com OpenAI, em `http://127.0.0.1:18080/v1`, e tem chat web em `http://127.0.0.1:18080/`. Funciona em **Windows 11 (via WSL2)** e em **Linux nativo** com a mesma imagem Docker.

O motor é o [Betelgeuse](https://github.com/Betelgeuse-AI/Betelgeuse), um fork do llama.cpp que traz três peças para MoE em GPU pequena:

- **Cache de experts na GPU** (`--moe-cache-mib`): os experts que não cabem na VRAM ficam na RAM, e os mais usados vão sendo copiados para a GPU.
- **DFlash2** (draft [Sagittarius-A](https://huggingface.co/Betelgeuse-AI/sagittarius-a), 212 MB): decodificação especulativa com verificação em lote. É onde os tok/s passam do limite da decodificação comum.
- **KV NVFP4 na RAM** (BasinKV, `--kv-host-mib`): o histórico longo fica na RAM e só a parte quente fica na GPU. É isso que permite 256K–512K de contexto em 16 GB.

> Status (2026-12-21): perfil ajustado na máquina de teste (RTX 5060 Ti 16 GB, PCIe 3.0 x8, 16 GB de RAM). Com 256K de contexto: **51 tok/s em código e 31 em prosa** (decode determinístico, DFlash2). Eram 29,5 e 21,2 no perfil inicial. Tabela completa e plano para 32 GB de RAM em [`RESULTS.md`](RESULTS.md).
>
> **O que mais pesou nesta máquina:**
> - `--moe-cache-cpu-share 0.75`: a CPU calcula os experts que faltam no cache em vez de mandá-los pelo PCIe 3.0 x8.
> - VRAM em ~15,2 GB.
> - **RAM como limite:** todos os experts fora da GPU precisam caber na RAM.

## Por que essa combinação (estado da arte em dez/2026)

| Escolha | Motivo |
|---|---|
| **UD-IQ4_XS** ([unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), 19,1 GiB + tabela de 10,7 GiB) | Melhor qualidade que ainda deixa espaço para cache de experts em 16 GB. Quant validada pelo Betelgeuse |
| Tabela por camada (`per_layer_token_embd`) **sempre na RAM** | Na GPU, o decode cai para ~2 tok/s (medido pela comunidade). É o shard `00002`, idêntico em todas as quants |
| Revisão `3260a77` do GGUF (09/12) | Inclui a re-quantização dos pesos MTP de 07/12 |
| DFlash2 em vez de MTP | O MTP embutido rendeu só ~1,12× em prompts longos e chegou a ser mais lento nos pesos de lançamento. O DFlash2 do Betelgeuse mediu 129 tok/s numa RTX 3060 |
| Amostragem do model card (modo thinking) | `temperature 1.0`, `top_p 0.95`, `top_k 20`, `min_p 0` |
| Sem `mmproj` | Só texto |

## Requisitos

| Item | Mínimo | Observação |
|---|---|---|
| GPU | NVIDIA ≥ 12 GiB, compute ≥ 8.6 | Testado: RTX 5060 Ti 16 GB (`sm_120`) |
| Driver | 580+ (Linux) / 620+ (Windows) | No WSL2 vale o driver do Windows. Nunca instale driver Linux dentro do WSL2 |
| RAM | 16 GB | WSL2 com `memory=13GB`, `swap=4GB` |
| Disco | ~40 GB livres | 30 GB de modelo + draft + ~5 GB de imagem. SSD, de preferência NVMe |
| PCIe | 4.0 recomendado | Experts e KV vêm da RAM pelo PCIe. Ryzen 5 5500 e as APUs 5600G/5700G ficam em PCIe 3.0 mesmo numa B550 |
| Windows | Virtualização ligada na BIOS (SVM / VT-x) | |

**Um modelo por vez na GPU.** O `qwen4.service` declara `Conflicts=` com outro serviço de LLM (ex.: `muse.service` do [muse-glimmer-5060ti](https://github.com/L4TN/muse-glimmer-5060ti)): subir um derruba o outro.

## Passo a passo

### Windows 11: preparar o WSL2 (uma vez)

```powershell
wsl --install -d Ubuntu-24.04
```

Crie `%UserProfile%\.wslconfig` com `memory=13GB` e `swap=4GB` na seção `[wsl2]`, rode `wsl --shutdown` e continue **dentro do Ubuntu**.

### Ubuntu (WSL2 ou nativo)

```bash
mkdir -p ~/llm-qwen4 && cd ~/llm-qwen4
git clone https://github.com/L4TN/qwen4-35b-a3b-5060ti.git && cd qwen4-35b-a3b-5060ti

./scripts/setup-wsl2-ubuntu.sh             # Docker Engine + NVIDIA Container Toolkit
# imagem pronta (RTX 40/50, sm_120; sem pesos do modelo):
docker pull ghcr.io/l4tn/qwen4-35b-a3b-5060ti:sm120
docker tag ghcr.io/l4tn/qwen4-35b-a3b-5060ti:sm120 betelgeuse:sm120-q4
# ...ou compile (~30-60 min): docker build -t betelgeuse:sm120-q4 docker/
./scripts/download-model.sh                # UD-IQ4_XS + draft Sagittarius-A, com SHA-256
./scripts/install-service.sh               # qwen4.service (--enable = sobe no boot; --conflicts muse.service)
./scripts/start-qwen4.sh                   # espera o /health e mostra /v1/models
```

A imagem é a do `muse-glimmer-5060ti` (Betelgeuse `6ead97b` + patches 1–3 para `sm_120`) **mais o patch 4**. Sem o patch 4, o Qwen4 não sobe em RTX 40/50: o seletor QSA do KV no host só era aceito com `cc == 8.6`, e o erro é `BEL_QSA_HOST_MIB requires a CUDA backend with tiled QSA support`. **A imagem `betelgeuse-glimmer:sm120` do Muse não serve para o Qwen4.** Se ela já estiver compilada, o build reaproveita o cache e leva ~1 min. A imagem do GHCR já vem com o patch 4.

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
| API key | qualquer (o servidor só escuta em loopback) |
| Amostragem | `temperature 1.0`, `top_p 0.95`, `top_k 20`, `min_p 0` |
| Raciocínio | `reasoning_effort`: `xhigh` (padrão do servidor) / `high` / `low` / `off` |

## Configuração do servidor

`scripts/qwen4-run.sh` lê `~/llm-qwen4/qwen4.env` (opcional):

| Variável | Padrão | |
|---|---|---|
| `Q4_CTX` | `262144` | > 32768 usa o caminho LONG (KV NVFP4 na RAM) |
| `Q4_NCMOE` | `18` | camadas de experts que ficam na RAM |
| `Q4_MOE_CACHE` | `1792` | MiB de cache de experts na GPU (deixa a VRAM em ~15,2 GB) |
| `Q4_CPU_SHARE` | `0.75` | fração dos experts que faltam no cache calculada pela CPU (em PCIe 3.0, alto ganha; em PCIe 4.0 com cache grande, teste `0`) |
| `Q4_KV_HOST` | auto | MiB de RAM para o histórico de KV (576 B por posição × 10 camadas de KV + metadados) |
| `Q4_DRAFT` | `dflash2` | `none` desliga a especulação |
| `Q4_DRAFT_NMAX` | `7` | tamanho máximo da proposta do draft |
| `Q4_REASONING_EFFORT` | `xhigh` | padrão do servidor; o cliente pode mandar outro por requisição |
| `Q4_SAMPLING` | `--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0` | |
| `Q4_LOAD_MODE` | `none` | `none` lê os experts da CPU para a RAM; `mmap` pagina do disco (lento demais em SSD SATA: ~1,4 tok/s) |
| `Q4_MEM_LIMIT` | `11g` | teto de RAM do container: se estourar, cai só o servidor, não o WSL inteiro |
| `Q4_IMAGE` | `betelgeuse:sm120-q4` | imagem com o patch 4 (veja acima), ou direto `ghcr.io/l4tn/qwen4-35b-a3b-5060ti:sm120` |

## Validação

```bash
python3 bench/bench_qwen4.py speed --label "perfil padrão"   # decode determinístico, para comparar flags
python3 bench/bench_qwen4.py tools
python3 bench/bench_qwen4.py code
python3 bench/bench_qwen4.py long --long-tokens 220000
python3 bench/summarize.py
```

## Créditos e licenças

- [Betelgeuse](https://github.com/Betelgeuse-AI/Betelgeuse) (MIT), baseado no llama.cpp; [BasinKV](https://github.com/zellige-ai/basinkv) (Apache-2.0).
- Modelo [Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (licença do Qwen); draft [Sagittarius-A](https://huggingface.co/Betelgeuse-AI/sagittarius-a).

Este repositório, com scripts e docs: MIT.
