# Resultados medidos

Máquina de teste: RTX 5060 Ti 16 GB (`sm_120`, driver Windows 621.24), Ryzen 5 5500 (**PCIe 3.0 x8** até a GPU), 16 GB DDR4 (kit 3200 rodando a **2400**, XMP desligado), SSD SATA, Windows 11 + WSL2 (`memory=13GB`) + Docker 29 + NVIDIA Container Toolkit 1.20.

## Basalt 0.11.0: a medir nesta máquina

O motor padrão mudou em 2026-12-24 e **ainda não há nenhum número dele aqui**. Referências de outros PCs com uma RTX 5060 Ti, no teste padrão do Basalt (janela de 66K, KV int8; textos diferentes dos deste repositório):

| PC | Pack e versão | Conversa | Estruturada | Prosa | Leitura de 64K |
|---|---|---|---|---|---|
| Ryzen 5 2600, **16 GB**, PCIe 3.0 x8, Windows | NVFP4, 0.7.2 | 134,8 | 326,1 | 110,7 | 5.005 |
| Ryzen 9 5900X, 31 GB, PCIe 3.0 x8, Linux | NVFP4, 0.10.0 | 219,7 | 455,7 | 174,5 | 8.794 |
| Ryzen 5 3600X, 92 GB, PCIe 3.0 x8, Linux | NVFP4, 0.10.0 | 200,2 | 459,1 | 172,5 | 8.265 |
| Xeon 6138, 92 GB, PCIe 3.0 x8, **SSD SATA**, Linux, com outros serviços ligados | NVFP4, 0.10.0 | 206,0 | 443,6 | 153,6 | 5.982 |

Fonte: [testes da comunidade do Basalt](https://github.com/jesdga95/basalt/tree/main/docs/community/runs/qwen4-35b-a3b). Não achei medição do Basalt 0.10 ou 0.11 com mais de 100K tokens preenchidos numa placa de 16 GB: é o que `bench/filled.py` mede.

| `bench_qwen4.py speed` | código tok/s | prosa tok/s | VRAM pico |
|---|---|---|---|
| Betelgeuse, melhor perfil com 16 GB | 51.3 | 31.1 | 15 165 MiB |
| Basalt, STQ 3.0 bpw | a medir | a medir | |
| Basalt, NVFP4 (32 GB de RAM) | a medir | a medir | |

# Betelgeuse (primeira versão)

Modelo: Qwen4-35B-A3B UD-IQ4_XS (rev. `3260a77`), draft Sagittarius-A DFlash2 MXFP4 (rev. `94f939c`), Betelgeuse `6ead97b` + patches 1–4 (imagem `betelgeuse:sm120-q4`).

Contexto 262144 (caminho LONG, KV NVFP4 no host), `reasoning-effort xhigh`.

## Velocidade de decode (16 GB de RAM)

Teste: `bench/bench_qwen4.py speed` (512 tokens, temperatura 0, top_k 1, effort off). É o valor medido depois de um aquecimento, porque a primeira requisição paga as cargas lazy.

| `Q4_NCMOE` | `Q4_MOE_CACHE` | `Q4_CPU_SHARE` | load | código tok/s (aceitos DFlash2) | prosa tok/s | VRAM pico | RAM livre WSL |
|---|---|---|---|---|---|---|---|
| 18 | 1024 | 0 | none | 29.5 (325/448) | 21.2 | 14 606 MiB | 2 997 MiB |
| 18 | 1024 | 0.5 | none | 40.9 (353/499) | 26.4 | 14 423 MiB | 3 032 MiB |
| 18 | 1024 | 1 | none | 51.5 (389/544) | 24.6 | 14 430 MiB | 3 037 MiB |
| 16 | 512 | 1 | none | 39.7 (339/504) | 25.3 | 14 748 MiB | 3 839 MiB |
| 18 | 1792 | 1 | none | **54.3 (378/503)** | 24.5 | 15 176 MiB | 3 104 MiB |
| 20 | 2560 | 1 | none | 48.2 (359/529) | 25.6 | 15 109 MiB | 2 177 MiB |
| 18 | 1792 | 1 | none, `Q4_DRAFT_NMAX=4` | 48.2 (342/446) | 27.2 | 15 158 MiB | 3 131 MiB |
| **18** | **1792** | **0.75** | **none (padrão)** | **51.3 (371/493)** | **31.1** | 15 165 MiB | 3 098 MiB |
| 40 (todas) | 10240 | 0 | none | **morreu por falta de RAM no load** (18 GB de experts lidos para a RAM, mais que os 13 GB do WSL) | | | |
| 40 (todas) | 10240 | 0 | mmap | ~1.4 (experts fora do cache vêm do SSD SATA pelo vhdx) | | 14 473 MiB | |

O que se aprende disso:

1. **PCIe 3.0 x8 é o gargalo para os experts que faltam no cache.** Deixar a CPU calcular esses experts direto da RAM (`--moe-cache-cpu-share 1`) quase dobra o decode (29.5 → 51.5). Em PCIe 4.0 x8 e com cache grande, a web relata o contrário (share 0 é melhor, veja [llama.cpp #34502](https://github.com/ggml-org/llama.cpp/discussions/34502)).
2. Por byte de VRAM, um **cache maior rende mais que camadas fixas na GPU**. Na comparação 16/512 contra 18/1024, as camadas fixas a mais não compensaram o cache menor.
3. **Com 16 GB, o teto é a RAM, não a VRAM.** Todos os experts que não estão na GPU precisam caber na RAM do WSL. Com `--load-mode mmap`, eles vêm do SSD e o decode despenca.

## Plano com 32 GB de RAM, se continuar no Betelgeuse

As configs mais rápidas publicadas para esta mesma GPU usam **todos os experts na RAM e um cache grande na GPU**, e todas em máquinas com cerca de 30 GB de RAM:

| Fonte | Config | tok/s | Contexto |
|---|---|---|---|
| [arczhi/5060ti-qwen4](https://github.com/arczhi/5060ti-qwen4) | `-cmoe --moe-cache-mib 10240` + MTP×2, KV q8 | 125–137 | 64K |
| idem | `--moe-cache-mib 6144` | 93–97 | 256K |
| idem | `-ncmoe 24` + cache 2 GiB (camadas fixas) | 67 | 64K |
| [llama.cpp #34502](https://github.com/ggml-org/llama.cpp/discussions/34502) | UD-IQ4_XS, `--cpu-moe --moe-cache-mib 6656 --moe-cache-cpu-share 0` + MTP | 63 (prompt de 179K) | 256K |

Passos para quando os 32 GB estiverem instalados:

1. Na BIOS, ligar o **XMP/DOCP** para a RAM rodar a 3200. Quem faz isso é o usuário.
2. No `.wslconfig`, subir para `memory=26GB` (deixando ~6 GB para o Windows), rodar `wsl --shutdown` e reabrir.
3. No `qwen4-run.sh`, subir `Q4_MEM_LIMIT` (por exemplo `24g`).
4. Testar `Q4_NCMOE=40 Q4_LOAD_MODE=none` com `Q4_MOE_CACHE` de 9216, 10240 e 11264 e `Q4_CPU_SHARE` em 0 e 1. Com o KV no host (BasinKV), a VRAM que o KV liberaria fica toda para o cache, mesmo em 256K.
5. Comparar com o padrão de 16 GB (18/1792/0.75 = 51.3 tok/s em código, 31.1 em prosa).
