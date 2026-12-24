#!/usr/bin/env python3
"""Decode speed with the context already full, the number short benchmarks hide (stdlib only).

For each size it sends a long synthetic text with one hidden code, asks for the code, then asks for a piece of code and a
piece of prose on top of the same text. Works with any server that reports llama.cpp "timings" (bel-server, Basalt).

  python3 bench/filled.py my-label                             # 32K, 64K, 128K and 200K tokens
  python3 bench/filled.py my-label --tokens 100000 --gen 500   # one size
"""
import argparse, http.client, json, os, random, subprocess, time

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("label")
ap.add_argument("--tokens", default="32000,64000,128000,200000")
ap.add_argument("--gen", type=int, default=600, help="tokens to write in each answer")
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=18080)
a = ap.parse_args()

ASK = {"code": "Ignore the notes above. Write a complete Python 3 module lru.py implementing a thread-safe LRU cache class with "
               "get/put/delete, type hints and docstrings, followed by a unittest test class. Output only the code in one block.",
       "prose": "Ignore as notas acima. Explique em portugues, em cerca de 350 palavras, como funciona a decodificacao "
                "especulativa em modelos de linguagem, para um publico leigo."}
W = ("river stone market window silver garden bridge letter engine forest candle harbor paper mountain signal "
     "ledger tenant queue worker session audit policy metric vector").split()


def post(path, body):
    c = http.client.HTTPConnection(a.host, a.port, timeout=7200)
    try:
        c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        raw = r.read()
    finally:
        c.close()
    if r.status != 200:
        raise SystemExit("HTTP %d: %r" % (r.status, raw[:300]))
    return json.loads(raw)


def chat(text, question, max_tokens):
    d = post("/v1/chat/completions", {"messages": [{"role": "user", "content": text + "\n\n" + question}],
                                      "max_tokens": max_tokens, "stream": False, "reasoning_effort": "low"})
    return d["choices"][0]["message"].get("content") or "", d.get("timings") or {}


def vram():
    try:
        return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                           stderr=subprocess.DEVNULL).split()[0])
    except Exception:
        return 0


def notes(rnd, n):
    return ["Note %d: the %s near the %s %s was %s." % (i, *(rnd.choice(W) for _ in range(4))) for i in range(n)]


per_line = len(post("/tokenize", {"content": "\n".join(notes(random.Random(1), 400))})["tokens"]) / 400
print("| tokens | reading tok/s | reading s | hidden code | code tok/s | prose tok/s | VRAM MiB |\n|---|---|---|---|---|---|---|")
for size in (int(x) for x in a.tokens.split(",")):
    rnd = random.Random(time.time_ns())                     # a new text every time, so no cache helps the reading
    lines, secret = notes(rnd, int(size / per_line)), "%06d" % rnd.randrange(10 ** 6)
    lines.insert(len(lines) // 2, "Important: the vault code of project Zebra is %s." % secret)
    text = "\n".join(lines)
    answer, t = chat(text, "What is the vault code of project Zebra? Answer with the number only.", 400)
    res = {"label": a.label, "tokens": (t.get("cache_n") or 0) + (t.get("prompt_n") or 0),
           "read_tps": round(t.get("prompt_per_second") or 0), "read_s": round((t.get("prompt_ms") or 0) / 1000, 1),
           "needle": secret in answer}
    for kind, question in ASK.items():
        res[kind + "_tps"] = round(chat(text, question, a.gen)[1].get("predicted_per_second") or 0, 1)
    res["vram"] = vram()
    print("| %d | %d | %.1f | %s | %.1f | %.1f | %d |" % (res["tokens"], res["read_tps"], res["read_s"],
          "ok" if res["needle"] else "MISSED", res["code_tps"], res["prose_tps"], res["vram"]), flush=True)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "filled.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({**res, "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
