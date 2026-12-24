#!/usr/bin/env python3
"""Validation for Qwen4-35B-A3B on Basalt or bel-server (stdlib only).

Tests: speed | tools | code | long | all
Thinking-mode sampling from the model card: temperature 1.0 / top_p 0.95 / top_k 20 / min_p 0.
`speed` = deterministic (temperature 0) short decode, for A/B comparisons of launch flags.
Results are appended as JSON lines to results.jsonl next to this script.
"""
import argparse, http.client, json, random, string, sys, threading, time, subprocess, os

HOST, PORT = "127.0.0.1", 18080
MODEL = "Qwen4-35B-A3B"
EFFORT = "high"
SYSTEM = ("Always perform your internal reasoning in English for efficiency and precision, "
          "and write your final user-facing explanations in Brazilian Portuguese (keep code, comments, "
          "identifiers, and technical terms in English).")
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
HERE = os.path.dirname(os.path.abspath(__file__))


def post_json(path, body, timeout=3600):
    c = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    data = r.read()
    c.close()
    if r.status != 200:
        raise RuntimeError(f"{path} HTTP {r.status}: {data[:500]!r}")
    return json.loads(data)


def ntok(text):
    if not text:
        return 0
    return len(post_json("/tokenize", {"content": text, "add_special": False})["tokens"])


def stream_chat(messages, max_tokens, tools=None, timeout=3600, sampling=None, effort=None):
    """Stream a chat completion; return text, reasoning, tool_calls and phase timings."""
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "stream": True,
            "reasoning_effort": effort or EFFORT, "stream_options": {"include_usage": True},
            **(sampling or SAMPLING)}
    if tools:
        body["tools"] = tools
    c = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    t0 = time.perf_counter()
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {r.read()[:500]!r}")
    reasoning, content, tcalls = [], [], {}
    t_first = t_r0 = t_r1 = t_c0 = t_c1 = None
    usage, timings, finish = None, None, None
    buf = b""
    while True:
        chunk = r.read1(65536) if hasattr(r, "read1") else r.read(1)
        if not chunk:
            break
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                continue
            ev = json.loads(payload)
            now = time.perf_counter()
            if ev.get("usage"):
                usage = ev["usage"]
            if ev.get("timings"):
                timings = ev["timings"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
                if d.get("reasoning_content"):
                    t_first = t_first or now
                    t_r0 = t_r0 or now
                    t_r1 = now
                    reasoning.append(d["reasoning_content"])
                if d.get("content"):
                    t_first = t_first or now
                    t_c0 = t_c0 or now
                    t_c1 = now
                    content.append(d["content"])
                for tc in d.get("tool_calls") or []:
                    t_first = t_first or now
                    slot = tcalls.setdefault(tc.get("index", 0), {"name": "", "arguments": "", "id": None})
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    slot["name"] += fn.get("name") or ""
                    slot["arguments"] += fn.get("arguments") or ""
    c.close()
    t_end = time.perf_counter()
    return {"reasoning": "".join(reasoning), "content": "".join(content), "tool_calls": list(tcalls.values()),
            "t0": t0, "t_first": t_first, "t_r0": t_r0, "t_r1": t_r1, "t_c0": t_c0, "t_c1": t_c1, "t_end": t_end,
            "usage": usage, "timings": timings, "finish": finish}


def rate(n, a, b):
    return round(n / (b - a), 2) if a and b and b > a else None


class Monitor:
    """Samples nvidia-smi (VRAM) and bel-server RSS every 0.5 s."""
    def __init__(self):
        self.samples, self._stop = [], threading.Event()
        self.t = threading.Thread(target=self._run, daemon=True)

    def _pid(self):
        try:
            return subprocess.check_output(["pgrep", "-x", "bel-server|basalt"], text=True).split()[0]
        except Exception:
            return None

    def _run(self):
        while not self._stop.is_set():
            s = {"t": time.time()}
            try:
                out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                                               "--format=csv,noheader,nounits"], text=True)
                s["vram_used"], s["vram_total"] = [int(x) for x in out.strip().split(",")]
            except Exception:
                pass
            pid = self._pid()
            if pid:
                try:
                    for ln in open(f"/proc/{pid}/status"):
                        if ln.startswith("VmRSS"):
                            s["rss_mib"] = int(ln.split()[1]) // 1024
                except Exception:
                    pass
            try:
                for ln in open("/proc/meminfo"):
                    if ln.startswith("MemAvailable"):
                        s["memavail_mib"] = int(ln.split()[1]) // 1024
                    if ln.startswith("SwapFree"):
                        s["swapfree_mib"] = int(ln.split()[1]) // 1024
            except Exception:
                pass
            self.samples.append(s)
            self._stop.wait(0.5)

    def __enter__(self):
        self.t.start(); return self

    def __exit__(self, *a):
        self._stop.set(); self.t.join()

    def summary(self):
        def mx(k): return max((s[k] for s in self.samples if k in s), default=None)
        def mn(k): return min((s[k] for s in self.samples if k in s), default=None)
        return {"vram_used_max_mib": mx("vram_used"), "vram_total_mib": mx("vram_total"),
                "rss_max_mib": mx("rss_mib"), "memavail_min_mib": mn("memavail_mib"),
                "swapfree_min_mib": mn("swapfree_mib"), "n_samples": len(self.samples)}


def record(name, data):
    data = {"test": name, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **data}
    with open(os.path.join(HERE, "results.jsonl"), "a") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")
    print(json.dumps(data, ensure_ascii=False, indent=2))


# ---------------- Test 0: deterministic speed probe ----------------
SPEED_PROMPTS = {
    "code": "Write a Python function that parses an ISO-8601 duration string (like P3DT4H5M6S) into total "
            "seconds, with docstring and 6 doctest examples. Output only code.",
    "prose": "Explain in about 400 words how a write-ahead log makes a database crash-safe.",
}


def test_speed(n_tokens=512, label=""):
    out = {}
    for name, prompt in SPEED_PROMPTS.items():
        msgs = [{"role": "user", "content": prompt}]
        with Monitor() as m:
            r = stream_chat(msgs, n_tokens, sampling={"temperature": 0.0, "top_k": 1}, effort="off")
        t = r["timings"] or {}
        out[name] = {"decode_tps": round(t.get("predicted_per_second", 0), 1), "n": t.get("predicted_n"),
                     "prompt_tps": round(t.get("prompt_per_second", 0), 1),
                     "draft_n": t.get("draft_n"), "draft_accepted": t.get("draft_n_accepted"),
                     "ttft_s": round(r["t_first"] - r["t0"], 2) if r["t_first"] else None,
                     "vram_max_mib": m.summary()["vram_used_max_mib"],
                     "memavail_min_mib": m.summary()["memavail_min_mib"]}
    record("speed", {"label": label, **out})


# ---------------- Test 1: tool calls ----------------
def test_tools():
    tools = [{"type": "function", "function": {
        "name": "write_file", "description": "Write a UTF-8 text file to the workspace.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Relative file path"},
            "content": {"type": "string", "description": "Full file content"}},
            "required": ["path", "content"]}}}]
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "Create the file src/Fib.java with a public class Fib that has a static "
                                        "method long fib(int n) computed iteratively. Use the write_file tool."}]
    with Monitor() as m:
        r = stream_chat(msgs, 4096, tools=tools)
    ok_json, args = False, None
    if r["tool_calls"]:
        try:
            args = json.loads(r["tool_calls"][0]["arguments"]); ok_json = True
        except Exception:
            pass
    record("tools", {"finish": r["finish"], "tool_calls": r["tool_calls"], "tool_args_valid_json": ok_json,
                     "tool_name_ok": bool(r["tool_calls"]) and r["tool_calls"][0]["name"] == "write_file",
                     "has_path_and_content": bool(args) and {"path", "content"} <= set(args),
                     "reasoning_chars": len(r["reasoning"]), "content_chars": len(r["content"]),
                     "think_leaked_into_content": "to=self" in r["content"] or "<think>" in r["content"],
                     "wall_s": round(r["t_end"] - r["t0"], 2), "mon": m.summary()})


# ---------------- Test 2: short-context Java benchmark ----------------
JAVA_PROMPT = (
    "Write a complete, compilable Java 8 single file EmployeeDTO.java for an enterprise HR system. Requirements: "
    "exactly 15 private fields (mix of String, int, long, double, boolean, java.util.Date, java.math.BigDecimal), "
    "a no-arg constructor and an all-args constructor, explicit getters and setters for all 15 fields (30 methods, "
    "no Lombok, no abbreviations), input validation in every setter (null checks, ranges, formats such as email and "
    "CPF length) throwing IllegalArgumentException with clear messages, equals(), hashCode() and toString() written "
    "by hand, and a public static void main that runs at least 8 self-checking tests printing PASS/FAIL. "
    "Output only the code in one ```java block after your explanation.")


def test_code():
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": JAVA_PROMPT}]
    with Monitor() as m:
        r = stream_chat(msgs, 16384)
    nr, nc = ntok(r["reasoning"]), ntok(r["content"])
    record("code_short", {"finish": r["finish"], "reasoning_tokens": nr, "content_tokens": nc,
                          "ttft_s": round(r["t_first"] - r["t0"], 2) if r["t_first"] else None,
                          "think_tps": rate(nr, r["t_r0"], r["t_r1"]), "code_tps": rate(nc, r["t_c0"], r["t_c1"]),
                          "overall_decode_tps": rate(nr + nc, r["t_first"], r["t_end"]),
                          "server_timings": r["timings"], "usage": r["usage"],
                          "java_methods_get": r["content"].count(" get"), "java_methods_set": r["content"].count(" set"),
                          "has_equals": "boolean equals(" in r["content"], "has_hashcode": "int hashCode()" in r["content"],
                          "has_main": "static void main" in r["content"],
                          "wall_s": round(r["t_end"] - r["t0"], 2), "mon": m.summary()})
    with open(os.path.join(HERE, "EmployeeDTO_output.md"), "w") as f:
        f.write(r["content"])


# ---------------- Test 3: long context multi-needle + prefix cache ----------------
WORDS = ("account balance ledger invoice payroll employee contract tenant region shard replica cache queue "
         "worker scheduler retry backoff token session audit policy quota metric trace span vector index").split()


def synth_block(rng, i):
    name = f"{rng.choice(WORDS)}_{rng.choice(WORDS)}_{i}"
    cls = "".join(w.capitalize() for w in name.split("_")[:2]) + f"Service{i}"
    doc = " ".join(rng.choice(WORDS) for _ in range(rng.randint(18, 40)))
    body = "\n".join(f"        {rng.choice(WORDS)}_{k} = self._{rng.choice(WORDS)}({rng.randint(0, 9999)}, "
                     f"\"{rng.choice(WORDS)}\")" for k in range(rng.randint(4, 9)))
    return (f"class {cls}:\n    \"\"\"{doc}.\"\"\"\n\n    def {name}(self, request):\n{body}\n"
            f"        return {{\"status\": \"ok\", \"module\": \"{cls}\"}}\n\n")


def build_haystack(target_tokens, needles, seed=7):
    rng = random.Random(seed)
    blocks, i = [], 0
    # estimate with a calibration sample, then fill
    sample = "".join(synth_block(random.Random(1), k) for k in range(40))
    per_char = ntok(sample) / len(sample)
    target_chars = int(target_tokens / per_char)
    total = 0
    while total < target_chars:
        b = synth_block(rng, i); blocks.append(b); total += len(b); i += 1
    pos = [int(len(blocks) * p) for p in (0.05, 0.50, 0.95)]
    for p, nd in zip(pos, needles):
        blocks.insert(p, f"# CONFIG NOTE: {nd}\n\n")
    return "".join(blocks)


def test_long(target_tokens):
    keys = {"ALPHA": "".join(random.Random(11).choices(string.ascii_uppercase + string.digits, k=10)),
            "BRAVO": "".join(random.Random(22).choices(string.ascii_uppercase + string.digits, k=10)),
            "CHARLIE": "".join(random.Random(33).choices(string.ascii_uppercase + string.digits, k=10))}
    needles = [f"the secret deployment key {k} is {v}" for k, v in keys.items()]
    hay = build_haystack(target_tokens, needles)
    block = "Below is a large Python codebase dump.\n\n```python\n" + hay + "\n```\n"
    q1 = ("Find the three secret deployment keys (ALPHA, BRAVO, CHARLIE) hidden in CONFIG NOTE comments in the "
          "codebase above. Then write a small Python module keys.py defining a frozen dataclass DeploymentKeys "
          "with those three exact values and a function validate(key: str) -> bool.")
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": block + "\n" + q1}]
    prompt_tokens = ntok(block + "\n" + q1)
    print(f"[long] haystack prompt ~{prompt_tokens} tokens; turn 1 (cold prefill)...", flush=True)
    with Monitor() as m1:
        r1 = stream_chat(msgs, 8192, timeout=7200)
    out1 = r1["reasoning"] + r1["content"]
    hits = {k: (v in r1["content"]) for k, v in keys.items()}
    nr1, nc1 = ntok(r1["reasoning"]), ntok(r1["content"])
    ttft1 = r1["t_first"] - r1["t0"]
    t1 = r1["timings"] or {}
    record("long_turn1_cold", {"prompt_tokens_est": prompt_tokens, "keys": keys, "hits_in_answer": hits,
                               "hits_score": f"{sum(hits.values())}/3",
                               "hits_anywhere": sum(v in out1 for v in keys.values()),
                               "ttft_s": round(ttft1, 2), "client_prefill_tps": round(prompt_tokens / ttft1, 1),
                               "server_prompt_tps": t1.get("prompt_per_second"), "server_prompt_n": t1.get("prompt_n"),
                               "reasoning_tokens": nr1, "content_tokens": nc1,
                               "think_tps": rate(nr1, r1["t_r0"], r1["t_r1"]), "code_tps": rate(nc1, r1["t_c0"], r1["t_c1"]),
                               "server_timings": t1, "finish": r1["finish"], "mon": m1.summary()})
    with open(os.path.join(HERE, "long_turn1_answer.md"), "w") as f:
        f.write(r1["content"])
    # Turn 2: same system prompt + same long block, new short coding instruction
    msgs2 = msgs + [{"role": "assistant", "content": r1["content"]},
                    {"role": "user", "content": "Now add pytest unit tests for keys.py (test_keys.py), covering valid "
                                                "and invalid keys. Output only code."}]
    print("[long] turn 2 (warm prefix cache)...", flush=True)
    with Monitor() as m2:
        r2 = stream_chat(msgs2, 4096, timeout=7200)
    nr2, nc2 = ntok(r2["reasoning"]), ntok(r2["content"])
    t2 = r2["timings"] or {}
    record("long_turn2_warm", {"ttft_s": round(r2["t_first"] - r2["t0"], 2),
                               "server_prompt_n_uncached": t2.get("prompt_n"), "server_cache_n": t2.get("cache_n"),
                               "server_prompt_ms": t2.get("prompt_ms"),
                               "reasoning_tokens": nr2, "content_tokens": nc2,
                               "think_tps": rate(nr2, r2["t_r0"], r2["t_r1"]), "code_tps": rate(nc2, r2["t_c0"], r2["t_c1"]),
                               "server_timings": t2, "finish": r2["finish"], "mon": m2.summary()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("test", choices=["speed", "tools", "code", "long", "all"])
    ap.add_argument("--long-tokens", type=int, default=220000)
    ap.add_argument("--effort", default="high", help="reasoning_effort: xhigh | high | low | off")
    ap.add_argument("--label", default="", help="free text stored with speed results (e.g. the flags tried)")
    a = ap.parse_args()
    EFFORT = a.effort
    if a.test in ("speed", "all"): test_speed(label=a.label)
    if a.test in ("tools", "all"): test_tools()
    if a.test in ("code", "all"): test_code()
    if a.test in ("long", "all"): test_long(a.long_tokens)
