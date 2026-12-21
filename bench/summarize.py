#!/usr/bin/env python3
"""Print the key numbers from bench/results.jsonl (one line per test)."""
import json, os, sys

path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.jsonl")
KEYS = ("finish", "hits_score", "prompt_tokens_est", "server_prompt_n", "server_prompt_tps", "client_prefill_tps",
        "server_prompt_n_uncached", "server_cache_n", "server_prompt_ms", "ttft_s", "reasoning_tokens", "content_tokens",
        "think_tps", "code_tps", "overall_decode_tps", "tool_name_ok", "tool_args_valid_json", "has_path_and_content",
        "think_leaked_into_content", "has_equals", "has_hashcode", "has_main", "wall_s")
for line in open(path):
    d = json.loads(line)
    out = {k: d[k] for k in KEYS if d.get(k) is not None}
    t = d.get("server_timings") or {}
    if t:
        out["srv_decode_tps"] = round(t.get("predicted_per_second") or 0, 2)
        out["srv_predicted_n"] = t.get("predicted_n")
    m = d.get("mon") or {}
    out["vram_max"] = m.get("vram_used_max_mib"); out["rss_max"] = m.get("rss_max_mib")
    out["memavail_min"] = m.get("memavail_min_mib"); out["swapfree_min"] = m.get("swapfree_min_mib")
    print(d["test"], json.dumps(out, ensure_ascii=False))
