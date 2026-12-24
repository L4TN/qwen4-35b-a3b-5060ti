#!/usr/bin/env python3
"""Find the fastest settings on THIS machine (stdlib only).

Starts the server once per candidate of bench/candidates.json, measures code, reasoning and prose with real sampling,
then measures the current settings and the best candidate again. A candidate is recommended only if it wins that rematch
by 5% (geometric mean) and loses no more than 5% on any of the three texts.

  python3 bench/tune.py                    # measure everything, change nothing
  python3 bench/tune.py --apply            # also write the winner to the .env file (keeps a backup)
  python3 bench/tune.py --only atual,prob  # a few candidates
  python3 bench/tune.py --list

It stops the systemd service first (sudo) and does not start it again. Results: bench/tune.jsonl and a table at the end.
"""
import argparse, http.client, json, math, os, shlex, shutil, signal, statistics, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
CFG = json.load(open(os.path.join(HERE, "candidates.json"), encoding="utf-8"))
HOME = os.path.expanduser(os.environ.get(CFG["home_var"]) or CFG["home"])
ENV_FILE = os.path.join(HOME, CFG["env_file"])
KINDS = list(CFG["prompts"])
MIN_GAIN, MAX_LOSS = 1.05, 0.95
BEGIN, END = "# >>> bench/tune.py", "# <<< bench/tune.py"

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--apply", action="store_true")
ap.add_argument("--only", default="")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--port", type=int, default=18080)
ap.add_argument("--timeout", type=int, default=1200, help="seconds to wait for a start")
ap.add_argument("--list", action="store_true")
a = ap.parse_args()


def get(path, timeout=5):
    c = http.client.HTTPConnection("127.0.0.1", a.port, timeout=timeout)
    try:
        c.request("GET", path)
        r = c.getresponse()
        r.read()
        return r.status
    finally:
        c.close()


def ask(prompt, effort, max_tokens):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "stream": False,
            "reasoning_effort": effort, **CFG["sampling"]}
    c = http.client.HTTPConnection("127.0.0.1", a.port, timeout=1800)
    try:
        c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        raw = r.read()
    finally:
        c.close()
    if r.status != 200:
        raise RuntimeError("HTTP %d: %r" % (r.status, raw[:200]))
    return json.loads(raw).get("timings") or {}


def vram():
    try:
        return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                           stderr=subprocess.DEVNULL).split()[0])
    except Exception:
        return 0


def missing(cand):
    """The first file a candidate needs and does not have."""
    for path in cand.get("needs", []):
        if not os.path.exists(os.path.join(HOME, path)):
            return path
    return None


def stop(proc):
    subprocess.run(["docker", "stop", "-t", "20", CFG["container"]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def measure(cand, reps):
    """Start one candidate, run the prompts, stop it. Returns {"error": ...} when it does not start or answer."""
    log_path = os.path.join(tempfile.gettempdir(), "tune-%s.log" % cand["name"])
    with tempfile.NamedTemporaryFile("w", suffix=".env", delete=False) as f:
        f.writelines("%s=%s\n" % (k, shlex.quote(str(v))) for k, v in cand["env"].items())
    env = dict(os.environ, **{CFG["override_var"]: f.name, CFG["home_var"]: HOME})
    with open(log_path, "wb") as log:
        proc = subprocess.Popen([os.path.join(REPO, CFG["run"])], stdout=log, stderr=log, env=env, start_new_session=True)
    try:
        t0 = time.time()
        while True:
            if proc.poll() is not None:
                tail = open(log_path, errors="replace").read().strip().splitlines()[-3:]
                return {"error": "did not start: " + " | ".join(tail)[-300:], "log": log_path}
            try:
                if get("/health") == 200:
                    break
            except OSError:
                pass
            if time.time() - t0 > a.timeout:
                return {"error": "start timed out", "log": log_path}
            time.sleep(1)
        out = {"load_s": round(time.time() - t0), "vram": 0}
        ask("hi", "low", 32)                                    # warm-up, not counted
        for kind, (effort, max_tokens, prompt) in CFG["prompts"].items():
            runs = []
            for _ in range(reps):
                t = ask(prompt, effort, max_tokens)
                if not t.get("predicted_per_second"):
                    return {"error": "the server returned no decode speed", "log": log_path}
                runs.append(t)
                out["vram"] = max(out["vram"], vram())
            drafted = sum(t.get("draft_n") or 0 for t in runs)
            accepted = sum(t.get("draft_n_accepted") or 0 for t in runs)
            out[kind] = {"tps": round(statistics.median(t["predicted_per_second"] for t in runs), 1),
                         "accept_pct": round(100 * accepted / drafted, 1) if drafted else None}
        out["mean"] = round(math.exp(sum(math.log(out[k]["tps"]) for k in KINDS) / len(KINDS)), 1)
        return out
    except (OSError, RuntimeError, ValueError, http.client.HTTPException) as e:
        return {"error": "stopped answering: %s" % e, "log": log_path}
    finally:
        stop(proc)
        os.unlink(f.name)


def record(cand, res, phase):
    with open(os.path.join(HERE, "tune.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "phase": phase, "name": cand["name"],
                            "env": cand["env"], **res}, ensure_ascii=False) + "\n")


def row(cand, res):
    if "error" in res:
        return "| %s | %s |" % (cand["name"], res["error"].replace("|", "/")[:160])
    cells = ["%.1f%s" % (res[k]["tps"], " (%.0f%%)" % res[k]["accept_pct"] if res[k]["accept_pct"] is not None else "")
             for k in KINDS]
    return "| %s | %s | %.1f | %d | %s |" % (cand["name"], " | ".join(cells), res["mean"], res["vram"], cand.get("note", ""))


def beats(new, old):
    return new["mean"] >= MIN_GAIN * old["mean"] and all(new[k]["tps"] >= MAX_LOSS * old[k]["tps"] for k in KINDS)


def apply(cand):
    lines = open(ENV_FILE, encoding="utf-8").read().splitlines() if os.path.exists(ENV_FILE) else []
    if lines:
        shutil.copy(ENV_FILE, ENV_FILE + ".bak")
    if BEGIN in lines and END in lines:
        lines = lines[:lines.index(BEGIN)] + lines[lines.index(END) + 1:]
    lines += [BEGIN] + ["%s=%s" % (k, shlex.quote(str(v))) for k, v in cand["env"].items()] + [END]
    os.makedirs(HOME, exist_ok=True)
    with open(ENV_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


cands = CFG["candidates"]
if a.list:
    for c in cands:
        print("%-20s %-60s %s" % (c["name"], " ".join("%s=%s" % i for i in c["env"].items()) or "(current settings)",
                                  "missing " + missing(c) if missing(c) else c.get("note", "")))
    sys.exit()
base = cands[0]
if a.only:
    names = a.only.split(",")
    unknown = set(names) - {c["name"] for c in cands}
    if unknown:
        sys.exit("unknown candidate: " + ", ".join(sorted(unknown)))
    cands = [c for c in cands if c is base or c["name"] in names]

if subprocess.run(["systemctl", "is-active", "--quiet", CFG["service"]], stderr=subprocess.DEVNULL).returncode == 0:
    print("stopping %s (sudo)" % CFG["service"], flush=True)
    subprocess.run(["sudo", "systemctl", "stop", CFG["service"]], check=True)
try:
    get("/health")
    sys.exit("another server answers on port %d: stop it first" % a.port)
except OSError:
    pass

results = {}
for c in cands:
    if missing(c):
        print("- %s: skipped, missing %s" % (c["name"], os.path.join(HOME, missing(c))), flush=True)
        continue
    print("- %s ..." % c["name"], flush=True)
    results[c["name"]] = res = measure(c, a.reps)
    record(c, res, "sweep")
    print("  " + row(c, res), flush=True)

print("\n| candidate | %s | mean | VRAM MiB | note |\n|%s" % (" | ".join(k + " tok/s (accepted)" for k in KINDS), "---|" * (len(KINDS) + 4)))
for c in cands:
    if c["name"] in results:
        print(row(c, results[c["name"]]))

ok = {c["name"]: c for c in cands if "mean" in results.get(c["name"], {})}
if base["name"] not in ok:
    sys.exit("\nThe current settings did not run, so there is nothing to compare with. See the log above.")
# "tradeoff" candidates give up quality or context: measured and shown, never chosen for you
rivals = sorted((c for n, c in ok.items() if c is not base and not c.get("tradeoff")), key=lambda c: -results[c["name"]]["mean"])
best = next((c for c in rivals if beats(results[c["name"]], results[base["name"]])), None)
if best is None:
    print("\nNo candidate beats the current settings by 5% without losing on one of the texts. Keep them.")
    sys.exit()

print("\nrematch: %s against %s" % (best["name"], base["name"]), flush=True)
again = {}
for c in (best, base):
    again[c["name"]] = measure(c, a.reps + 2)
    record(c, again[c["name"]], "rematch")
    print("  " + row(c, again[c["name"]]), flush=True)
if any("error" in r for r in again.values()) or not beats(again[best["name"]], again[base["name"]]):
    print("\n%s did not repeat its win. Keep the current settings." % best["name"])
    sys.exit()
gain = 100 * (again[best["name"]]["mean"] / again[base["name"]]["mean"] - 1)
print("\nWinner: %s, +%.0f%% on the mean of the three texts." % (best["name"], gain))
if a.apply:
    apply(best)
    print("Written to %s. Start the service again to use it." % ENV_FILE)
else:
    print("To keep it, run again with --apply or put this in %s:" % ENV_FILE)
    print("\n".join("%s=%s" % (k, shlex.quote(str(v))) for k, v in best["env"].items()))
