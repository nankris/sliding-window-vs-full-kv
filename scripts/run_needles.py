#!/usr/bin/env python3
"""Run primary needle prompts against llama-server on :8085. Resumable.

Error rows are not treated as done. After repeated connection failures the
run aborts so a dead server cannot fill the results file with fake misses.
"""
from __future__ import annotations

import json, os, re, time, urllib.request, urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "needles_primary.jsonl"
OUT = Path(os.environ.get("NEEDLE_RESULTS", ROOT / "results" / "needles_primary.jsonl"))
OUT.parent.mkdir(exist_ok=True)
URL = os.environ.get("LLAMA_URL", "http://127.0.0.1:8085/v1/chat/completions")
HEALTH = os.environ.get("LLAMA_HEALTH", "http://127.0.0.1:8085/health")
SYS = "You extract a short code from the text. Reply with only the code."
USER_RE = re.compile(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", re.S)
MAX_RETRIES = 4
BACKOFF = (5, 15, 30, 60)


def user_text(prompt: str) -> str:
    m = USER_RE.search(prompt)
    if not m:
        raise ValueError("cannot parse user text")
    return m.group(1)


def norm(s: str) -> str:
    return re.sub(r"[^A-Z0-9-]", "", s.upper())


def is_good(rec: dict) -> bool:
    return (not rec.get("error")) and bool((rec.get("output") or "").strip() or rec.get("usage")) and rec.get("wall_s", 0) > 0.2


def already():
    done = set()
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if is_good(rec):
                    done.add((rec["arm"], rec["depth"], rec["seed"], rec["needle_id"], rec["L_target"]))
    return done


def health_ok() -> bool:
    try:
        with urllib.request.urlopen(HEALTH, timeout=5) as resp:
            return resp.status == 200
    except Exception:
        return False


def chat(user: str, max_tokens=32) -> dict:
    body = json.dumps({
        "temperature": 0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": SYS},
            {"role": "user", "content": user},
        ],
    }).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode())


def main():
    done = already()
    items = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"total={len(items)} already={len(done)}", flush=True)
    if not health_ok():
        raise SystemExit("server health is not 200; refusing to start")
    n_run = 0
    consecutive_fail = 0
    with OUT.open("a", encoding="utf-8") as f:
        for i, it in enumerate(items, 1):
            key = (it["arm"], it["depth"], it["seed"], it["needle_id"], it["L_target"])
            if key in done:
                continue
            user = user_text(it["prompt"])
            last_err = None
            resp = None
            t0 = time.time()
            for attempt, wait in enumerate([0, *BACKOFF][:MAX_RETRIES]):
                if wait:
                    print(f"  retry in {wait}s (attempt {attempt+1}, health={health_ok()})", flush=True)
                    time.sleep(wait)
                if not health_ok():
                    last_err = "server health not 200"
                    continue
                try:
                    t0 = time.time()
                    resp = chat(user)
                    last_err = None
                    break
                except Exception as e:
                    last_err = repr(e)[:400]
                    print(f"  error: {last_err}", flush=True)
            if last_err is not None or resp is None:
                consecutive_fail += 1
                print(f"ABORT after failure on item {i}/{len(items)}: {last_err}", flush=True)
                raise SystemExit(2)
            content = resp["choices"][0]["message"].get("content") or ""
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
            usage = resp.get("usage", {})
            timings = resp.get("timings", {})
            wall = time.time() - t0
            pred = norm(content)
            gold = norm(it["needle_code"])
            hit = bool(pred) and (pred == gold)
            rec = {
                "arm": it["arm"], "depth": it["depth"], "seed": it["seed"],
                "needle_id": it["needle_id"], "needle_code": it["needle_code"],
                "L_target": it["L_target"], "L_actual": it["L_actual"],
                "context_tokens": it["context_tokens"], "prompt_tokens_build": it["prompt_tokens"],
                "output": content, "hit": hit, "wall_s": round(wall, 3),
                "usage": usage, "timings": timings, "error": None,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n_run += 1
            consecutive_fail = 0
            print(f"[{i}/{len(items)}] {it['arm']} d={it['depth']} {it['needle_id']} hit={hit} {wall:.1f}s {content!r}", flush=True)
    print(f"done new={n_run}", flush=True)


if __name__ == "__main__":
    main()
