"""Wait in the background until a watched Kaggle version ends, then exit so the Claude chat that started it wakes up.

Usage: python3 scripts/agents/chat_watch.py 1244 1245 1246 [--interval 60]
Reads the Research Hub state file only (no Kaggle calls, no tokens). Exits 0 with one JSON line per ended version
(status COMPLETE / ERROR / CANCEL*) as soon as at least one watched version has ended. A version the Hub relaunched
after QUEUED is followed through the watcher rule chain when the rule records `chains[<old>]["next"]`.
"""
import argparse
import json
import time
from pathlib import Path

DATA = Path(__file__).resolve().parents[4] / "research-hub-data" / "data"
ENDED = ("COMPLETE", "ERROR", "CANCEL")


def load(name):
    try:
        return json.loads((DATA / name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def successor(key):
    rules = load("watch_rules.json")
    rules = rules if isinstance(rules, list) else rules.get("rules", [])
    for rule in rules:
        nxt = ((rule.get("chains") or {}).get(key) or {}).get("next")
        if nxt:
            return nxt
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("versions", nargs="+")
    ap.add_argument("--interval", type=int, default=60)
    args = ap.parse_args()
    keys = [v if "/" in v else f"nnnho2605/reteco/{v}" for v in args.versions]
    while True:
        versions = load("kaggle_versions.json").get("versions", {})
        done = []
        for i, key in enumerate(keys):
            status = str((versions.get(key) or {}).get("status") or "")
            if status.startswith(ENDED):
                nxt = successor(key)
                if status.startswith("CANCEL") and nxt:
                    keys[i] = nxt  # relaunched after QUEUED: keep waiting on the new version
                    continue
                info = versions[key]
                done.append({"key": key, "status": status, "account": info.get("account"), "note": info.get("note")})
        if done:
            for row in done:
                print(json.dumps(row, ensure_ascii=False))
            print(json.dumps({"still_watching": [k for k in keys if k not in {r["key"] for r in done}]}))
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
