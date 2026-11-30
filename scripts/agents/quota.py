#!/usr/bin/env python3
"""Remaining quota of the helper agents (Codex, Antigravity), one table, CPU only, no tokens printed.

Codex: the newest rate-limit event in ~/.codex/sessions/**/rollout-*.jsonl (written on every Codex turn; the value is as
of that turn, its age is shown). --refresh-codex first runs one tiny Codex turn (gpt-6.1-sol, low effort) to update it.
Antigravity: `agy -p /usage` (a local slash command, no model call).

Usage:
  python3 scripts/agents/quota.py [--refresh-codex] [--json]
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

CODEX = os.environ.get("CODEX_BIN", "/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex")


def fmt_reset(ts):
    if ts is None:
        return "?"
    dt = datetime.fromtimestamp(ts, timezone.utc).astimezone()
    left = ts - time.time()
    span = f"{left / 3600:.1f} h" if left < 2 * 86400 else f"{left / 86400:.1f} d"
    return f"{dt:%d/%m %H:%M} (in {span})"


def window_name(minutes):
    return {300: "5 hours", 10080: "weekly"}.get(minutes, f"{minutes} min")


def codex_rows(refresh):
    if refresh:
        subprocess.run([CODEX, "exec", "-m", "gpt-6.1-sol", "-c", 'model_reasoning_effort="low"', "-s", "read-only",
                        "--skip-git-repo-check", "-C", "/tmp", "Reply with the single word OK."],
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
    files = sorted(glob.glob(os.path.expanduser("~/.codex/sessions/**/rollout-*.jsonl"), recursive=True),
                   key=os.path.getmtime, reverse=True)
    for path in files[:20]:
        last = None
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if '"rate_limits"' in line:
                    last = line
        if not last:
            continue
        rec = json.loads(last)
        rl = (rec.get("payload") or {}).get("rate_limits") or rec.get("rate_limits") or {}
        age_h = (time.time() - os.path.getmtime(path)) / 3600
        rows = []
        for key in ("primary", "secondary"):
            w = rl.get(key)
            if w:
                rows.append({"agent": "Codex", "limit": window_name(w.get("window_minutes")),
                             "remaining_pct": round(100 - float(w.get("used_percent", 0)), 1),
                             "resets": fmt_reset(w.get("resets_at")), "note": f"as of {age_h:.1f} h ago"})
        return rows
    return [{"agent": "Codex", "limit": "-", "remaining_pct": None, "resets": "-", "note": "no Codex session log yet"}]


def agy_rows():
    try:
        out = subprocess.run(["agy", "-p", "/usage", "--print-timeout", "60s"], stdin=subprocess.DEVNULL,
                             capture_output=True, text=True, timeout=120, cwd="/tmp").stdout
    except (OSError, subprocess.TimeoutExpired) as exc:
        return [{"agent": "Antigravity", "limit": "-", "remaining_pct": None, "resets": "-", "note": f"agy failed: {exc}"}]
    rows = []
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) == 4 and parts[2].rstrip("%").replace(".", "", 1).isdigit():
            group, name, pct, reset = parts
            ts = datetime.fromisoformat(reset.replace("Z", "+00:00")).timestamp()
            label = name.replace(" Limit Remaining", "").replace(" Limit", "")
            rows.append({"agent": f"Antigravity · {group}", "limit": label.lower() if label != name else name,
                         "remaining_pct": float(pct.rstrip("%")), "resets": fmt_reset(ts), "note": "live"})
    return rows or [{"agent": "Antigravity", "limit": "-", "remaining_pct": None, "resets": "-", "note": "no /usage output"}]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--refresh-codex", action="store_true", help="run one tiny Codex turn first (uses a little quota)")
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    rows = codex_rows(a.refresh_codex) + agy_rows()
    if a.json:
        json.dump(rows, sys.stdout, indent=1, ensure_ascii=False)
        print()
        return
    print(f"{'Agent':38s} {'Limit':22s} {'Left':>6s}  {'Resets':24s} Note")
    for r in rows:
        left = "-" if r["remaining_pct"] is None else f"{r['remaining_pct']:.0f}%"
        print(f"{r['agent']:38s} {r['limit']:22s} {left:>6s}  {r['resets']:24s} {r['note']}")


if __name__ == "__main__":
    main()
