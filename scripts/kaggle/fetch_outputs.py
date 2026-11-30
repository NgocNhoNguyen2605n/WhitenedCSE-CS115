#!/usr/bin/env python3
"""Download the output tarballs (*.tar.gz) of finished Kaggle versions of the WhitenedCSE notebook, via the Research Hub's
Kaggle RPC (no token is read here). Needed because the shared GITHUB_TOKEN cannot create releases from Kaggle.

python3 scripts/kaggle/fetch_outputs.py OUT_DIR VERSION:ACCOUNT [VERSION:ACCOUNT ...]
e.g. python3 scripts/kaggle/fetch_outputs.py outputs/e0_raw 12:hoaithu 16:hoangtien
"""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/Users/nho/Documents/NCKH /research-hub")
from hub import kaggle, store  # noqa: E402

USER, SLUG = "nnnho2605", "whitenedcse-cs115"


def main() -> int:
    out_dir = Path(sys.argv[1])
    cfg = store.load_config()
    accs = {a["id"]: a for a in cfg["kaggle"]["accounts"]}
    rc = 0
    for item in sys.argv[2:]:
        version, acc = item.split(":")
        res = kaggle.call(accs[acc], "ListKernelSessionOutput",
                          {"userName": USER, "kernelSlug": SLUG, "versionLabel": f"v{version}"}, timeout=120)
        files = [f for f in res.get("files", []) if f.get("file_name", f.get("fileName", "")).endswith(".tar.gz")]
        if not files:
            print(f"v{version}: no tarballs in output", flush=True)
            rc = 1
            continue
        for f in files:
            name = Path(f.get("file_name") or f.get("fileName")).name
            dest = out_dir / f"v{version}" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            r = subprocess.run(["curl", "-sfL", "-o", str(dest), f["url"]], capture_output=True, text=True)
            ok = r.returncode == 0 and dest.stat().st_size > 0
            print(f"v{version}: {name} {'OK ' + str(dest.stat().st_size) if ok else 'FAILED'}", flush=True)
            rc |= 0 if ok else 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
