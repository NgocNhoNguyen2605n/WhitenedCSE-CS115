"""Fetch / upload GitHub release assets from a Kaggle job, so sessions never need attached inputs.

The token is read from the GITHUB_TOKEN environment variable, else from the Kaggle secret of the same name (the notebook's
subprocess inherits the secrets environment). It is never printed.

  python scripts/kaggle/release_io.py fetch --release sweep-models --pattern 'e3a_diver_ep5\\.tar$' --dest /kaggle/temp/dl
  python scripts/kaggle/release_io.py fetch --release embeddings-diver-ep5 --pattern '\\.npy$' --dest OUT/embeddings/<slug>
  python scripts/kaggle/release_io.py upload --release embeddings-diver-negb-ep2 --files a.npy b.npy [--notes "..."]

fetch: every asset whose name matches the regex, skipped when a file of the same size is already there; .tar files can be
unpacked with --untar DIR. upload: creates the release when missing; an asset of the same name is replaced. Exit status 1
on any failure (the caller decides whether that is fatal).
"""
import argparse
import json
import os
import re
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REPO = "NgocNhoNguyen2605n/WhitenedCSE-CS115"
API = f"https://api.github.com/repos/{REPO}"


SECRET_SNIPPET = ("from kaggle_secrets import UserSecretsClient; import sys; "
                  "sys.stdout.write(UserSecretsClient().get_secret('GITHUB_TOKEN'))")


def token():
    """GITHUB_TOKEN env var, else the Kaggle secret. The job runs in the repo's .venv, which has no kaggle_secrets
    module, so the secret is read by the kernel's own Python (subprocess; the value never reaches the log)."""
    import shutil
    import subprocess
    value = os.environ.get("GITHUB_TOKEN")
    if value:
        return value
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("GITHUB_TOKEN")
    except Exception:  # noqa: BLE001 - try the kernel's Python next
        pass
    errors = []
    for python in ("/usr/local/bin/python3", "/usr/local/bin/python", "/usr/bin/python3", shutil.which("python3") or ""):
        if not python or not os.path.exists(python) or os.path.realpath(python) == os.path.realpath(sys.executable):
            continue
        result = subprocess.run([python, "-c", SECRET_SNIPPET], capture_output=True, text=True, timeout=120)
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
        errors.append(f"{python}: {result.stderr.strip().splitlines()[-1] if result.stderr.strip() else result.returncode}")
    sys.exit("RELEASE | no GitHub token: set GITHUB_TOKEN or attach the Kaggle secret GITHUB_TOKEN | " + " ; ".join(errors))


def call(url, method="GET", data=None, headers=None, tok=None):
    request = urllib.request.Request(url, data=data, method=method, headers={
        "Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json", **(headers or {})})
    with urllib.request.urlopen(request, timeout=600) as response:
        body = response.read()
        return json.loads(body) if body and response.headers.get("Content-Type", "").startswith("application/json") else body


def release(name, tok, create=False, notes=""):
    try:
        return call(f"{API}/releases/tags/{name}", tok=tok)
    except urllib.error.HTTPError as error:
        if error.code != 404 or not create:
            raise
    body = json.dumps({"tag_name": name, "name": name, "body": notes, "draft": False, "prerelease": False}).encode()
    return call(f"{API}/releases", "POST", body, {"Content-Type": "application/json"}, tok)


def fetch(args, tok):
    rel = release(args.release, tok)
    wanted = [a for a in rel["assets"] if re.search(args.pattern, a["name"])]
    if not wanted:
        sys.exit(f"RELEASE | {args.release}: no asset matches {args.pattern!r}")
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    for asset in wanted:
        target = dest / asset["name"]
        if target.is_file() and target.stat().st_size == asset["size"]:
            print(f"RELEASE | have {asset['name']} ({asset['size'] / 1e6:.0f} MB)", flush=True)
        else:
            request = urllib.request.Request(asset["url"], headers={"Authorization": f"Bearer {tok}",
                                                                    "Accept": "application/octet-stream"})
            tmp = target.with_suffix(target.suffix + ".part")
            expected = asset["size"]
            for attempt in range(4):
                try:
                    got = 0
                    with urllib.request.urlopen(request, timeout=600) as response, open(tmp, "wb") as stream:
                        while True:
                            chunk = response.read(1 << 22)
                            if not chunk:
                                break
                            stream.write(chunk)
                            got += len(chunk)
                    if got == expected:
                        break
                    print(f"RELEASE | short read {asset['name']}: {got}/{expected} bytes (attempt {attempt + 1}/4)",
                          flush=True)
                except Exception as exc:
                    print(f"RELEASE | fetch error {asset['name']} (attempt {attempt + 1}/4): {exc}", flush=True)
                if tmp.exists():
                    tmp.unlink()
                if attempt < 3:
                    time.sleep(5 * (attempt + 1))
            else:
                sys.exit(f"RELEASE | FAILED to fetch complete {args.release}/{asset['name']} ({expected} bytes)")
            tmp.replace(target)
            print(f"RELEASE | fetched {args.release}/{asset['name']} ({expected / 1e6:.0f} MB)", flush=True)
        if args.untar and target.name.endswith((".tar", ".tar.gz", ".tgz")):
            Path(args.untar).mkdir(parents=True, exist_ok=True)
            with tarfile.open(target) as archive:
                archive.extractall(args.untar)
            print(f"RELEASE | unpacked {asset['name']} -> {args.untar}", flush=True)


def upload(args, tok):
    rel = release(args.release, tok, create=True, notes=args.notes or "")
    existing = {a["name"]: a for a in rel.get("assets", [])}
    base = rel["upload_url"].split("{")[0]
    failed = 0
    for path in map(Path, args.files):
        if not path.is_file():
            print(f"RELEASE | missing {path}", flush=True)
            failed += 1
            continue
        if path.stat().st_size >= 2 * 1024 ** 3:
            print(f"RELEASE | {path.name} is 2 GB or more: GitHub refuses it, split it first", flush=True)
            failed += 1
            continue
        try:
            if path.name in existing:
                call(f"{API}/releases/assets/{existing[path.name]['id']}", "DELETE", tok=tok)
            with open(path, "rb") as stream:
                request = urllib.request.Request(f"{base}?name={urllib.parse.quote(path.name)}", data=stream, method="POST",
                                                 headers={"Authorization": f"Bearer {tok}",
                                                          "Content-Type": "application/octet-stream",
                                                          "Content-Length": str(path.stat().st_size)})
                with urllib.request.urlopen(request, timeout=3600) as response:
                    response.read()
            print(f"RELEASE | uploaded {args.release}/{path.name} ({path.stat().st_size / 1e6:.0f} MB)", flush=True)
        except urllib.error.HTTPError as error:
            print(f"RELEASE | upload of {path.name} failed: HTTP {error.code} {error.reason}", flush=True)
            failed += 1
    if args.notes and rel.get("body", "") != args.notes:
        call(f"{API}/releases/{rel['id']}", "PATCH", json.dumps({"body": args.notes}).encode(),
             {"Content-Type": "application/json"}, tok)
    if failed:
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--release", required=True)
    f.add_argument("--pattern", required=True, help="regex on the asset name")
    f.add_argument("--dest", required=True)
    f.add_argument("--untar", help="unpack .tar/.tar.gz assets into this folder")
    u = sub.add_parser("upload")
    u.add_argument("--release", required=True)
    u.add_argument("--files", nargs="+", required=True)
    u.add_argument("--notes", help="release description (created or replaced)")
    args = parser.parse_args()
    staging = os.environ.get("RETECO_RELEASE_STAGING")
    if args.command == "upload" and staging:
        from colab_release_stage import stage
        stage(Path(staging), args.release, args.files)
        return
    tok = token()
    try:
        (fetch if args.command == "fetch" else upload)(args, tok)
    except urllib.error.HTTPError as error:
        sys.exit(f"RELEASE | {args.command} failed: HTTP {error.code} {error.reason}")


if __name__ == "__main__":
    main()
