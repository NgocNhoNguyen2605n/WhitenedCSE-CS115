"""Chạy đối chứng SGW vs Group-whitening (m=3 + Dropout) trên Modal L4.

Mỗi phiên chạy tuần tự 2 biến thể đối chứng trên 1 GPU L4 (24 GB), lưu bền vào Modal Volume
và ghi summary.json về thư mục cục bộ outputs/modal_m3/.

Ví dụ chạy:
  modal run --detach jobs/modal_sgw_m3.py --session b64
"""
import json
import os
import subprocess
from pathlib import Path

import modal

REPO_URL = "https://github.com/NgocNhoNguyen2605n/WhitenedCSE-CS115.git"
REPO_COMMIT = "38e3f01"

SESSION_SPECS = {
    "b64": {
        "vol": "wcse-m3-b64",
        "runs": [
            (
                "sgw_m3_b64_s1",
                ["--method", "wcse", "--bert-passes", "m+1", "--m", "3", "--perm", "per_view",
                 "--num-groups", "128", "--batch-size", "64", "--lr", "3e-5", "--seed", "1"],
            ),
            (
                "group_m3_b64_s1",
                ["--method", "wcse", "--bert-passes", "m+1", "--m", "3", "--perm", "none",
                 "--num-groups", "128", "--batch-size", "64", "--lr", "3e-5", "--seed", "1"],
            ),
        ],
    },
    "b128": {
        "vol": "wcse-m3-b128",
        "runs": [
            (
                "sgw_m3_b128_s1",
                ["--method", "wcse", "--bert-passes", "m+1", "--m", "3", "--perm", "per_view",
                 "--num-groups", "128", "--batch-size", "128", "--lr", "1e-5", "--seed", "1"],
            ),
            (
                "group_m3_b128_s1",
                ["--method", "wcse", "--bert-passes", "m+1", "--m", "3", "--perm", "none",
                 "--num-groups", "128", "--batch-size", "128", "--lr", "1e-5", "--seed", "1"],
            ),
        ],
    },
}

app = modal.App("whitenedcse-sgw-m3")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "curl", "unzip")
    .pip_install(
        "torch==2.5.1",
        "transformers==4.49.0",
        "scipy",
        "scikit-learn",
        "numpy",
        "prettytable",
    )
    .apt_install("wget")
)

vol_b64 = modal.Volume.from_name("wcse-m3-b64", create_if_missing=True)
vol_b128 = modal.Volume.from_name("wcse-m3-b128", create_if_missing=True)


def _execute_session(session: str, vol: modal.Volume, smoke: bool = False) -> dict:
    spec = SESSION_SPECS[session]
    work = Path("/tmp/wcse_work")
    repo = work / "repo"
    simcse_dir = work / "SimCSE"
    task_path = simcse_dir / "SentEval" / "data"
    wiki = work / "wiki1m_for_simcse.txt"
    out_root = Path("/outputs") / session
    work.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"=== Modal session={session} smoke={smoke} ===", flush=True)
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], check=True)

    if not (repo / ".git").exists():
        subprocess.run(["git", "clone", "-q", REPO_URL, str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "checkout", "-q", REPO_COMMIT], check=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo / "src")
    env["TOKENIZERS_PARALLELISM"] = "false"

    commit = subprocess.check_output(
        ["python", "-c", "from wcse_eval.run_senteval import SIMCSE_COMMIT; print(SIMCSE_COMMIT)"],
        env=env, text=True,
    ).strip()
    if not (simcse_dir / ".git").exists():
        subprocess.run(["git", "clone", "-q", "https://github.com/princeton-nlp/SimCSE.git", str(simcse_dir)], check=True)
    subprocess.run(["git", "-C", str(simcse_dir), "checkout", "-q", commit], check=True)

    if not (task_path / "downstream/STS/STSBenchmark/sts-dev.csv").exists():
        subprocess.run(["bash", "download_dataset.sh"], cwd=str(task_path / "downstream"), check=True)

    if not wiki.exists():
        wiki_url = subprocess.check_output(
            ["python", "-c", "from wcse_eval.dump_embeddings import WIKI_URL; print(WIKI_URL)"],
            env=env, text=True,
        ).strip()
        subprocess.run(["curl", "-fsSL", "-o", str(wiki) + ".part", wiki_url], check=True)
        Path(str(wiki) + ".part").rename(wiki)

    results = {"session": session, "commit": REPO_COMMIT, "runs": {}}
    for name, flags in spec["runs"]:
        run_out = out_root / name
        summary_file = run_out / "summary.json"
        if summary_file.exists():
            print(f"SKIP {name}: already has summary.json", flush=True)
            results["runs"][name] = json.loads(summary_file.read_text(encoding="utf-8"))
            continue
        if run_out.exists():
            import shutil
            shutil.rmtree(run_out)

        cmd = [
            "python", "-u", "-m", "wcse_train.train",
            *flags,
            "--wiki-file", str(wiki),
            "--senteval-dir", str(simcse_dir / "SentEval"),
            "--task-path", str(task_path),
            "--out", str(run_out),
        ]
        if smoke:
            cmd += ["--max-steps", "10", "--eval-steps", "5"]

        print(f"\n>>> START {name}: {' '.join(flags)}", flush=True)
        proc = subprocess.run(cmd, cwd=str(repo), env=env)
        if proc.returncode != 0:
            results["runs"][name] = {"status": "failed", "returncode": proc.returncode}
            print(f"!!! FAILED {name} rc={proc.returncode}", flush=True)
        else:
            summary = json.loads(summary_file.read_text(encoding="utf-8"))
            results["runs"][name] = summary
            print(f"<<< DONE {name}: avg={summary.get('avg')} stsb_dev={summary.get('stsb_dev')} "
                  f"best_step={summary.get('best_step')} sec={summary.get('seconds')}", flush=True)
        (out_root / f"results_{session}.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        vol.commit()

    return results


@app.function(image=image, gpu="L4", timeout=10800, volumes={"/outputs": vol_b64})
def run_b64(smoke: bool = False) -> dict:
    return _execute_session("b64", vol_b64, smoke=smoke)


@app.function(image=image, gpu="L4", timeout=10800, volumes={"/outputs": vol_b128})
def run_b128(smoke: bool = False) -> dict:
    return _execute_session("b128", vol_b128, smoke=smoke)


@app.local_entrypoint()
def main(session: str = "b64", smoke: bool = False):
    if session not in SESSION_SPECS:
        raise ValueError(f"session must be one of {list(SESSION_SPECS)}")
    fn = run_b64 if session == "b64" else run_b128
    res = fn.remote(smoke=smoke)
    local_dir = Path("outputs/modal_m3")
    local_dir.mkdir(parents=True, exist_ok=True)
    out_file = local_dir / f"results_{session}.json"
    out_file.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"SAVED_LOCAL: {out_file}", flush=True)
    print(json.dumps({k: {"avg": v.get("avg"), "stsb_dev": v.get("stsb_dev"),
                          "best_step": v.get("best_step"), "seconds": v.get("seconds"),
                          "status": v.get("status", "ok")}
                      for k, v in res["runs"].items()}, indent=2, ensure_ascii=False), flush=True)
