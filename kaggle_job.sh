#!/usr/bin/env bash
# Điểm vào của notebook Kaggle nnnho2605/whitenedcse-cs115: ô cuối chạy `bash kaggle_job.sh` với JOB=... (Hub ghi đè env).
# Notebook clone repo này lúc chạy, nên đổi file này (và push) là đổi thí nghiệm.
#
# Jobs:
#   smoke   GPU, python, token có hay không. ~1 phút.
#   b_eval  giai đoạn B (jobs/run_b_eval.sh): VARIANTS=a,b,... SMOKE=1 RELEASE=... Đầu ra /kaggle/working/b_eval/*.tar.gz + release.
set -euo pipefail
cd "$(dirname "$0")"
JOB=${JOB:-smoke}
echo "JOB | $JOB | commit $(git rev-parse --short HEAD) | GITHUB_TOKEN: $([ -n "${GITHUB_TOKEN:-}" ] && echo yes || echo no) | HF_TOKEN: $([ -n "${HF_TOKEN:-}" ] && echo yes || echo no)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

case "$JOB" in
  smoke)
    python --version
    python -c "import torch, transformers; n = torch.cuda.device_count(); print('SMOKE | torch', torch.__version__, '| transformers', transformers.__version__, '| cuda', n, [torch.cuda.get_device_name(i) for i in range(n)])"
    echo "SMOKE | done";;
  b_eval)
    bash jobs/run_b_eval.sh;;
  c_train)
    bash jobs/run_c_train.sh;;
  c_table36)
    export NGPU=${NGPU:-2}
    export SMOKE=${SMOKE:-0}
    export RUNS="wcse_s1=--method wcse --bert-passes 1 --perm per_view --num-groups 128 --m 3 --seed 1;simcse_s1=--method simcse --seed 1;group_s1=--method wcse --bert-passes m+1 --perm none --num-groups 128 --m 1 --seed 1;sgw_m1_s1=--method wcse --bert-passes m+1 --perm per_view --num-groups 128 --m 1 --seed 1;pca_s1=--method wcse --whiten pca --bert-passes m+1 --perm none --num-groups 1 --m 1 --seed 1;zca_s1=--method wcse --whiten eigh --bert-passes m+1 --perm none --num-groups 1 --m 1 --seed 1"
    bash jobs/run_c_train.sh;;
  *) echo "unknown JOB=$JOB"; exit 2;;
esac
