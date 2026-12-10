#!/usr/bin/env bash
# Train independent runs on alternating GPU queues.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
WORK=${WORK:-/kaggle/temp/wcse_c}
OUT=${OUT:-/kaggle/working/c_train}
NGPU=${NGPU:-2}
SMOKE=${SMOKE:-0}
RELEASE=${RELEASE:-}
SIMCSE_DIR=${SIMCSE_DIR:-$WORK/SimCSE}
TASK_PATH=${TASK_PATH:-$SIMCSE_DIR/SentEval/data}
WIKI=${WIKI:-$WORK/wiki1m_for_simcse.txt}
cpu=${ALLOW_CPU:-0}
suffix=""
smoke_args=()
if [[ "$SMOKE" == 1 ]]; then
  suffix=-smoke
  smoke_args=(--max-steps 60 --eval-steps 30)
fi
[[ "$NGPU" =~ ^[1-9][0-9]*$ ]] || { echo "C | invalid NGPU"; exit 2; }
RUNS=${RUNS:?RUNS is required}; RUNS=${RUNS//@/;}   # Hub không cho ký tự ; trong env nên khi launch dùng @ thay ;
IFS=';' read -r -a runs <<< "$RUNS"
read -r -a extra_args <<< "${EXTRA_ARGS:-}"
names=()
archives=()
for run in "${runs[@]}"; do
  name=${run%%=*}
  if [[ "$run" != *=* || ! "$name" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_-]*$ ]]; then
    echo "C | invalid run entry: $name"; exit 2
  fi
  for previous in ${names[@]+"${names[@]}"}; do
    if [[ "$name" == "$previous" ]]; then
      echo "C | duplicate run name: $name"; exit 2
    fi
  done
  archive="$OUT/$name$suffix.tar.gz"
  for path in "$OUT/$name" "$OUT/$name.log" "$archive"; do
    if [[ -e "$path" || -L "$path" ]]; then
      echo "C | output already exists: $path"; exit 2
    fi
  done
  names+=("$name")
  archives+=("$archive")
done
if [[ "$cpu" == 1 ]]; then
  [[ -s "$WIKI" ]] || { echo "C | CPU test requires a local wiki fixture"; exit 2; }
  export HF_HUB_OFFLINE=1
fi
if [[ "${SKIP_INSTALL:-0}" != 1 ]]; then
  python -m pip install -q scipy scikit-learn || exit 3
fi
if [[ "$cpu" != 1 ]] && ! python -c 'import sys, torch; sys.exit(torch.cuda.device_count() < int(sys.argv[1]))' "$NGPU"; then
  echo "C | fewer visible GPUs than NGPU"; exit 4
fi
mkdir -p "$WORK" "$OUT"
if [[ "$cpu" != 1 ]]; then
  commit=$(python -c 'from wcse_eval.run_senteval import SIMCSE_COMMIT; print(SIMCSE_COMMIT)')
  if [[ ! -d "$SIMCSE_DIR/.git" ]]; then
    git clone -q https://github.com/princeton-nlp/SimCSE.git "$SIMCSE_DIR" || exit 3
  fi
  git -C "$SIMCSE_DIR" checkout -q "$commit" || exit 3
  if [[ ! -s "$TASK_PATH/downstream/STS/STSBenchmark/sts-dev.csv" ]]; then
    (cd "$TASK_PATH/downstream" && bash download_dataset.sh) || exit 3
  fi
  if [[ ! -s "$WIKI" ]]; then
    url=$(python -c 'from wcse_eval.dump_embeddings import WIKI_URL; print(WIKI_URL)')
    curl -fsSL -o "$WIKI.part" "$url" && mv "$WIKI.part" "$WIKI" || exit 3
  fi
  if [[ "$(awk 'END {print NR}' "$WIKI")" != 1000000 ]]; then
    echo "C | expected 1000000 wiki lines"; exit 3
  fi
fi

run_queue() {
  local gpu=$1 index name visible status=0
  local -a flags
  # Preserve the caller's GPU mask when it maps ordinal positions to devices.
  local -a devices
  IFS=, read -r -a devices <<< "${CUDA_VISIBLE_DEVICES:-}"
  visible=${devices[$gpu]:-$gpu}
  if [[ "$cpu" == 1 ]]; then visible=""; fi
  for ((index=gpu; index<${#runs[@]}; index+=NGPU)); do
    name=${names[index]}
    read -r -a flags <<< "${runs[index]#*=}"
    echo "C | queue $gpu | start $name"
    if (set -o noclobber
        CUDA_VISIBLE_DEVICES="$visible" python -m wcse_train.train ${flags[@]+"${flags[@]}"} ${smoke_args[@]+"${smoke_args[@]}"} ${extra_args[@]+"${extra_args[@]}"} \
          --wiki-file "$WIKI" --senteval-dir "$SIMCSE_DIR/SentEval" --task-path "$TASK_PATH" \
          --out "$OUT/$name" > "$OUT/$name.log" 2>&1) &&
       (set -o noclobber
        tar czf - -C "$OUT" "$name" "$name.log" > "${archives[index]}"); then
      grep -E '^(TRAIN|EVAL|DONE)' "$OUT/$name.log"
    else
      status=1
      echo "C | queue $gpu | failed $name"
      tail -n 25 "$OUT/$name.log" || true
    fi
  done
  return "$status"
}

pids=()
for ((gpu=0; gpu<NGPU && gpu<${#runs[@]}; gpu++)); do
  run_queue "$gpu" & pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if [[ "$status" == 0 && -n "$RELEASE" && "$cpu" != 1 ]]; then
  python scripts/kaggle/release_io.py upload --release "$RELEASE" --files "${archives[@]}" \
    --notes "Phase C training at $(git rev-parse --short HEAD)" ||
    echo "C | upload failed; archives are in $OUT"
fi
exit "$status"
