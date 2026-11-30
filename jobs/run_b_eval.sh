#!/usr/bin/env bash
# Giai đoạn B: chấm các biến thể có sẵn trên 2 GPU song song (hai hàng đợi xen kẽ).
# Env: VARIANTS (mặc định cả 6, cách nhau dấu phẩy), SMOKE=1 (chạy thử nhỏ), RELEASE (mặc định rỗng = không upload), ALLOW_CPU=1 (test),
#      WORK (thư mục tạm), OUT (đầu ra), NGPU (mặc định 2), SKIP_INSTALL=1, SKIP_MTEB=1, EXTRA_ARGS (thêm cho run_variant, dùng khi test).
set -uo pipefail
cd "$(dirname "$0")/.."
REPO=$(pwd)
SMOKE=${SMOKE:-0}
WORK=${WORK:-/kaggle/temp/wcse_b}
OUT=${OUT:-/kaggle/working/b_eval}
NGPU=${NGPU:-2}
SUFFIX=""; [ "$SMOKE" = "1" ] && SUFFIX="-smoke"
# Token GitHub trên Kaggle không ghi được release của repo này (HTTP 403, 30/11) → mặc định không upload;
# tải output về Mac rồi `gh release upload`. Đặt RELEASE=<tên> để thử upload từ Kaggle.
RELEASE=${RELEASE:-}
VARIANTS=${VARIANTS:-bert_cls,bert_avgfl,bert_whiten,simcse,wcse_cbp,wcse_cls}
SIMCSE_COMMIT=$(python -c "import sys; sys.path.insert(0, 'src'); from wcse_eval.run_senteval import SIMCSE_COMMIT; print(SIMCSE_COMMIT)")
SIMCSE_DIR=${SIMCSE_DIR:-$WORK/SimCSE}
TASK_PATH=${TASK_PATH:-$SIMCSE_DIR/SentEval/data}
WIKI=${WIKI:-$WORK/wiki1m_for_simcse.txt}
mkdir -p "$WORK" "$OUT"

if [ "${SKIP_INSTALL:-0}" != "1" ]; then
  pip install -q -r requirements-gpu.txt || { echo "B | pip install lỗi"; exit 3; }
fi
python -c "import torch, transformers, mteb; print('B | torch', torch.__version__, '| transformers', transformers.__version__, '| mteb', mteb.__version__, '| cuda', torch.cuda.is_available(), torch.cuda.device_count())"
if [ "${ALLOW_CPU:-0}" != "1" ] && ! python -c "import torch, sys; sys.exit(0 if torch.cuda.device_count() >= 1 else 1)"; then
  echo "B | LỖI: không thấy GPU sau khi cài gói (torch bị thay?) → dừng"; exit 4
fi
if [ ! -d "$SIMCSE_DIR/SentEval" ]; then
  git clone -q https://github.com/princeton-nlp/SimCSE.git "$SIMCSE_DIR" && git -C "$SIMCSE_DIR" checkout -q "$SIMCSE_COMMIT" || { echo "B | clone SimCSE lỗi"; exit 3; }
fi
if [ ! -d "$TASK_PATH/downstream/STS" ]; then
  (cd "$TASK_PATH/downstream" && bash download_dataset.sh > /dev/null) || { echo "B | tải dữ liệu SentEval lỗi"; exit 3; }
fi
if [ ! -s "$WIKI" ]; then
  curl -sSL -o "$WIKI" https://huggingface.co/datasets/princeton-nlp/datasets-for-simcse/resolve/main/wiki1m_for_simcse.txt || { echo "B | tải wiki lỗi"; exit 3; }
fi
echo "B | SimCSE $(git -C "$SIMCSE_DIR" rev-parse --short HEAD) | wiki $(wc -l < "$WIKI") dòng | variants $VARIANTS | smoke $SMOKE"

SMOKE_ARG=""; [ "$SMOKE" = "1" ] && SMOKE_ARG="--smoke"
MTEB_ARG=""; [ "${SKIP_MTEB:-0}" = "1" ] && MTEB_ARG="--skip-mteb"
QUEUES=$(python -c "import sys; sys.path.insert(0, 'src'); from wcse_eval.variants import split_queues; print(' '.join(','.join(q) for q in split_queues('$VARIANTS'.split(','), $NGPU)))")

run_queue() {   # $1 = gpu id, $2 = danh sách biến thể
  local gpu=$1 list=$2 fail=0
  for v in ${list//,/ }; do
    [ -z "$v" ] && continue
    echo "B | GPU $gpu | bắt đầu $v"
    if CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH="$REPO/src" python -m wcse_eval.run_variant --variant "$v" --out "$OUT/$v" \
        --senteval-dir "$SIMCSE_DIR/SentEval" --task-path "$TASK_PATH" --wiki-file "$WIKI" $SMOKE_ARG $MTEB_ARG ${EXTRA_ARGS:-} \
        > "$OUT/$v.log" 2>&1; then
      tar czf "$OUT/$v$SUFFIX.tar.gz" -C "$OUT" "$v" "$v.log"
      grep -E '^(STEP|RESULT|DONE)' "$OUT/$v.log" | sed "s/^/B | GPU $gpu | /"
    else
      fail=1
      echo "B | GPU $gpu | LỖI $v"; tail -n 30 "$OUT/$v.log"
      tar czf "$OUT/$v$SUFFIX-failed.tar.gz" -C "$OUT" "$v.log" 2>/dev/null
    fi
  done
  return $fail
}

i=0; pids=()
for q in $QUEUES; do
  run_queue "$i" "$q" & pids+=($!)
  i=$((i + 1))
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done

if [ -n "$RELEASE" ]; then
  files=$(ls "$OUT"/*"$SUFFIX".tar.gz "$OUT"/*"$SUFFIX"-failed.tar.gz 2>/dev/null | sort -u)
  if [ -n "$files" ]; then
    python scripts/kaggle/release_io.py upload --release "$RELEASE" --files $files \
      --notes "Giai đoạn B: chấm mô hình có sẵn (jobs/run_b_eval.sh, commit $(git rev-parse --short HEAD))" \
      || echo "B | upload release lỗi (output vẫn ở $OUT)"
  fi
fi
echo "B | kết thúc | status $status"
exit $status
