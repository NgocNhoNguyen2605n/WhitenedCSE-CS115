"""Sáu biến thể mô hình của giai đoạn B (xem tasks/2026-11-30_b-eval.md).

Checkpoint WhitenedCSE trên HF (SupstarZh/whitenedcse-bert-base) là thư mục output thô của trainer SimCSE:
- nằm trong thư mục con `unsup-whitenedcse-bert-base-uncased/`, kiến trúc `BertForCL`;
- không có tokenizer dùng được ở gốc repo → dùng tokenizer bert-base-uncased (vocab.txt trùng sha256, kiểm 30/11/2026);
- chưa qua simcse_to_huggingface.py → không có pooler; chế độ `cls` lấy `mlp.dense` (đã huấn luyện) làm pooler,
  đúng như bộ chuyển đổi của SimCSE (lưu ý: MLP của WhitenedCSE = SGW → dense → tanh, ở đây bỏ SGW).
"""

WCSE = dict(model_id="SupstarZh/whitenedcse-bert-base", subfolder="unsup-whitenedcse-bert-base-uncased",
            revision="00fc045d0853c775627a15303c3889b37afbd8d7", tokenizer_id="bert-base-uncased")

VARIANTS = {
    "bert_cls": dict(model_id="bert-base-uncased", pooling="cls_before_pooler", whiten=False),
    "bert_avgfl": dict(model_id="bert-base-uncased", pooling="avg_first_last", whiten=False),
    "bert_whiten": dict(model_id="bert-base-uncased", pooling="avg_first_last", whiten=True),
    "simcse": dict(model_id="princeton-nlp/unsup-simcse-bert-base-uncased", pooling="cls_before_pooler", whiten=False),
    "wcse_cbp": dict(**WCSE, pooling="cls_before_pooler", whiten=False),
    "wcse_cls": dict(**WCSE, pooling="cls", whiten=False, pooler_from_mlp=True),
}
ORDER = list(VARIANTS)
REFERENCE_MODEL = "bert-base-uncased"   # pooler gốc để so sánh trong meta.json


def split_queues(names, n=2):
    """Chia danh sách biến thể thành n hàng đợi xen kẽ (0, 2, 4 | 1, 3, 5)."""
    return [names[i::n] for i in range(n)]
