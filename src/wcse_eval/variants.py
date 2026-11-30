"""Sáu biến thể mô hình của giai đoạn B (xem tasks/2026-11-30_b-eval.md)."""

VARIANTS = {
    "bert_cls": dict(model_id="bert-base-uncased", pooling="cls_before_pooler", whiten=False),
    "bert_avgfl": dict(model_id="bert-base-uncased", pooling="avg_first_last", whiten=False),
    "bert_whiten": dict(model_id="bert-base-uncased", pooling="avg_first_last", whiten=True),
    "simcse": dict(model_id="princeton-nlp/unsup-simcse-bert-base-uncased", pooling="cls_before_pooler", whiten=False),
    "wcse_cbp": dict(model_id="SupstarZh/whitenedcse-bert-base", pooling="cls_before_pooler", whiten=False),
    "wcse_cls": dict(model_id="SupstarZh/whitenedcse-bert-base", pooling="cls", whiten=False),
}
ORDER = list(VARIANTS)
REFERENCE_MODEL = "bert-base-uncased"   # pooler gốc để so sánh trong meta.json


def split_queues(names, n=2):
    """Chia danh sách biến thể thành n hàng đợi xen kẽ (0, 2, 4 | 1, 3, 5)."""
    return [names[i::n] for i in range(n)]
