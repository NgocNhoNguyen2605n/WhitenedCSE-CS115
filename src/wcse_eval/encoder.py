"""Encoder câu: BERT + pooling kiểu SimCSE (evaluation.py) + làm trắng tuỳ chọn (Su và cs. 2021)."""
import os

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def resolve(model_id):
    """WCSE_MODEL_OVERRIDE=<thư mục> thay mọi model id (chỉ dùng cho test CPU với mô hình siêu nhỏ)."""
    return os.environ.get("WCSE_MODEL_OVERRIDE") or model_id


def pool(outputs, attention_mask, pooling):
    if pooling == "cls":
        return outputs.pooler_output
    if pooling == "cls_before_pooler":
        return outputs.last_hidden_state[:, 0]
    if pooling == "avg_first_last":
        m = attention_mask.unsqueeze(-1).to(outputs.hidden_states[1].dtype)
        h = (outputs.hidden_states[1] + outputs.hidden_states[-1]) / 2.0
        return (h * m).sum(1) / m.sum(1)
    raise ValueError(f"pooling không hỗ trợ: {pooling}")


def _raw_state_dict(model_id, subfolder=None, revision=None):
    """state_dict gốc của checkpoint (kể cả khoá mlp.* mà BertModel bỏ qua)."""
    local = resolve(model_id)
    if os.path.isdir(local):
        base = os.path.join(local, subfolder or "")
        for name in ("pytorch_model.bin", "model.safetensors"):
            p = os.path.join(base, name)
            if os.path.exists(p):
                break
    else:
        from huggingface_hub import hf_hub_download
        p = None
        for name in ("pytorch_model.bin", "model.safetensors"):
            try:
                p = hf_hub_download(model_id, name, subfolder=subfolder, revision=revision)
                break
            except Exception:  # noqa: BLE001
                continue
    if p is None or not os.path.exists(p):
        raise FileNotFoundError(f"không tìm thấy trọng số của {model_id}")
    if p.endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(p)
    return torch.load(p, map_location="cpu", weights_only=True)


class Encoder:
    def __init__(self, model_id, pooling, device=None, batch_size=128, max_length=512,
                 subfolder=None, revision=None, tokenizer_id=None, pooler_from_mlp=False):
        self.model_id, self.pooling = model_id, pooling
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        kw = {}
        if not os.environ.get("WCSE_MODEL_OVERRIDE"):
            kw = {k: v for k, v in (("subfolder", subfolder), ("revision", revision)) if v}
        self.tokenizer = AutoTokenizer.from_pretrained(resolve(tokenizer_id or model_id))
        self.model = AutoModel.from_pretrained(resolve(model_id), **kw)
        self.pooler_source = "checkpoint" if pooling == "cls" else None
        if pooler_from_mlp:
            sd = _raw_state_dict(model_id, subfolder if not os.environ.get("WCSE_MODEL_OVERRIDE") else None, revision)
            if "mlp.dense.weight" not in sd:
                raise KeyError("checkpoint không có mlp.dense.* để làm pooler")
            with torch.no_grad():
                self.model.pooler.dense.weight.copy_(sd["mlp.dense.weight"])
                self.model.pooler.dense.bias.copy_(sd["mlp.dense.bias"])
            self.pooler_source = "mlp.dense (giống simcse_to_huggingface.py)"
            self.raw_keys = sorted(k for k in sd if not k.startswith("bert.encoder"))
        self.model = self.model.to(self.device).eval()
        self.batch_size, self.max_length = batch_size, max_length
        self.mu = self.W = None

    @torch.no_grad()
    def encode_raw(self, sentences, return_cls_raw=False):
        """Embedding sau pooling, chưa làm trắng. return_cls_raw → thêm last_hidden_state[:,0]."""
        outs, raws = [], []
        need_hidden = self.pooling == "avg_first_last"
        for i in range(0, len(sentences), self.batch_size):
            batch = self.tokenizer(list(sentences[i:i + self.batch_size]), padding=True, truncation=True,
                                   max_length=self.max_length, return_tensors="pt").to(self.device)
            o = self.model(**batch, output_hidden_states=need_hidden, return_dict=True)
            outs.append(pool(o, batch["attention_mask"], self.pooling).float().cpu().numpy())
            if return_cls_raw:
                raws.append(o.last_hidden_state[:, 0].float().cpu().numpy())
        dim = self.model.config.hidden_size
        e = np.concatenate(outs) if outs else np.zeros((0, dim), np.float32)
        if return_cls_raw:
            return e, (np.concatenate(raws) if raws else np.zeros((0, dim), np.float32))
        return e

    def fit_whitening(self, sentences):
        """μ, W = U diag(1/√s) từ SVD hiệp phương sai (chia n), đúng BERT-whitening, giữ đủ chiều."""
        X = self.encode_raw(sentences).astype(np.float64)
        self.mu = X.mean(0, keepdims=True)
        cov = (X - self.mu).T @ (X - self.mu) / len(X)
        u, s, _ = np.linalg.svd(cov)
        self.W = u @ np.diag(1.0 / np.sqrt(s))
        return self.mu, self.W

    def transform(self, X):
        if self.W is None:
            return X
        return ((X.astype(np.float64) - self.mu) @ self.W).astype(np.float32)

    def encode(self, sentences):
        return self.transform(self.encode_raw(sentences))
