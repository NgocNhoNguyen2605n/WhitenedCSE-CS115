"""Tạo BertModel ngẫu nhiên siêu nhỏ + tokenizer từ vựng nhỏ, lưu vào một thư mục (không tải mạng)."""
import sys
from pathlib import Path

import torch
from transformers import BertConfig, BertModel, BertTokenizer

WORDS = ("a man is playing guitar woman dog cat runs the on in with good bad movie film great boring what who "
         "where when how why is it this that very not plot actor and of to are was ok nice terrible fun").split()


def make(out_dir, seed=0):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + sorted(set(WORDS))
    (out / "vocab.txt").write_text("\n".join(vocab) + "\n")
    tok = BertTokenizer(str(out / "vocab.txt"), do_lower_case=True)
    torch.manual_seed(seed)
    cfg = BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                     intermediate_size=64, max_position_embeddings=64)
    BertModel(cfg).save_pretrained(out)
    tok.save_pretrained(out)
    return out


if __name__ == "__main__":
    print(make(sys.argv[1]))
