"""Offline CPU checks. Optionally persist fixtures for the Kaggle job smoke."""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import BertConfig, BertModel, BertTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wcse_train.model import ContrastiveModel, positive_loss
from wcse_train.sgw import sample_transform, transform, whiten, whitening_matrix
from wcse_train.train import parse_args, train


def check_math():
    torch.manual_seed(7)
    z = torch.randn(256, 48)
    z = z + 0.6 * z.roll(1, dims=1)
    for method, tolerance in (("eigh", 1e-4), ("ns", 0.05)):
        for g in (2, 6, 12):
            _, error = whiten(z, None, 48 // g, method, 5, 1e-5, True, True)
            normalized = error / g ** 0.5
            assert normalized < tolerance, (method, g, normalized)
            print(f"PASS covariance {method} g={g} normalized_error={normalized:.6f} tolerance={tolerance}")

    for rotation in ("perm", "orth"):
        t = sample_transform(z, rotation, "per_view")
        torch.testing.assert_close(transform(transform(z, t), t, True), z, atol=5e-6, rtol=0)
    assert sample_transform(z, "perm", "none") is None
    h, _ = whiten(z, None, 8, "eigh", 5, 1e-5, True)
    manual = []
    for chunk in z.split(6, dim=1):
        x = chunk - chunk.mean(0)
        manual.append(x @ whitening_matrix(x.T @ x / len(x), "eigh", 5, 1e-5, True))
    torch.testing.assert_close(h, torch.cat(manual, dim=1), atol=1e-5, rtol=0)
    print("PASS transform inverses and no-permutation group whitening")

    p = (torch.arange(48).reshape(8, 6)[:, [2, 0, 4, 3, 5, 1]]).flatten()
    h_perm, _ = whiten(z, p, 8, "eigh", 5, 1e-5, True)
    torch.testing.assert_close(h_perm, h, atol=1e-5, rtol=0)
    print(f"PASS within-group equivariance max_error={(h_perm - h).abs().max():.2e}")

    cov = torch.diag(torch.arange(1.0, 7.0)).requires_grad_()
    for method in ("eigh", "ns"):
        w = whitening_matrix(cov, method, 5, 1e-5, True)
        assert not w.requires_grad
        (z[:, :6].requires_grad_() @ w).sum().backward()
        assert cov.grad is None
        whitening_matrix(cov, method, 5, 1e-5, False).sum().backward()
        assert torch.isfinite(cov.grad).all() and cov.grad.abs().sum() > 0
        cov.grad = None
    print("PASS stop-gradient and finite covariance gradients for both methods")

    with torch.autocast("cpu", dtype=torch.bfloat16):
        result, _ = whiten(z.bfloat16(), None, 8, "ns", 5, 1e-5, True)
        assert result.dtype == torch.float32
    print("PASS whitening remains float32 under autocast")

    logits = torch.randn(3, 16, 16, requires_grad=True)
    positive_loss(logits).backward()
    assert (logits.grad.diagonal(dim1=-2, dim2=-1) < 0).all()
    reference = torch.stack([F.cross_entropy(row, torch.arange(16)) for row in logits]).mean()
    torch.testing.assert_close(positive_loss(logits), reference)
    print("PASS Eq. 7 matches per-view CE and every positive gradient is negative")


def fixtures(root):
    root.mkdir(parents=True, exist_ok=True)
    model = root / "tiny"
    model.mkdir(exist_ok=True)
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + [f"word{i}" for i in range(64)]
    (model / "vocab.txt").write_text("\n".join(vocab) + "\n")
    tokenizer = BertTokenizerFast(vocab_file=str(model / "vocab.txt"))
    tokenizer.save_pretrained(model)
    torch.manual_seed(13)
    BertModel(BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2,
                         num_attention_heads=2, intermediate_size=64),
              add_pooling_layer=False).save_pretrained(model)
    wiki = root / "wiki1m_for_simcse.txt"
    sentences = [f"word{i // 64} word{i % 64} word{(i * 13) % 64}" for i in range(200)]
    assert len(set(sentences)) == 200
    wiki.write_text("\n".join(sentences) + "\n")
    return model, wiki, tokenizer, sentences


def check_train(root):
    model_path, wiki, tokenizer, sentences = fixtures(root)
    batch = tokenizer(sentences[20:36], padding=True, return_tensors="pt")
    cases = [
        ("simcse", ["--method", "simcse"]),
        ("wcse", ["--method", "wcse"]),
        ("wcse_passes", ["--method", "wcse", "--bert-passes", "m+1"]),
        ("wcse_nosgw", ["--method", "wcse_nosgw"]),
        ("wcse_orth", ["--method", "wcse", "--rotation", "orth"]),
        ("wcse_ns", ["--method", "wcse", "--whiten", "ns"]),
    ]
    for name, flags in cases:
        out = root / name
        args = parse_args(flags + ["--model", str(model_path), "--wiki-file", str(wiki),
                                  "--out", str(out), "--batch-size", "16", "--max-steps", "6",
                                  "--eval-steps", "3", "--num-groups", "8", "--skip-eval"])
        model = ContrastiveModel(BertModel.from_pretrained(model_path, add_pooling_layer=False), args)
        if name == "wcse":
            from unittest.mock import patch
            for mode in ("per_view", "shared"):
                args.perm = mode
                torch.manual_seed(100)
                with patch("wcse_train.model.sample_transform", wraps=sample_transform) as sampling:
                    views, _ = model.encode_views(batch)
                    assert sampling.call_count == (4 if mode == "per_view" else 1)
                cosine = F.cosine_similarity(views[0], views[1]).mean().item()
                assert abs(cosine - 1) < 1e-6 if mode == "shared" else cosine < 0.999
                print(f"PASS one BERT pass {mode} cosine={cosine:.6f}")
            args.perm = "per_view"

        # Fix randomness for the before/after objective so only parameters differ.
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
        repeated = []
        for _ in range(6):
            torch.manual_seed(31)
            loss, _ = model(batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            repeated.append(loss.item())
        assert torch.isfinite(torch.tensor(repeated)).all() and repeated[-1] < repeated[0], repeated
        summary = train(args)
        assert summary["best_step"] == summary["steps"] == 6 and summary["train_lines"] == 200
        assert (summary["whiten_error"] is not None) == (args.method == "wcse")
        rows = [json.loads(line) for line in (out / "train_log.jsonl").read_text().splitlines()]
        assert [r["step"] for r in rows] == list(range(1, 7))
        assert [r["step"] for r in rows if "stsb_dev" in r] == [3, 6]
        saved = BertModel.from_pretrained(out / "best", add_pooling_layer=False)
        assert saved.config.hidden_size == 32
        print(f"PASS {name} 200 lines, 6 steps, reload, repeated loss {repeated[0]:.6f} -> {repeated[-1]:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-dir", type=Path)
    options = parser.parse_args()
    torch.set_num_threads(1)
    check_math()
    with tempfile.TemporaryDirectory() as temp:
        check_train(Path(temp))
    if options.fixture_dir:
        fixtures(options.fixture_dir)
        print("PASS offline job fixtures written")
