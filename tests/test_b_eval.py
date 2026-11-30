"""Test CPU cho giai đoạn B (không cần pytest): python tests/test_b_eval.py

Cần torch, transformers, numpy, scipy, sklearn; SentEval của SimCSE ở SENTEVAL_DIR (mặc định clone vào thư mục tạm).
Dùng BERT ngẫu nhiên siêu nhỏ (tests/make_tiny_model.py) và dữ liệu SentEval giả đúng định dạng.
"""
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import make_tiny_model  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="wcse_test_"))
W = make_tiny_model.WORDS


def sent(rng, n=6):
    return " ".join(rng.choice(W) for _ in range(n))


def make_fixtures(base):
    rng = random.Random(0)
    ds = base / "downstream"
    sts = ds / "STS" / "STSBenchmark"
    sts.mkdir(parents=True)
    for sp, n in (("train", 30), ("dev", 30), ("test", 30)):
        with open(sts / f"sts-{sp}.csv", "w") as f:
            for i in range(n):
                f.write(f"main-captions\tMSRvid\t2012test\t{i:04d}\t{rng.uniform(0, 5):.3f}\t{sent(rng)}\t{sent(rng)}\n")
    mr = ds / "MR"
    mr.mkdir(parents=True)
    for name in ("rt-polarity.pos", "rt-polarity.neg"):
        (mr / name).write_text("\n".join(sent(rng, 8) for _ in range(40)) + "\n")
    wiki = base / "wiki.txt"
    wiki.write_text("\n".join(sent(rng, 7) for _ in range(300)) + "\n\n")
    return wiki


def senteval_dir():
    d = os.environ.get("SENTEVAL_DIR")
    if d:
        return d
    from wcse_eval.run_senteval import SIMCSE_COMMIT
    dst = TMP / "SimCSE"
    subprocess.run(["git", "clone", "-q", "https://github.com/princeton-nlp/SimCSE.git", str(dst)], check=True)
    subprocess.run(["git", "-C", str(dst), "checkout", "-q", SIMCSE_COMMIT], check=True)
    return str(dst / "SentEval")


def test_pooling_and_whitening(model_dir):
    import torch
    from wcse_eval.encoder import Encoder, pool

    class O:  # đầu ra giả
        pass
    o = O()
    h1 = torch.tensor([[[1., 0.], [3., 0.], [100., 100.]]])
    hl = torch.tensor([[[3., 2.], [5., 2.], [100., 100.]]])
    o.hidden_states = (None, h1, hl)
    o.last_hidden_state = hl
    o.pooler_output = torch.tensor([[7., 7.]])
    m = torch.tensor([[1, 1, 0]])
    assert torch.allclose(pool(o, m, "avg_first_last"), torch.tensor([[3., 1.]])), "avg_first_last sai"
    assert torch.allclose(pool(o, m, "cls_before_pooler"), torch.tensor([[3., 2.]]))
    assert torch.allclose(pool(o, m, "cls"), torch.tensor([[7., 7.]]))
    os.environ["WCSE_MODEL_OVERRIDE"] = str(model_dir)
    enc = Encoder("bert-base-uncased", "avg_first_last", device="cpu", batch_size=16)
    rng = random.Random(1)
    fit = [sent(rng, rng.randint(3, 9)) for _ in range(200)]
    enc.fit_whitening(fit)
    X = enc.encode(fit).astype(np.float64)
    C = np.cov(X.T, bias=True)
    assert np.allclose(C, np.eye(C.shape[0]), atol=1e-3), f"làm trắng chưa đạt Cov=I: {np.abs(C - np.eye(len(C))).max()}"
    assert np.allclose(X.mean(0), 0, atol=1e-4)
    print("  1-2. pooling + làm trắng: OK")


def test_pooler_from_mlp(model_dir):
    """Checkpoint kiểu BertForCL (khoá bert.* + mlp.dense.*, không pooler) → pooler = mlp.dense."""
    import shutil
    import torch
    from safetensors.torch import load_file
    from wcse_eval.encoder import Encoder
    cl = TMP / "tiny_cl"
    shutil.copytree(model_dir, cl)
    sd = load_file(str(cl / "model.safetensors"))
    (cl / "model.safetensors").unlink()
    raw = {"bert." + k: v for k, v in sd.items() if not k.startswith("pooler")}
    g = torch.Generator().manual_seed(5)
    raw["mlp.dense.weight"] = torch.randn(32, 32, generator=g)
    raw["mlp.dense.bias"] = torch.randn(32, generator=g)
    torch.save(raw, cl / "pytorch_model.bin")
    old = os.environ["WCSE_MODEL_OVERRIDE"]
    os.environ["WCSE_MODEL_OVERRIDE"] = str(cl)
    try:
        enc = Encoder("x", "cls", device="cpu", pooler_from_mlp=True, tokenizer_id="x")
        assert torch.equal(enc.model.pooler.dense.weight, raw["mlp.dense.weight"])
        assert torch.equal(enc.model.embeddings.word_embeddings.weight, raw["bert.embeddings.word_embeddings.weight"]), \
            "trọng số encoder không được nạp từ khoá bert.*"
        assert "mlp.dense.weight" in enc.raw_keys and enc.pooler_source.startswith("mlp.dense")
        assert enc.encode(["a man is playing"]).shape == (1, 32)
    finally:
        os.environ["WCSE_MODEL_OVERRIDE"] = old
    print("  8. pooler lấy từ mlp.dense (checkpoint BertForCL): OK")


def test_queues():
    from wcse_eval.variants import ORDER, split_queues
    q = split_queues(ORDER, 2)
    assert q == [ORDER[0::2], ORDER[1::2]]
    flat = q[0] + q[1]
    assert sorted(flat) == sorted(ORDER) and len(set(flat)) == 6
    names = {f"{v}{s}.tar.gz" for v in ORDER for s in ("", "-smoke")}
    assert len(names) == 12
    print("  4-5. hàng đợi + tên tar: OK")


def test_run_variant(model_dir, se_dir, task_path, wiki):
    from wcse_eval import run_variant
    outs = {}
    for v in ("bert_whiten", "simcse", "wcse_cls"):
        out = TMP / "out" / v
        # wcse_cls cần checkpoint kiểu BertForCL (có mlp.dense) do test_pooler_from_mlp tạo
        os.environ["WCSE_MODEL_OVERRIDE"] = str(TMP / "tiny_cl") if v == "wcse_cls" else str(model_dir)
        rc = run_variant.main(["--variant", v, "--out", str(out), "--senteval-dir", se_dir, "--task-path", str(task_path),
                               "--wiki-file", str(wiki), "--fast", "--skip-mteb", "--sts-tasks", "STSBenchmark",
                               "--transfer-tasks", "MR", "--wiki-n", "120"])
        assert rc == 0
        se = json.loads((out / "senteval.json").read_text())
        assert set(se["sts"]) == {"STSBenchmark", "avg"} and set(se["transfer"]) == {"MR", "avg"}, se
        assert all(np.isfinite(x) for x in se["sts"].values()) and 0 <= se["transfer"]["MR"] <= 100
        meta = json.loads((out / "meta.json").read_text())
        assert meta["variant"] == v and meta["revision"] in ("local-override", "00fc045d0853c775627a15303c3889b37afbd8d7")
        ew = np.load(out / "emb_wiki.npy")
        assert ew.shape == (120, 32) and ew.dtype == np.float16 and np.isfinite(ew).all()
        n = json.loads((out / "stsb_meta.json").read_text())["n"]
        assert n == 60 and np.load(out / "emb_stsb_s1.npy").shape == (60, 32) == np.load(out / "emb_stsb_s2.npy").shape
        assert (out / "emb_wiki_cls_raw.npy").exists() == (v in ("bert_whiten", "wcse_cls"))
        assert (out / "whitening.npz").exists() == (v == "bert_whiten")
        idx = np.load(out / "wiki_idx.npy")
        assert len(set(idx.tolist())) == 120 and np.all(np.diff(idx) > 0)
        outs[v] = idx
    os.environ["WCSE_MODEL_OVERRIDE"] = str(model_dir)
    assert np.array_equal(outs["bert_whiten"], outs["simcse"]) and np.array_equal(outs["simcse"], outs["wcse_cls"]), "hai biến thể phải dùng cùng tập câu wiki"
    print("  3. run_variant end-to-end (SentEval STS-B + MR, embedding, meta): OK")
    return TMP / "out"


def test_analyze(out_root):
    sys.path.insert(0, str(ROOT / "experiments" / "B_mo_hinh_co_san"))
    import analyze
    res = analyze.main([str(out_root), "--out", str(TMP / "ana")])
    for v in ("bert_whiten", "simcse"):
        h = res[v]["hinh_hoc"]
        assert all(np.isfinite(x) for x in h.values()), h
        lk = res[v]["lam_trang_khoi"]
        assert "g768_khong_hoan_vi" not in lk  # d=32: chỉ g chia hết 32
        assert lk["g2_khong_hoan_vi"] >= 0
    # sai số làm trắng toàn khối (g = d) phải ≈ 0
    rng = np.random.default_rng(0)
    X = rng.standard_normal((2000, 24)) @ rng.standard_normal((24, 24))
    C = analyze.cov(X)
    assert analyze.block_err(C, 24) < 1e-4
    assert (TMP / "ana" / "figures" / "B_pho_tri_rieng.png").exists()
    print("  6. analyze.py: OK")


def test_mteb_wrapper(model_dir):
    try:
        from wcse_eval.run_mteb import make_wrapper
    except Exception as e:  # noqa: BLE001
        print(f"  7. MTEB: bỏ qua (thiếu mteb: {type(e).__name__})")
        return
    from wcse_eval.encoder import Encoder
    enc = Encoder("x", "cls_before_pooler", device="cpu")
    w = make_wrapper(enc, "simcse")
    batches = [{"text": ["a man is playing", "the dog runs"]}, {"text": ["good movie"]}]
    e = w.encode(batches)
    assert e.shape == (3, 32)
    try:
        import mteb
        from mteb.mocks.mock_tasks import MockClassificationTask, MockRetrievalTask, MockSTSTask
        from wcse_eval.run_mteb import run
        sc = run(enc, "simcse", TMP / "mteb_out", task_objects=[MockSTSTask(), MockClassificationTask(), MockRetrievalTask()])
        assert len(sc) == 4 and all(np.isfinite(v) for v in sc.values()), sc
        print(f"  7. MTEB wrapper + 3 tác vụ giả ({mteb.__version__}): OK {sc}")
    except ImportError as e:
        print(f"  7. MTEB wrapper encode: OK (bỏ qua tác vụ giả: {e})")


def test_senteval_pytorch_path(model_dir, se_dir, task_path):
    """Chạy đúng cấu hình test của job (usepytorch=True, adam, kfold 10) — nhánh trên GPU.
    Trên Mac không có CUDA nên tạm biến .cuda() thành không làm gì; mục tiêu là bắt lỗi API (vd inspect.getargspec)."""
    import torch
    from wcse_eval import run_senteval
    from wcse_eval.encoder import Encoder
    saved = (torch.nn.Module.cuda, torch.Tensor.cuda, torch.Tensor.to)
    torch.nn.Module.cuda = lambda self, *a, **k: self
    torch.Tensor.cuda = lambda self, *a, **k: self
    orig_to = torch.Tensor.to

    def to_cpu(self, *a, **k):
        a = tuple(torch.device("cpu") if (isinstance(x, torch.device) and x.type == "cuda") or x == "cuda" else x
                  for x in a)
        if "device" in k:
            k["device"] = "cpu"
        return orig_to(self, *a, **k)
    torch.Tensor.to = to_cpu
    try:
        os.environ["WCSE_MODEL_OVERRIDE"] = str(model_dir)
        enc = Encoder("x", "cls_before_pooler", device="cpu")
        r = run_senteval.run(enc, se_dir, str(task_path), ["STSBenchmark"], ["MR"], fast=False)
        assert 0 <= r["transfer"]["MR"] <= 100 and np.isfinite(r["sts"]["STSBenchmark"]), r
    finally:
        torch.nn.Module.cuda, torch.Tensor.cuda, torch.Tensor.to = saved
    print(f"  9. SentEval nhánh PyTorch (usepytorch=True, kfold=10, adam): OK {r}")


def main():
    model_dir = make_tiny_model.make(TMP / "tiny")
    os.environ["WCSE_MODEL_OVERRIDE"] = str(model_dir)
    base = TMP / "data"
    wiki = make_fixtures(base)
    se_dir = senteval_dir()
    test_pooling_and_whitening(model_dir)
    test_pooler_from_mlp(model_dir)
    test_queues()
    test_senteval_pytorch_path(model_dir, se_dir, base)
    out_root = test_run_variant(model_dir, se_dir, base, wiki)
    test_analyze(out_root)
    test_mteb_wrapper(model_dir)
    print("ALL OK")


if __name__ == "__main__":
    main()
