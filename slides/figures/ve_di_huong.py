"""Xuất hai hình tối giản chứng minh hiện tượng dị hướng từ dữ liệu thật của BERT (bert-base-uncased, [CLS]).

Sản phẩm:
    slides/figures/di_huong_svd.png    : chiếu SVD 2D trên 1 000 câu Wikipedia thật
    slides/figures/di_huong_cosine.png : phân bố cosine cặp khác nghĩa vs cùng nghĩa trên STS-B dev

Chạy lại:
    python3 slides/figures/ve_di_huong.py
    python3 slides/figures/ve_di_huong.py --download
"""
import argparse
import json
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

RELEASE_URL = (
    "https://github.com/NgocNhoNguyen2605n/WhitenedCSE-CS115/"
    "releases/download/b-eval/bert_cls.tar.gz"
)
DEFAULT_DATA = Path(__file__).resolve().parents[2] / "outputs" / "b_eval" / "bert_cls"
FIG_DIR = Path(__file__).resolve().parent


def ensure_data(data_dir: Path, download: bool) -> Path:
    req = ["emb_wiki.npy", "emb_stsb_s1.npy", "emb_stsb_s2.npy", "stsb_meta.json"]
    if all((data_dir / f).exists() for f in req):
        return data_dir
    if not download:
        raise FileNotFoundError(
            f"Thiếu dữ liệu tại {data_dir}. Chạy lại với cờ --download để tải từ release `b-eval`."
        )
    data_dir.parent.mkdir(parents=True, exist_ok=True)
    tar_path = data_dir.parent / "bert_cls.tar.gz"
    print(f"Đang tải {RELEASE_URL} ...")
    urllib.request.urlretrieve(RELEASE_URL, tar_path)
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(data_dir.parent)
    tar_path.unlink(missing_ok=True)
    return data_dir


def l2_norm(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--out-dir", type=Path, default=FIG_DIR)
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()

    data_dir = ensure_data(args.data, args.download)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    wiki = np.load(data_dir / "emb_wiki.npy").astype(np.float64)
    s1 = np.load(data_dir / "emb_stsb_s1.npy").astype(np.float64)
    s2 = np.load(data_dir / "emb_stsb_s2.npy").astype(np.float64)
    meta_stsb = json.loads((data_dir / "stsb_meta.json").read_text())

    # --- 1) Chiếu SVD 2D (không trừ trung bình) trên toàn bộ 20 000 câu Wikipedia thật ---
    wn = l2_norm(wiki)
    # Hai vector kỳ dị phải hàng đầu của wn chính là 2 vector riêng lớn nhất của wn^T wn
    _, evecs = np.linalg.eigh(wn.T @ wn)
    v1, v2 = evecs[:, -1], evecs[:, -2]
    if np.mean(np.einsum("ij,j->i", wn, v1)) < 0:
        v1 = -v1

    x_all = np.einsum("ij,j->i", wn, v1)
    y_all = np.einsum("ij,j->i", wn, v2)
    ang_all = np.degrees(np.arctan2(y_all, x_all))
    frac_30 = float(np.mean(np.abs(ang_all) <= 30.0))

    # Phổ trị riêng hiệp phương sai trên 20 000 câu Wikipedia
    wc = wiki - wiki.mean(axis=0)
    cov = (wc.T @ wc) / len(wiki)
    eig = np.clip(np.linalg.eigvalsh(cov)[::-1], 0.0, None)
    p = eig / eig.sum()
    nz = p[p > 0]
    eff_rank = float(np.exp(-np.sum(nz * np.log(nz))))
    top1_ratio = float(p[0])

    # Hình 1: Hai vòng tròn xếp dọc (trên: toàn bộ 20 000 câu, dưới: mẫu 1 000 câu cho dễ nhìn)
    rng = np.random.default_rng(42)
    idx_1k = rng.choice(len(wn), size=1000, replace=False)

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(4.0, 6.8), dpi=220)
    t = np.linspace(0, 2 * np.pi, 300)

    for ax, xs, ys, s, alpha, title in [
        (ax_top, x_all, y_all, 3.0, 0.09, "Toàn bộ 20 000 câu Wikipedia"),
        (ax_bot, x_all[idx_1k], y_all[idx_1k], 10.0, 0.38, "Mẫu 1 000 câu Wikipedia"),
    ]:
        ax.plot(np.cos(t), np.sin(t), color="0.7", lw=1.2)
        ax.scatter(xs, ys, s=s, alpha=alpha, color="tab:blue", linewidths=0, rasterized=True)
        ax.scatter([0], [0], s=20, color="k")
        ax.set_aspect("equal")
        ax.set_xlim(-1.08, 1.08)
        ax.set_ylim(-1.08, 1.08)
        ax.axis("off")
        ax.set_title(title, fontsize=11, pad=4)

    fig.subplots_adjust(left=0.04, right=0.96, top=0.94, bottom=0.02, hspace=0.14)
    out_svd = args.out_dir / "di_huong_svd.png"
    fig.savefig(out_svd, dpi=220)
    plt.close(fig)

    # --- 2) Phân bố cosine trên STS-B dev ---
    scores = np.asarray(meta_stsb["score"], dtype=np.float64)
    dev = np.asarray(meta_stsb["split"]) == "dev"
    cos = np.sum(l2_norm(s1) * l2_norm(s2), axis=1)
    cos_neg = cos[dev & (scores <= 1.0)]
    cos_pos = cos[dev & (scores >= 4.0)]

    # Hình 2: Histogram cosine STS-B dev tối giản
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=220)
    bins = np.linspace(0.0, 1.0, 32)
    lbl_neg = f"Khác nghĩa (≤ 1/5, TB = {cos_neg.mean():.2f})".replace(".", ",")
    lbl_pos = f"Cùng nghĩa (≥ 4/5, TB = {cos_pos.mean():.2f})".replace(".", ",")
    ax.hist(cos_neg, bins=bins, density=True, alpha=0.55, color="tab:orange", label=lbl_neg)
    ax.hist(cos_pos, bins=bins, density=True, alpha=0.55, color="tab:blue", label=lbl_pos)
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Độ tương đồng cosine (STS-B dev)")
    ax.set_ylabel("Mật độ")
    ax.legend(loc="upper left", frameon=False, fontsize=9.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    out_cos = args.out_dir / "di_huong_cosine.png"
    fig.savefig(out_cos, dpi=220)
    plt.close(fig)

    # --- 3) In bảng kiểm chứng số liệu thật & metadata ---
    print(f"Đã lưu: {out_svd}")
    print(f"Đã lưu: {out_cos}")
    print("\n--- Số liệu kiểm chứng (bert-base-uncased, [CLS]) ---")
    print(f"  Tỉ lệ câu Wiki trong nón ±30° (20 000 câu): {frac_30 * 100:.1f}%")
    print(f"  Trị riêng đầu λ1 / Σλ:                      {top1_ratio * 100:.1f}%")
    print(f"  Hạng hiệu dụng (trên 768 chiều):            {eff_rank:.0f}")
    print(f"  STS-B dev khác nghĩa (n={len(cos_neg)}):               {cos_neg.mean():.3f}")
    print(f"  STS-B dev cùng nghĩa (n={len(cos_pos)}):               {cos_pos.mean():.3f}")

    meta_path = data_dir / "meta.json"
    senteval_path = data_dir / "senteval.json"
    if meta_path.exists():
        m = json.loads(meta_path.read_text())
        print(
            f"  Nguồn chạy: {m.get('model_id')} (rev {str(m.get('revision', ''))[:7]}), "
            f"GPU={m.get('env', {}).get('gpu')}, commit={m.get('repo_commit')}"
        )
    if senteval_path.exists():
        se = json.loads(senteval_path.read_text())
        sts = se.get("sts", {})
        print(f"  SentEval STS: STS-B = {sts.get('STSBenchmark')}, TB 7 bộ = {sts.get('avg')}")


if __name__ == "__main__":
    main()
