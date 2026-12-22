"""Vẽ 3 hình so sánh phân bố vector câu từ dữ liệu chạy thật (release `b-eval`):
    1) BERT gốc (bert_cls)
    2) Học tương phản (simcse)
    3) Làm trắng (bert_whiten)

Sản phẩm:
    slides/figures/so_sanh_3_huong.png

Chạy lại:
    python3 slides/figures/ve_so_sanh_3_huong.py
    python3 slides/figures/ve_so_sanh_3_huong.py --download
"""
import argparse
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

RELEASE_BASE = (
    "https://github.com/NgocNhoNguyen2605n/WhitenedCSE-CS115/"
    "releases/download/b-eval"
)
DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "outputs" / "b_eval"
VARIANTS = [
    ("bert_cls", "BERT gốc"),
    ("simcse", "Học tương phản (SimCSE)"),
    ("bert_whiten", "Làm trắng (BERT-whitening)"),
]


def ensure_variant(root: Path, variant: str, download: bool) -> Path:
    emb_path = root / variant / "emb_wiki.npy"
    if emb_path.exists():
        return emb_path
    if not download:
        raise FileNotFoundError(
            f"Thiếu {emb_path}. Chạy thêm cờ --download để tự tải từ release `b-eval`."
        )
    root.mkdir(parents=True, exist_ok=True)
    tar_path = root / f"{variant}.tar.gz"
    url = f"{RELEASE_BASE}/{variant}.tar.gz"
    print(f"Đang tải {url} ...")
    urllib.request.urlretrieve(url, tar_path)
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(root)
    tar_path.unlink(missing_ok=True)
    return emb_path


def l2_norm(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def project_s2(emb: np.ndarray, idx: np.ndarray):
    """Chiếu SVD 3D (chưa trừ trung bình) xuống mặt cầu đơn vị S^2."""
    wn = l2_norm(emb)
    _, evecs = np.linalg.eigh(wn.T @ wn)
    basis = evecs[:, -3:][:, ::-1]  # 3 vector kỳ dị phải lớn nhất
    # Định hướng trục 1 dương theo hướng trung bình để góc nhìn thống nhất giữa 3 hình
    if float(np.mean(np.einsum("ij,j->i", wn, basis[:, 0]))) < 0:
        basis[:, 0] = -basis[:, 0]
    p3 = wn[idx] @ basis
    p3 = l2_norm(p3)
    return p3, wn


def mean_random_cosine(wn: np.ndarray, rng: np.random.Generator, n_pairs: int = 50000) -> float:
    i = rng.integers(0, len(wn), size=n_pairs)
    j = rng.integers(0, len(wn), size=n_pairs)
    m = i != j
    return float(np.mean(np.sum(wn[i[m]] * wn[j[m]], axis=1)))


def draw_clean_sphere(ax):
    """Vẽ khung mặt cầu đơn vị tối giản, không hộp trục."""
    u = np.linspace(0, 2 * np.pi, 36)
    v = np.linspace(0, np.pi, 18)
    xs = np.outer(np.cos(u), np.sin(v))
    ys = np.outer(np.sin(u), np.sin(v))
    zs = np.outer(np.ones_like(u), np.cos(v))
    ax.plot_wireframe(xs, ys, zs, color="0.78", lw=0.45, alpha=0.45, rstride=2, cstride=3)
    ax.set_xlim(-1.02, 1.02)
    ax.set_ylim(-1.02, 1.02)
    ax.set_zlim(-1.02, 1.02)
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()
    ax.view_init(elev=16, azim=35)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("so_sanh_3_huong.png"))
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()

    rng = np.random.default_rng(42)
    idx_plot = rng.choice(20000, size=600, replace=False)

    fig = plt.figure(figsize=(10.2, 3.15), dpi=220)
    fig.patch.set_facecolor("white")

    stats = []
    for k, (variant, label) in enumerate(VARIANTS, start=1):
        emb_path = ensure_variant(args.root, variant, args.download)
        emb = np.load(emb_path).astype(np.float64)
        p3, wn = project_s2(emb, idx_plot)
        cos_tb = mean_random_cosine(wn, rng)
        stats.append((variant, label, cos_tb))

        ax = fig.add_subplot(1, 3, k, projection="3d")
        draw_clean_sphere(ax)
        ax.scatter(p3[:, 0], p3[:, 1], p3[:, 2],
                   s=9, alpha=0.55, color="tab:blue", linewidths=0, depthshade=True)

        cos_str = f"{cos_tb:.2f}".replace(".", ",")
        ax.set_title(f"{label}\n(cosine TB = {cos_str})", fontsize=10.8, y=0.96)

    fig.subplots_adjust(left=0.0, right=1.0, top=0.92, bottom=-0.04, wspace=-0.08)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=220, facecolor="white")
    plt.close(fig)

    print(f"Đã lưu: {args.out}")
    print("\n--- Số liệu kiểm chứng (20 000 câu Wikipedia, release b-eval) ---")
    for variant, label, cos_tb in stats:
        print(f"  {variant:12s} | {label:28s} | cosine TB = {cos_tb:.3f}")


if __name__ == "__main__":
    main()
