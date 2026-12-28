"""Minh họa trực quan lý do chọn ZCA thay cho PCA trên dữ liệu BERT thật (Wikipedia),
tối ưu cỡ chữ lớn để đọc rõ trên máy chiếu ở Slide 13:
  - Trái (2x3): Theo dõi 2 câu mốc A, B trên cùng tập kiểm tra khi W được ước lượng từ
                3 batch liên tiếp (N = 64 câu Wikipedia thật).
  - Phải (1x1): Hậu quả khi huấn luyện BERT-base thật trên 1 triệu câu Wikipedia (v14_ket_qua.json).

Sản phẩm:
    slides/figures/pca_vs_zca_on_dinh.png

Chạy lại:
    python3 -W ignore slides/figures/ve_pca_vs_zca_on_dinh.py
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = REPO_ROOT / "outputs" / "b_eval" / "bert_cls"
V14_JSON = REPO_ROOT / "experiments" / "C_huan_luyen_lai" / "v14_ket_qua.json"


def whiten_mats(x: np.ndarray, eps: float = 1e-5):
    mu = x.mean(axis=0)
    xc = x - mu
    cov = (xc.T @ xc) / len(xc)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals = np.clip(vals[order], 0.0, None) + eps
    vecs = vecs[:, order]
    inv_sqrt = vals ** -0.5
    w_pca = vecs * inv_sqrt[None, :]
    w_zca = w_pca @ vecs.T
    return mu, w_pca, w_zca


def pick_demo_channels(emb: np.ndarray):
    xc = emb - emb.mean(axis=0)
    var = np.var(xc, axis=0)
    rng = np.random.default_rng(7)
    batches = [emb[rng.choice(len(emb), size=64, replace=False)] for _ in range(3)]
    best = None
    med = np.median(var)
    cands = np.where((var > 0.7 * med) & (var < 1.3 * med))[0][:80]
    for i_idx in range(len(cands)):
        for j_idx in range(i_idx + 1, len(cands)):
            c1, c2 = int(cands[i_idx]), int(cands[j_idx])
            r = np.corrcoef(xc[:, c1], xc[:, c2])[0, 1]
            if not (0.20 <= abs(r) <= 0.45):
                continue
            angs_pca, angs_zca = [], []
            probe = np.array([[1.0, 0.4]])
            for b in batches:
                _, wp, wz = whiten_mats(b[:, [c1, c2]])
                vp = (probe @ wp)[0]
                vz = (probe @ wz)[0]
                angs_pca.append(np.degrees(np.arctan2(vp[1], vp[0])))
                angs_zca.append(np.degrees(np.arctan2(vz[1], vz[0])))

            def ang_diff(a, b):
                d = abs(a - b) % 360
                return min(d, 360 - d)

            jump_pca = min(ang_diff(angs_pca[0], angs_pca[1]), ang_diff(angs_pca[1], angs_pca[2]))
            jump_zca = max(ang_diff(angs_zca[0], angs_zca[1]), ang_diff(angs_zca[1], angs_zca[2]))
            score = jump_pca - 2.0 * jump_zca
            if best is None or score > best[0]:
                best = (score, (c1, c2), r)
    _, ch, r = best
    return ch, r, batches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--v14", type=Path, default=V14_JSON)
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("pca_vs_zca_on_dinh.png"))
    args = ap.parse_args()

    emb = np.load(args.data / "emb_wiki.npy").astype(np.float64)
    v14 = json.loads(args.v14.read_text(encoding="utf-8"))["runs"]
    sts_zca = float(v14["zca_s1"]["avg"])
    sts_grp = float(v14["group_s1"]["avg"])

    ch, r_ch, batches = pick_demo_channels(emb)
    rng_test = np.random.default_rng(42)
    idx_test_2d = rng_test.choice(len(emb), size=350, replace=False)
    x_test_2d = emb[idx_test_2d][:, list(ch)]

    mu0, _, wz0 = whiten_mats(batches[0][:, list(ch)])
    z0 = (x_test_2d - mu0) @ wz0
    q1 = (z0[:, 0] > 0.3) & (z0[:, 1] > 0.3) & (np.linalg.norm(z0, axis=1) < 2.6)
    cand = np.where(q1)[0]
    ang0 = np.arctan2(z0[cand, 1], z0[cand, 0])
    idx_a = int(cand[np.argmax((ang0 < 0.65) * np.linalg.norm(z0[cand], axis=1))])
    idx_b = int(cand[np.argmax((ang0 > 0.95) * np.linalg.norm(z0[cand], axis=1))])

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 12.0})
    fig = plt.figure(figsize=(12.2, 4.45), dpi=260)
    fig.patch.set_facecolor("white")

    gs = GridSpec(2, 4, figure=fig, width_ratios=[1, 1, 1, 1.78], wspace=0.22, hspace=0.18)
    lim = 3.25

    for row, mode in enumerate(["PCA", "ZCA"]):
        for col_i in range(3):
            ax = fig.add_subplot(gs[row, col_i])
            mu_b, wp_b, wz_b = whiten_mats(batches[col_i][:, list(ch)])
            pts = (x_test_2d - mu_b) @ (wp_b if mode == "PCA" else wz_b)

            ax.axhline(0, color="0.84", lw=0.9, zorder=0)
            ax.axvline(0, color="0.84", lw=0.9, zorder=0)
            ax.scatter(pts[:, 0], pts[:, 1], s=10, alpha=0.35, color="tab:blue", linewidths=0, zorder=2)

            for idx_pt, col_pt, lbl in [(idx_a, "#C62828", "A"), (idx_b, "#2E7D32", "B")]:
                px, py = pts[idx_pt, 0], pts[idx_pt, 1]
                ax.annotate(
                    "", xy=(px, py), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.26", color=col_pt, lw=2.0),
                    zorder=4,
                )
                ax.scatter([px], [py], s=48, color=col_pt, edgecolor="white", lw=0.8, zorder=5)
                norm = max(np.hypot(px, py), 1e-6)
                ox, oy = px + 0.17 * lim * (px / norm), py + 0.17 * lim * (py / norm)
                ax.text(ox, oy, lbl, color=col_pt, fontsize=12.5, fontweight="bold",
                        ha="center", va="center", zorder=6)

            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#C62828" if mode == "PCA" else "#2E7D32")
                sp.set_linewidth(1.3)
            if row == 0:
                ax.set_title(f"Batch {col_i + 1}", fontsize=13.0, fontweight="bold", pad=6)
            if col_i == 0:
                ax.set_ylabel(
                    "PCA" if mode == "PCA" else "ZCA",
                    fontsize=13.5,
                    fontweight="bold",
                    color="#B71C1C" if mode == "PCA" else "#1B5E20",
                    labelpad=8,
                )

    # --- PHẦN 2: Kết quả huấn luyện thật BERT-base trên 1M câu Wikipedia ---
    ax_r = fig.add_subplot(gs[:, 3])
    xs = np.array([0, 1, 2])
    w = 0.56

    fail_bar = Rectangle(
        (xs[0] - w / 2, 0), w, 2.5,
        facecolor="#FFCDD2", edgecolor="#C62828", lw=1.4, zorder=3,
    )
    ax_r.add_patch(fail_bar)
    ax_r.text(
        xs[0], 9.0, "✕\nKhông hội tụ\nVỡ loss (NaN)\nbước 64",
        ha="center", va="bottom", fontsize=10.8, fontweight="bold", color="#B71C1C",
        linespacing=1.25,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFEBEE", edgecolor="#E57373", lw=1.1),
    )

    bars = ax_r.bar(
        [xs[1], xs[2]], [sts_zca, sts_grp], width=w,
        color=["#1976D2", "#2E7D32"], alpha=0.90, edgecolor="none", zorder=3,
    )
    for bar, val, col_txt, sub in [
        (bars[0], sts_zca, "#0D47A1", "Hội tụ"),
        (bars[1], sts_grp, "#1B5E20", "+2,48"),
    ]:
        val_str = f"{val:.2f}".replace(".", ",")
        ax_r.text(
            bar.get_x() + bar.get_width() / 2, val + 2.0, val_str,
            ha="center", va="bottom", fontsize=13.8, fontweight="bold", color=col_txt,
        )
        ax_r.text(
            bar.get_x() + bar.get_width() / 2, val - 11.0, sub,
            ha="center", va="center", fontsize=11.0, color="white", fontweight="bold",
        )

    ax_r.set_xticks(xs)
    ax_r.set_xticklabels(
        ["PCA\n(g=768)", "ZCA\n(g=768)", "Group-ZCA\n(g=6)"],
        fontsize=11.5, fontweight="bold",
    )
    ax_r.set_xlim(-0.62, 2.58)
    ax_r.set_ylim(0, 94)
    ax_r.set_ylabel("STS trung bình 7 bộ", fontsize=12.2, fontweight="bold")
    ax_r.tick_params(axis="y", labelsize=11.2)
    ax_r.set_title("Huấn luyện BERT (1M Wiki)", fontsize=13.2, fontweight="bold", pad=8)
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(False)
    ax_r.grid(axis="y", ls="--", alpha=0.35, zorder=0)

    fig.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.14)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=260, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    print(f"Đã lưu: {args.out}")
    print(f"Cặp kênh 2D: {ch} (r = {r_ch:.3f}) | ZCA={sts_zca:.2f}, Group-ZCA={sts_grp:.2f}")


if __name__ == "__main__":
    main()
