"""Vẽ hình demo trực quan trên dữ liệu STS-B test thật:
  - Trái: Chiếu 2D (PCA) của không gian embedding WhitenedCSE trên STS-B test, tô nổi bật
          2 cặp câu thật: cặp đồng nghĩa nằm sát rạt nhau (xanh lá) và cặp khác nghĩa nằm xa nhau (đỏ).
  - Phải: So sánh độ tương đồng cosine thật giữa BERT [CLS] và WhitenedCSE cho đúng 2 cặp câu đó.

Sản phẩm:
    slides/figures/demo_cap_cau_stsb.png

Chạy lại:
    python3 -W ignore slides/figures/ve_demo_cap_cau.py
"""
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "outputs" / "b_eval"
OUT_PATH = Path(__file__).with_name("demo_cap_cau_stsb.png")

# Hai cặp câu thật trong STS-B test (đã kiểm khớp 1-1 với stsb_meta.json và stsbenchmark.tsv.gz):
#   idx 2220 (score = 5.0/5): "I think it's fine to ask this question." <-> "I think it is okay to ask the question."
#   idx 1731 (score = 0.0/5): "A woman is cutting an onion."            <-> "A horse is standing."
POS_IDX = 2220
NEG_IDX = 1731


def cosine(u: np.ndarray, v: np.ndarray) -> float:
    return float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))


def main():
    meta = json.loads((DATA_ROOT / "wcse_cbp" / "stsb_meta.json").read_text(encoding="utf-8"))
    splits = np.asarray(meta["split"])
    test_indices = np.where(splits == "test")[0]

    s1_w = np.load(DATA_ROOT / "wcse_cbp" / "emb_stsb_s1.npy").astype(np.float64)
    s2_w = np.load(DATA_ROOT / "wcse_cbp" / "emb_stsb_s2.npy").astype(np.float64)
    s1_b = np.load(DATA_ROOT / "bert_cls" / "emb_stsb_s1.npy").astype(np.float64)
    s2_b = np.load(DATA_ROOT / "bert_cls" / "emb_stsb_s2.npy").astype(np.float64)

    cos_pos_w = cosine(s1_w[POS_IDX], s2_w[POS_IDX])
    cos_neg_w = cosine(s1_w[NEG_IDX], s2_w[NEG_IDX])
    cos_pos_b = cosine(s1_b[POS_IDX], s2_b[POS_IDX])
    cos_neg_b = cosine(s1_b[NEG_IDX], s2_b[NEG_IDX])

    all_test = np.vstack([s1_w[test_indices], s2_w[test_indices]])
    all_test = all_test / np.clip(np.linalg.norm(all_test, axis=1, keepdims=True), 1e-12, None)
    mu = all_test.mean(axis=0)
    xc = all_test - mu
    _, evecs = np.linalg.eigh((xc.T @ xc) / len(xc))
    v1, v2 = evecs[:, -1], evecs[:, -2]

    def proj(vec: np.ndarray):
        u = vec / np.linalg.norm(vec)
        uc = u - mu
        return float(np.dot(uc, v1)), float(np.dot(uc, v2))

    rng = np.random.default_rng(42)
    bg_idx = rng.choice(len(xc), size=450, replace=False)
    bg_x = np.einsum("ij,j->i", xc[bg_idx], v1)
    bg_y = np.einsum("ij,j->i", xc[bg_idx], v2)

    p1, p2 = proj(s1_w[POS_IDX]), proj(s2_w[POS_IDX])
    n1, n2 = proj(s1_w[NEG_IDX]), proj(s2_w[NEG_IDX])

    if n1[0] > n2[0]:
        bg_x, p1, p2, n1, n2 = -bg_x, (-p1[0], p1[1]), (-p2[0], p2[1]), (-n1[0], n1[1]), (-n2[0], n2[1])
    # Đưa cặp A1-A2 lên phần trên khung để thoáng đẹp
    if p1[1] < 0:
        bg_y, p1, p2, n1, n2 = -bg_y, (p1[0], -p1[1]), (p2[0], -p2[1]), (n1[0], -n1[1]), (n2[0], -n2[1])

    plt.rcParams.update({"font.family": "sans-serif"})
    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(11.6, 4.35), dpi=250,
        gridspec_kw={"width_ratios": [1.22, 1.0], "wspace": 0.28},
    )
    fig.patch.set_facecolor("white")

    # --- KHUNG TRÁI: Chiếu 2D embedding thật trên STS-B test ---
    ax_l.scatter(bg_x, bg_y, s=16, alpha=0.22, color="#78909C", linewidths=0, zorder=1)

    c_pos = "#1B5E20"
    ax_l.plot([p1[0], p2[0]], [p1[1], p2[1]], color=c_pos, lw=3.0, zorder=4)
    ax_l.scatter([p1[0], p2[0]], [p1[1], p2[1]], s=105, color="#2E7D32", edgecolor="white", lw=1.2, zorder=5)
    ax_l.annotate("A1", p1, xytext=(-26, 8), textcoords="offset points",
                  fontsize=12.0, fontweight="bold", color=c_pos,
                  arrowprops=dict(arrowstyle="-", color=c_pos, lw=1.0))
    ax_l.annotate("A2", p2, xytext=(14, -14), textcoords="offset points",
                  fontsize=12.0, fontweight="bold", color=c_pos,
                  arrowprops=dict(arrowstyle="-", color=c_pos, lw=1.0))
    ax_l.text(
        (p1[0] + p2[0]) / 2 + 0.04, (p1[1] + p2[1]) / 2 + 0.055,
        f"Gần nhau: cos = {cos_pos_w:.2f}".replace(".", ","),
        ha="left", va="bottom", fontsize=9.8, fontweight="bold", color=c_pos,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#E8F5E9", edgecolor="#81C784", lw=0.9),
    )

    c_neg = "#B71C1C"
    ax_l.plot([n1[0], n2[0]], [n1[1], n2[1]], color=c_neg, lw=2.6, ls="--", zorder=4)
    ax_l.scatter([n1[0], n2[0]], [n1[1], n2[1]], s=105, color="#C62828", edgecolor="white", lw=1.2, zorder=5)
    ax_l.annotate("B1", n1, xytext=(-28, 6), textcoords="offset points",
                  fontsize=12.0, fontweight="bold", color=c_neg,
                  arrowprops=dict(arrowstyle="-", color=c_neg, lw=1.0))
    ax_l.annotate("B2", n2, xytext=(12, -10), textcoords="offset points",
                  fontsize=12.0, fontweight="bold", color=c_neg,
                  arrowprops=dict(arrowstyle="-", color=c_neg, lw=1.0))
    ax_l.text(
        (n1[0] + n2[0]) / 2 - 0.02, (n1[1] + n2[1]) / 2 - 0.02,
        f"Xa nhau\ncos = {cos_neg_w:.2f}".replace(".", ","),
        ha="right", va="center", fontsize=9.8, fontweight="bold", color=c_neg,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFEBEE", edgecolor="#E57373", lw=0.9),
    )

    dist_pos = float(np.hypot(p1[0] - p2[0], p1[1] - p2[1]))
    dist_neg = float(np.hypot(n1[0] - n2[0], n1[1] - n2[1]))

    lim = max(np.percentile(np.abs(np.concatenate([bg_x, bg_y])), 99.0),
              max(abs(p1[0]), abs(p2[0]), abs(n1[0]), abs(n2[0]),
                  abs(p1[1]), abs(p2[1]), abs(n1[1]), abs(n2[1]))) * 1.24
    ax_l.set_xlim(-lim, lim)
    ax_l.set_ylim(-lim, lim)
    ax_l.set_aspect("equal", adjustable="box")
    ax_l.set_xticks([])
    ax_l.set_yticks([])
    ax_l.set_title("Vị trí 2 cặp câu trên không gian WhitenedCSE", fontsize=12.0, fontweight="bold", pad=8)
    for sp in ax_l.spines.values():
        sp.set_color("0.45")
        sp.set_linewidth(0.95)

    # --- KHUNG PHẢI: So sánh Cosine thật BERT gốc vs WhitenedCSE ---
    x = np.array([0, 1])
    w = 0.34
    b_pos = ax_r.bar(x - w / 2, [cos_pos_b, cos_pos_w], width=w, color="#2E7D32", alpha=0.88,
                     label="Cùng nghĩa A1–A2 · điểm 5/5")
    b_neg = ax_r.bar(x + w / 2, [cos_neg_b, cos_neg_w], width=w, color="#C62828", alpha=0.85,
                     label="Khác nghĩa B1–B2 · điểm 0/5")

    for bars, col in [(b_pos, "#1B5E20"), (b_neg, "#B71C1C")]:
        for bar in bars:
            v = bar.get_height()
            ax_r.text(bar.get_x() + bar.get_width() / 2, v + 0.025,
                      f"{v:.2f}".replace(".", ","),
                      ha="center", va="bottom", fontsize=11.8, fontweight="bold", color=col)

    ax_r.set_xticks(x)
    ax_r.set_xticklabels(["BERT [CLS]", "WhitenedCSE"], fontsize=12.0, fontweight="bold")
    ax_r.set_ylim(0, 1.32)
    ax_r.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_r.set_ylabel("Độ tương đồng Cosine", fontsize=11.8, fontweight="bold")
    ax_r.tick_params(axis="y", labelsize=10.5)
    ax_r.set_title("Độ tương đồng Cosine giữa 2 cặp câu", fontsize=12.0, fontweight="bold", pad=8)
    ax_r.legend(loc="upper center", frameon=True, facecolor="white", framealpha=0.95,
                edgecolor="0.85", fontsize=9.8, ncol=1)
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(False)
    ax_r.grid(axis="y", ls="--", alpha=0.35, zorder=0)

    fig.tight_layout(pad=0.35)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=250, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)

    print(f"Đã lưu: {OUT_PATH}")
    print(f"POS ({POS_IDX}): wcse={cos_pos_w:.3f}, bert={cos_pos_b:.3f}, 2D dist={dist_pos:.3f}")
    print(f"NEG ({NEG_IDX}): wcse={cos_neg_w:.3f}, bert={cos_neg_b:.3f}, 2D dist={dist_neg:.3f} (ratio={dist_neg/dist_pos:.1f}x)")


if __name__ == "__main__":
    main()
