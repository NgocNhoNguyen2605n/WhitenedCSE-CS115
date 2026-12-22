"""Vẽ biểu đồ 2 khung chứng minh thực nghiệm 2 nguyên nhân dị hướng từ layer_anisotropy.json.

  (a) Trái: Lệch mục tiêu huấn luyện — đổi hàm loss (MLM -> InfoNCE) trên cùng BERT-base ([CLS] tầng cuối)
  (b) Phải: Hiệu ứng tầng sâu — cosine trung bình giữa 2 token ngẫu nhiên qua từng tầng 0 -> 12 của BERT-base
"""
import json
from pathlib import Path
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "experiments" / "B_mo_hinh_co_san" / "layer_anisotropy.json"
OUT_PATH = ROOT / "slides" / "figures" / "H1_nguyen_nhan_di_huong.png"


def main():
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    bert_tok = data["models"]["bert_base"]["token"]
    bert_cls12 = data["models"]["bert_base"]["cls"][-1]["cosine_mean"]
    simcse_cls12 = data["models"]["simcse"]["cls"][-1]["cosine_mean"]

    layers_all = [r["layer"] for r in bert_tok]
    tok_cos = [r["cosine_mean"] for r in bert_tok]

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.35), dpi=300,
                                   gridspec_kw={"width_ratios": [1.0, 1.25]})
    fig.patch.set_facecolor("white")

    c_bert = "#C0392B"
    c_simcse = "#2471A3"

    # --- (a) Trái: Đổi hàm loss trên cùng kiến trúc BERT-base (tầng cuối [CLS]) ---
    labels = ["BERT-base\n(loss MLM)\nSTS: 31,39", "SimCSE\n(loss InfoNCE)\nSTS: 76,25"]
    vals = [bert_cls12, simcse_cls12]
    bars = ax1.bar([0, 1], vals, width=0.48, color=[c_bert, c_simcse], alpha=0.88, edgecolor="none")
    ax1.set_title("(a) Đổi hàm loss (cùng BERT-base, tầng cuối [CLS])", fontsize=10.3, fontweight="bold", pad=10)
    ax1.set_ylabel("Cosine trung bình ↓")
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(labels, fontsize=9.4)
    ax1.set_xlim(-0.55, 1.55)
    ax1.set_ylim(0.0, 0.96)
    ax1.grid(axis="y", ls="--", alpha=0.35)
    ax1.set_axisbelow(True)

    for b, v, col in zip(bars, vals, [c_bert, c_simcse]):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.025,
                 f"{v:.3f}".replace(".", ","), ha="center", va="bottom",
                 fontsize=10.5, fontweight="bold", color=col)

    # Chú thích mức giảm gọn gàng phía trên cột SimCSE, tuyệt đối không đè chữ
    diff = simcse_cls12 - bert_cls12
    ax1.annotate(
        f"Giảm {abs(diff):.3f} (−57%)".replace(".", ","),
        xy=(1.0, simcse_cls12 + 0.11),
        xytext=(0.58, 0.84),
        ha="center", va="center", fontsize=9.2, fontweight="bold", color="#222222",
        arrowprops=dict(arrowstyle="->", color="#444444", lw=1.1, connectionstyle="arc3,rad=-0.18"),
    )

    # --- (b) Phải: Hiệu ứng tầng sâu (BERT-base, cosine giữa 2 token ngẫu nhiên L0 -> L12) ---
    ax2.plot(layers_all, tok_cos, marker="o", ms=5.2, lw=2.1, color=c_bert)
    ax2.fill_between(layers_all, 0.12, tok_cos, color=c_bert, alpha=0.07)
    ax2.set_title("(b) Hiệu ứng tầng sâu (BERT-base, 2 token ngẫu nhiên)", fontsize=10.3, fontweight="bold", pad=10)
    ax2.set_xlabel("Tầng Transformer (0 = nhúng đầu vào → 12 = tầng cuối)")
    ax2.set_ylabel("Cosine trung bình")
    ax2.set_xticks(range(0, 13, 2))
    ax2.set_ylim(0.12, 0.42)
    ax2.grid(axis="y", ls="--", alpha=0.35)

    ax2.annotate(
        "Tầng 0: 0,168", xy=(0, tok_cos[0]), xytext=(1.5, 0.145),
        fontsize=9.2, color="#333333",
        arrowprops=dict(arrowstyle="->", color="#666666", lw=0.9),
    )
    ax2.annotate(
        "Tầng 11: 0,357 (×2,1)", xy=(11, tok_cos[11]), xytext=(5.2, 0.378),
        fontsize=9.2, fontweight="bold", color=c_bert,
        arrowprops=dict(arrowstyle="->", color=c_bert, lw=1.0),
    )

    fig.tight_layout(w_pad=2.4)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
