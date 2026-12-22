"""Vẽ biểu đồ đơn chứng minh hiệu ứng tầng sâu của BERT-base (tầng 0 -> 12) từ layer_anisotropy.json."""
import json
from pathlib import Path
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "experiments" / "B_mo_hinh_co_san" / "layer_anisotropy.json"
OUT_PATH = ROOT / "slides" / "figures" / "H1_hieu_ung_tang_sau.png"


def main():
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    bert_tok = data["models"]["bert_base"]["token"]

    layers = [r["layer"] for r in bert_tok]
    tok_cos = [r["cosine_mean"] for r in bert_tok]

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, ax = plt.subplots(figsize=(6.0, 3.25), dpi=300)
    fig.patch.set_facecolor("white")

    c_bert = "#C0392B"
    ax.plot(layers, tok_cos, marker="o", ms=5.4, lw=2.2, color=c_bert)
    ax.fill_between(layers, 0.12, tok_cos, color=c_bert, alpha=0.08)
    ax.set_title("Cosine trung bình giữa 2 token ngẫu nhiên (BERT-base)", fontsize=10.6, fontweight="bold", pad=9)
    ax.set_xlabel("Tầng Transformer (0 = nhúng đầu vào → 12 = tầng cuối)")
    ax.set_ylabel("Cosine trung bình")
    ax.set_xticks(range(0, 13, 2))
    ax.set_ylim(0.12, 0.42)
    ax.grid(axis="y", ls="--", alpha=0.35)

    ax.annotate(
        "Tầng 0: 0,168", xy=(0, tok_cos[0]), xytext=(1.5, 0.145),
        fontsize=9.5, color="#333333",
        arrowprops=dict(arrowstyle="->", color="#666666", lw=0.9),
    )
    ax.annotate(
        "Tầng 11: 0,357 (×2,1)", xy=(11, tok_cos[11]), xytext=(5.0, 0.378),
        fontsize=9.5, fontweight="bold", color=c_bert,
        arrowprops=dict(arrowstyle="->", color=c_bert, lw=1.0),
    )

    fig.tight_layout()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
