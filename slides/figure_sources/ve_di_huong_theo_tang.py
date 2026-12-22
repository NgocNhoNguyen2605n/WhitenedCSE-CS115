"""Vẽ biểu đồ 2 khung chứng minh thực nghiệm 2 nguyên nhân dị hướng từ layer_anisotropy.json."""
import json
from pathlib import Path
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "experiments" / "B_mo_hinh_co_san" / "layer_anisotropy.json"
OUT_PATH = ROOT / "slides" / "figures" / "H1_nguyen_nhan_di_huong.png"


def main():
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    bert_tok = data["models"]["bert_base"]["token"]
    bert_cls = data["models"]["bert_base"]["cls"]
    simcse_cls = data["models"]["simcse"]["cls"]

    layers_all = [r["layer"] for r in bert_tok]
    tok_cos = [r["cosine_mean"] for r in bert_tok]

    # Với [CLS], tầng 0 giống hệt nhau mọi câu nên vẽ từ tầng 1 -> 12
    layers_cls = [r["layer"] for r in bert_cls[1:]]
    bert_cls_cos = [r["cosine_mean"] for r in bert_cls[1:]]
    simcse_cls_cos = [r["cosine_mean"] for r in simcse_cls[1:]]

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.35), dpi=300)
    fig.patch.set_facecolor("white")

    c_bert = "#C0392B"
    c_simcse = "#2471A3"

    # --- Khung 1: Hiệu ứng tầng sâu (token cosine L0 -> L12) ---
    ax1.plot(layers_all, tok_cos, marker="o", ms=5.2, lw=2.1, color=c_bert, label="BERT-base (MLM)")
    ax1.fill_between(layers_all, 0.12, tok_cos, color=c_bert, alpha=0.07)
    ax1.set_title("(a) Hiệu ứng tầng sâu (cosine giữa 2 token ngẫu nhiên)", fontsize=10.5, fontweight="bold", pad=8)
    ax1.set_xlabel("Tầng Transformer (0 = nhúng đầu vào)")
    ax1.set_ylabel("Cosine trung bình")
    ax1.set_xticks(range(0, 13, 2))
    ax1.set_ylim(0.12, 0.42)
    ax1.grid(axis="y", ls="--", alpha=0.35)

    ax1.annotate(
        "Tầng 0: 0,168", xy=(0, tok_cos[0]), xytext=(1.3, 0.145),
        fontsize=9, color="#333333",
        arrowprops=dict(arrowstyle="->", color="#666666", lw=0.9),
    )
    ax1.annotate(
        "Tầng 11: 0,357 (×2,1)", xy=(11, tok_cos[11]), xytext=(5.6, 0.378),
        fontsize=9, fontweight="bold", color=c_bert,
        arrowprops=dict(arrowstyle="->", color=c_bert, lw=1.0),
    )

    # --- Khung 2: Đổi hàm loss (MLM vs InfoNCE trên cùng BERT-base, vector [CLS] L1 -> L12) ---
    ax2.plot(layers_cls, bert_cls_cos, marker="o", ms=5.0, lw=2.1, color=c_bert, label="BERT-base (loss MLM)")
    ax2.plot(layers_cls, simcse_cls_cos, marker="s", ms=5.0, lw=2.1, color=c_simcse, label="SimCSE (loss InfoNCE)")
    ax2.set_title("(b) Đổi hàm loss trên cùng BERT-base (vector câu [CLS])", fontsize=10.5, fontweight="bold", pad=8)
    ax2.set_xlabel("Tầng Transformer (1 → 12)")
    ax2.set_ylabel("Cosine trung bình")
    ax2.set_xticks(range(1, 13, 1))
    ax2.set_ylim(0.22, 1.05)
    ax2.grid(axis="y", ls="--", alpha=0.35)
    ax2.legend(frameon=False, loc="lower left", fontsize=9.2)

    # Mũi tên chỉ chênh lệch tại tầng 12
    y_b12 = bert_cls_cos[-1]
    y_s12 = simcse_cls_cos[-1]
    ax2.annotate(
        "", xy=(12, y_s12 + 0.02), xytext=(12, y_b12 - 0.02),
        arrowprops=dict(arrowstyle="<->", color="#222222", lw=1.3),
    )
    ax2.text(11.65, (y_b12 + y_s12) / 2, "−0,427\ntại L12", ha="right", va="center",
             fontsize=8.8, fontweight="bold", color="#222222")
    ax2.text(12.0, y_b12 + 0.04, "0,752", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=c_bert)
    ax2.text(12.0, y_s12 - 0.06, "0,325", ha="center", va="top", fontsize=8.8, fontweight="bold", color=c_simcse)

    fig.tight_layout(w_pad=2.2)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
