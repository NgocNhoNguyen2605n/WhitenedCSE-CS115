"""Vẽ mặt phẳng (Đồng đều, Căn chỉnh) tối giản từ kết quả chạy thật giai đoạn B (`ket_qua_b.json`).

Sản phẩm:
    slides/figures/mat_phang_khop_deu.png

Chạy lại:
    python3 slides/figures/ve_mat_phang_khop_deu.py
"""
import json
from pathlib import Path
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPO_ROOT / "experiments" / "B_mo_hinh_co_san" / "ket_qua_b.json"
OUT_PATH = Path(__file__).with_name("mat_phang_khop_deu.png")

MODELS = [
    ("bert_cls",    "BERT gốc",        "tab:gray",  (8, 6)),
    ("bert_whiten", "BERT làm trắng",  "tab:blue",  (10, -4)),
    ("simcse",      "SimCSE",          "tab:blue",  (10, 6)),
    ("wcse_cbp",    "WhitenedCSE",     "tab:red",   (-10, -24)),
]


def main():
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))

    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=220)
    fig.patch.set_facecolor("white")

    for key, name, color, (dx, dy) in MODELS:
        h = data[key]["hinh_hoc"]
        sts = data[key]["senteval"]["sts"]["avg"]
        u, a = h["uniform"], h["align"]
        sts_str = f"{sts:.2f}".replace(".", ",")

        is_main = key == "wcse_cbp"
        ax.scatter(
            [u], [a],
            s=85 if is_main else 60,
            color=color,
            zorder=4 if is_main else 3,
        )
        ax.annotate(
            f"{name}\n(STS = {sts_str})",
            xy=(u, a),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9.2,
            fontweight="bold" if is_main else "normal",
            color="#B71C1C" if is_main else "#263238",
            ha="left" if dx >= 0 else "right",
            va="center",
        )

    ax.set_xlim(-4.25, -0.75)
    ax.set_ylim(0.0, 0.62)
    ax.set_xlabel(r"$\ell_{\mathrm{uniform}}$ (Uniformity, càng âm càng tốt)", fontsize=10)
    ax.set_ylabel(r"$\ell_{\mathrm{align}}$ (Alignment, càng nhỏ càng tốt)", fontsize=10)
    ax.grid(True, ls="--", color="0.88", lw=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=9)

    fig.tight_layout()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Đã lưu: {OUT_PATH}")


if __name__ == "__main__":
    main()
