"""Vẽ biểu đồ cột tối giản so sánh gradient của L1 (Eq. 7) và L2 (Eq. 8) từ kết quả A5 (`ket_qua.json`).

Sản phẩm:
    slides/figures/gradient_loss_l1_l2.png

Chạy lại:
    python3 slides/figures/ve_gradient_loss.py
"""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPO_ROOT / "experiments" / "A_mo_phong_so" / "ket_qua.json"
OUT_PATH = Path(__file__).with_name("gradient_loss_l1_l2.png")


def main():
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    a5 = data["A5"]["dao_ham_theo_s_p"]
    g_l1 = a5["Eq7 (code: tổng CE từng bản)"]
    g_l2 = a5["Eq8 đúng như in"]

    labels = [
        r"Mẫu dễ ($s_1 = 0{,}9$)",
        r"Trung bình ($s_2 = 0{,}7$)",
        r"Mẫu khó ($s_3 = 0{,}5$)",
    ]
    x = np.arange(len(labels))
    w = 0.34

    fig, ax = plt.subplots(figsize=(6.8, 3.3), dpi=220)
    fig.patch.set_facecolor("white")

    b1 = ax.bar(x - w / 2, g_l1, width=w, color="tab:blue", alpha=0.85,
                label=r"$\mathcal{L}_1$ (Eq. 7 — dùng trong bài báo)")
    b2 = ax.bar(x + w / 2, g_l2, width=w, color="tab:orange", alpha=0.85,
                label=r"$\mathcal{L}_2$ (Eq. 8 — có dấu trừ trên tử)")

    ax.axhline(0, color="0.3", lw=0.9)

    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            va = "bottom" if val >= 0 else "top"
            offset = 0.6 if val >= 0 else -0.7
            txt = f"{val:+.2f}".replace(".", ",")
            ax.text(bar.get_x() + bar.get_width() / 2, val + offset, txt,
                    ha="center", va=va, fontsize=8.8, color="0.2")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(-23.5, 24.0)
    ax.set_ylabel(r"$\partial \mathcal{L} / \partial s_p$  (âm = kéo lại gần)", fontsize=9.5)
    ax.legend(loc="lower left", frameon=False, fontsize=9.0)
    ax.grid(axis="y", ls="--", color="0.88", lw=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", labelsize=9)

    fig.tight_layout()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Đã lưu: {OUT_PATH}")


if __name__ == "__main__":
    main()
