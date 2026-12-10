"""Compare group-whitening solvers on synthetic positive definite matrices."""
import json
import math
import sys
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "src"))
from wcse_train.sgw import inverse_root


def main():
    torch.set_num_threads(1)
    torch.manual_seed(1)
    d = 64
    q, _ = torch.linalg.qr(torch.randn(d, d, dtype=torch.float64))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    iterations = list(range(1, 16))
    results = {"dimension": d, "seed": 1, "iterations": iterations, "results": {}}
    for dtype, ax in zip((torch.float32, torch.float64), axes):
        precision = str(dtype).split(".")[-1]
        results["results"][precision] = {}
        identity = torch.eye(d, dtype=dtype)
        for condition in (10, 1000, 100000):
            spectrum = torch.logspace(0, math.log10(condition), d, dtype=torch.float64)
            matrix = ((q * spectrum) @ q.T).to(dtype)

            def error(w):
                return float(torch.linalg.matrix_norm(w.T @ matrix @ w - identity) / math.sqrt(d))

            eigh = error(inverse_root(matrix, "eigh"))
            ns = [error(inverse_root(matrix, "ns", k)) for k in iterations]
            assert all(math.isfinite(value) for value in [eigh, *ns])
            assert ns[-1] < ns[0]
            results["results"][precision][str(condition)] = {"eigh": eigh, "ns": ns}
            line, = ax.plot(iterations, ns, label=f"κ = {condition:g}")
            ax.axhline(eigh, color=line.get_color(), linestyle="--", linewidth=1)
            print(f"PASS {precision} κ={condition:g} NS 1→15 {ns[0]:.3g}→{ns[-1]:.3g} eigh={eigh:.3g}")
        ax.set(title=precision, xlabel="Số vòng Newton–Schulz", yscale="log")
        ax.legend(title="NS (liền), eigh (đứt)")
    axes[0].set_ylabel("Sai số làm trắng chuẩn hóa")
    figures = ROOT / "figures"
    figures.mkdir(exist_ok=True)
    fig.savefig(figures / "D2_newton_schulz.png", dpi=160)
    (ROOT / "ns_check.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print("PASS D2_newton_schulz.png and ns_check.json written")


if __name__ == "__main__":
    main()
