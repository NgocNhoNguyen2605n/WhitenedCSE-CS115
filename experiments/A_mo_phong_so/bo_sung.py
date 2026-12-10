#!/usr/bin/env python3
"""Generate the three supplemental CPU checks for the slides."""
import json
import math
import os
from pathlib import Path

# Small matrix operations are faster without BLAS thread overhead.
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.special import logsumexp
from scipy.stats import rankdata

from run import FIG, ROOT, Population, inv_sqrt_psd, l2n, orth, plt, sgw

SEED = 2023
EMBEDDINGS = Path("/Users/nho/Documents/NCKH /WhitenedCSE/outputs/b_eval")
VARIANTS = ("bert_cls", "bert_avgfl", "bert_whiten", "simcse", "wcse_cbp", "wcse_cls")
COMPARISONS = (
    ("wcse_cbp", "simcse"), ("wcse_cls", "simcse"),
    ("wcse_cbp", "wcse_cls"), ("simcse", "bert_whiten"),
)


def optimize(n, tau, rng):
    params = rng.standard_normal((2, n, 16))
    first = np.zeros_like(params)
    second = np.zeros_like(params)
    diagonal = np.arange(n)
    best = math.inf
    for step in range(1, 3002):
        u, v = unit = np.stack([l2n(array) for array in params])
        logits = u @ v.T / tau
        # Shift by the positive logit and sum the negatives separately for small losses.
        shifted = logits - logits.diagonal()[:, None]
        shifted[diagonal, diagonal] = -np.inf
        loss = np.log1p(np.exp(shifted).sum(axis=1))
        best = min(best, float(loss.mean()))
        if step == 3001:
            break
        grad_logits = np.exp(shifted - loss[:, None])
        grad_logits[diagonal, diagonal] = -grad_logits.sum(axis=1)
        grad_unit = np.stack((grad_logits @ v, grad_logits.T @ u)) / (n * tau)
        grad = (grad_unit - unit * (grad_unit * unit).sum(axis=-1, keepdims=True))
        grad /= np.linalg.norm(params, axis=-1, keepdims=True)
        first = 0.9 * first + 0.1 * grad
        second = 0.999 * second + 0.001 * grad**2
        params -= 0.02 * (first / (1 - 0.9**step)) / (
            np.sqrt(second / (1 - 0.999**step)) + 1e-14
        )
    return best


def infonce():
    rng = np.random.default_rng(SEED)
    rows = []
    print("A7    N     tau          bound         anchor          joint            gap     log N     log N-L")
    for n in (8, 64):
        anchor = np.eye(1, 16)[0]
        positives = np.tile(-anchor, (n, 1))
        positives[0] = anchor
        for tau in (0.05, 0.1, 0.5, 1.0):
            bound = math.log1p((n - 1) * math.exp(-2 / tau))
            logits = positives @ anchor / tau
            config = float(np.logaddexp(0, logsumexp(logits[1:] - logits[0])))
            found = optimize(n, tau, rng)
            assert abs(config - bound) < 1e-6 and found >= bound - 1e-12
            simplex = math.log1p((n - 1) * math.exp(-n / ((n - 1) * tau)))
            rows.append(dict(N=n, tau=tau, per_anchor_bound=bound,
                             per_anchor_configuration=config, joint_min_found=found,
                             gap=found - bound, log_N=math.log(n),
                             mi_lower_bound_at_joint_min_found=math.log(n) - found,
                             simplex_batch_loss=simplex,
                             simplex_achievable_in_d16=n - 1 <= 16))
            print(f"{n:7d} {tau:7g} {bound:14.6g} {config:14.6g} "
                  f"{found:14.6g} {found-bound:14.6g} "
                  f"{math.log(n):9.5f} {math.log(n)-found:11.5f}")
    return dict(seed=SEED, dimension=16, adam_steps=3000, results=rows)


def equivariance():
    rng = np.random.default_rng(SEED)
    d = 768
    z = Population(d=d, rng=rng).sample(128, rng)
    rows = {}
    print("A8    g       within         order          both     partition    ZCA orth    PCA orth    ZCA perm    PCA perm")
    for g in (2, 6, 24):
        k = d // g
        groups = np.arange(d).reshape(k, g)
        within = np.stack([rng.permutation(group) for group in groups])
        order = rng.permutation(k)
        ref = sgw(z, g)
        diffs = {
            name: float(np.max(np.abs(sgw(z, g, perm.ravel()) - ref)))
            for name, perm in (("within", within), ("group_order", groups[order]),
                               ("both", within[order]))
        }
        changed = rng.permutation(d)
        assert len(np.unique(changed)) == d
        assert np.any(np.ptp(changed.reshape(k, g) // g, axis=1) > 0)
        diffs["partition_relative"] = float(
            np.linalg.norm(sgw(z, g, changed) - ref) / np.linalg.norm(ref)
        )
        # Use a full-rank sample covariance block for the inverse-root identity.
        sample = z[:, :g] - z[:, :g].mean(axis=0)
        cov = sample.T @ sample / len(z)
        values, vectors = np.linalg.eigh(cov)
        zca = inv_sqrt_psd(cov, 0)
        pca = vectors / np.sqrt(values)
        permutation = rng.permutation(g)
        while np.array_equal(permutation, np.arange(g)):
            permutation = rng.permutation(g)
        for name, q in (("orthogonal", orth(g, rng)), ("permutation", np.eye(g)[:, permutation])):
            rotated = q.T @ cov @ q
            values, vectors = np.linalg.eigh(rotated)
            diffs[f"zca_{name}"] = float(
                np.max(np.abs(inv_sqrt_psd(rotated, 0) - q.T @ zca @ q))
            )
            # Compare against the ZCA covariance law. PCA output axes are eigenvectors.
            diffs[f"pca_{name}"] = float(
                np.max(np.abs(vectors / np.sqrt(values) - q.T @ pca @ q))
            )
        for name, diff in diffs.items():
            assert (diff > 1e-3 if name.startswith(("partition", "pca")) else diff < 1e-8), (g, name, diff)
        print(f"{g:7d} " + " ".join(f"{diff:12.3g}" for diff in diffs.values()))
        if g in (2, 6):
            diffs["log10_partition_count"] = (
                math.lgamma(d + 1) - k * math.lgamma(g + 1) - math.lgamma(k + 1)
            ) / math.log(10)
        rows[g] = diffs
    return dict(seed=SEED, N=len(z), dimension=d, groups=rows)


def spearman_rows(values):
    ranks = rankdata(values, axis=-1)
    centered = ranks - ranks.mean(axis=-1, keepdims=True)
    norms = np.linalg.norm(centered, axis=-1)
    assert np.all(norms > 0), "Constant ranks"
    return 100 * (centered[..., :-1, :] * centered[..., -1:, :]).sum(axis=-1) / (
        norms[..., :-1] * norms[..., -1:]
    )


def bootstrap_stsb():
    metadata = json.loads((EMBEDDINGS / VARIANTS[0] / "stsb_meta.json").read_text())
    gold, splits = np.asarray(metadata["score"]), np.asarray(metadata["split"])
    assert metadata["n"] == len(gold) == len(splits)
    cosines = []
    for variant in VARIANTS:
        path = EMBEDDINGS / variant
        assert json.loads((path / "stsb_meta.json").read_text()) == metadata, variant
        left, right = [np.load(path / f"emb_stsb_s{i}.npy").astype(np.float64) for i in (1, 2)]
        assert left.shape == right.shape and left.ndim == 2 and len(left) == len(gold), variant
        cosines.append((l2n(left) * l2n(right)).sum(axis=1))
    data = np.vstack([*cosines, gold])
    assert np.isfinite(data).all()

    rng = np.random.default_rng(SEED)
    results = {}
    histogram = None
    for split, count in (("test", 1379), ("dev", 1500)):
        values = data[:, splits == split]
        assert values.shape[1] == count, (split, np.unique(splits, return_counts=True))
        scores = spearman_rows(values)
        by_variant = dict(zip(VARIANTS, map(float, scores)))
        if split == "test":
            for variant, expected in (("simcse", 76.85), ("wcse_cbp", 80.65)):
                actual = by_variant[variant]
                if abs(actual - expected) > 0.02:
                    raise ValueError(f"STS-B alignment: {variant} test {actual:.5f}, expected {expected:.2f} ± 0.02")

        # Apply each pair resample to all variants and gold, then recompute tied ranks.
        samples = []
        for _ in range(20):
            indices = rng.integers(count, size=(100, count))
            samples.append(spearman_rows(values[:, indices].transpose(1, 0, 2)))
        resampled = np.concatenate(samples)
        comparisons = {}
        print(f"A9 {split} ({count} pairs) " + "  ".join(f"{v}={s:.4f}" for v, s in by_variant.items()))
        for left, right in COMPARISONS:
            i, j = VARIANTS.index(left), VARIANTS.index(right)
            delta = resampled[:, i] - resampled[:, j]
            low, high = np.percentile(delta, [2.5, 97.5])
            observed = scores[i] - scores[j]
            comparisons[f"{left} - {right}"] = dict(
                delta=float(observed), ci95=[float(low), float(high)],
                share_delta_le_zero=float(np.mean(delta <= 0)),
            )
            print(f"  {left:12s} - {right:12s} {observed:8.4f} "
                  f"[{low:8.4f}, {high:8.4f}]  share ≤ 0: {np.mean(delta <= 0):.4f}")
            if split == "test" and (left, right) == COMPARISONS[0]:
                histogram = delta, low, high
        results[split] = dict(N=count, spearman_x100=by_variant, comparisons=comparisons)
    return dict(seed=SEED, bootstrap_replicates=2000, splits=results), histogram


def save_figures(rows, histogram):
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    for n, color in ((8, "C0"), (64, "C1")):
        subset = [row for row in rows if row["N"] == n]
        tau = [row["tau"] for row in subset]
        ax.plot(tau, [row["per_anchor_bound"] for row in subset], "--", color=color,
                label=f"Cận theo từng anchor, N={n}")
        ax.plot(tau, [row["joint_min_found"] for row in subset], "o-", color=color,
                label=f"Tối ưu cả batch, N={n}")
    ax.set(xscale="log", yscale="log", xlabel="Nhiệt độ τ", ylabel="Loss InfoNCE")
    ax.legend()
    fig.savefig(FIG / "A7_can_duoi_infonce.png", dpi=180)
    plt.close(fig)

    delta, low, high = histogram
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    ax.hist(delta, bins=35, color="C0")
    ax.axvspan(low, high, color="C1", alpha=0.22, label="Khoảng tin cậy 95%")
    ax.axvline(0, color="black", linestyle="--")
    ax.set(xlabel="Δ Spearman × 100 (wcse_cbp − simcse)", ylabel="Số mẫu bootstrap",
           title="STS-B test")
    ax.legend()
    fig.savefig(FIG / "A9_bootstrap_stsb.png", dpi=180)
    plt.close(fig)


def main():
    a7 = infonce()
    a8 = equivariance()
    a9, histogram = bootstrap_stsb()
    save_figures(a7["results"], histogram)
    (ROOT / "ket_qua_bo_sung.json").write_text(
        json.dumps(dict(A7=a7, A8=a8, A9=a9), indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
