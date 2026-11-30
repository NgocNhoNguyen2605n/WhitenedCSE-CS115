#!/usr/bin/env python3
"""Giai đoạn A — thí nghiệm số (chỉ numpy, chạy CPU) cho các thành phần toán của WhitenedCSE.

Không dùng mô hình ngôn ngữ nào: dữ liệu là Gauss tổng hợp có hiệp phương sai dị hướng
và một vector trung bình lớn (mô phỏng "nón hẹp" của BERT).

Chạy:  python experiments/A_mo_phong_so/run.py      → ghi figures/*.png và ket_qua.json cạnh file này.
"""
import json
import math
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
D = 768
EPS = 1e-5          # ε cộng vào trị riêng (code gốc không có ε)
TAU = 0.05
R = {}              # toàn bộ số liệu → ket_qua.json


# ----------------------------------------------------------------------------- tiện ích
def orth(d, rng):
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    return q * np.sign(np.diag(r))


class Population:
    """x = μ + Q Λ^{1/2} ξ,  ξ ~ N(0, I).  Phổ λ_i ∝ i^{-α}, trung bình phương sai = 1."""

    def __init__(self, d=D, alpha=1.2, cone=1.5, rng=None, lam=None):
        if lam is None:
            lam = np.arange(1, d + 1, dtype=float) ** (-alpha)
        self.lam = lam / lam.mean()
        self.Q = orth(d, rng)
        self.Sigma = (self.Q * self.lam) @ self.Q.T
        u = rng.standard_normal(d)
        u /= np.linalg.norm(u)
        self.mu = u * math.sqrt(cone * d)   # ‖μ‖² = cone·tr(Σ) → cosine trung bình ≈ cone/(1+cone)
        self.d = d

    def sample(self, n, rng):
        return self.mu + (rng.standard_normal((n, self.d)) * np.sqrt(self.lam)) @ self.Q.T


def inv_sqrt_psd(C, eps):
    """C^{-1/2} = U (Λ+ε)^{-1/2} Uᵀ cho một hoặc một chồng ma trận đối xứng (..., g, g)."""
    w, U = np.linalg.eigh(C)
    w = np.clip(w, 0, None) + eps
    return (U * (w ** -0.5)[..., None, :]) @ np.swapaxes(U, -1, -2)


def fit_group_whitening(Z, g, perm=None, eps=EPS):
    """Ước lượng tham số làm trắng nhóm (ZCA trong từng nhóm g chiều liên tiếp, sau hoán vị perm)."""
    N, d = Z.shape
    assert d % g == 0
    k = d // g
    X = Z if perm is None else Z[:, perm]
    mu = X.mean(0)
    Xg = (X - mu).reshape(N, k, g).transpose(1, 0, 2)           # k, N, g
    C = Xg.transpose(0, 2, 1) @ Xg / N                            # k, g, g  (chia N như code gốc)
    return dict(mu=mu, W=inv_sqrt_psd(C, eps), perm=perm, g=g, C=C)


def apply_group_whitening(Z, P):
    N, d = Z.shape
    g, k = P["g"], d // P["g"]
    X = Z if P["perm"] is None else Z[:, P["perm"]]
    Xg = (X - P["mu"]).reshape(N, k, g).transpose(1, 0, 2)
    H = (Xg @ P["W"]).transpose(1, 0, 2).reshape(N, d)
    if P["perm"] is not None:
        H = H[:, np.argsort(P["perm"])]                           # hoán vị ngược Pᵀ
    return H


def sgw(Z, g, perm=None, eps=EPS):
    return apply_group_whitening(Z, fit_group_whitening(Z, g, perm, eps))


def l2n(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def mean_cos(X):
    Xn = l2n(X)
    S = Xn @ Xn.T
    n = len(X)
    return float((S.sum() - n) / (n * (n - 1)))


def uniformity(X, t=2.0):
    """ℓ_uniform = log E exp(−t‖x−y‖²) trên vector đã chuẩn hoá (Eq. 10)."""
    Xn = l2n(X)
    sq = np.clip(2 - 2 * Xn @ Xn.T, 0, None)
    iu = np.triu_indices(len(X), 1)
    return float(np.log(np.mean(np.exp(-t * sq[iu]))))


def eff_rank(X):
    s = np.linalg.svd(X - X.mean(0), compute_uv=False) ** 2
    p = s / s.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def whiteness_err(H):
    """‖Cov(H) − I‖_F / √d : 0 nghĩa là trắng hoàn hảo."""
    Hc = H - H.mean(0)
    C = Hc.T @ Hc / len(H)
    return float(np.linalg.norm(C - np.eye(H.shape[1])) / math.sqrt(H.shape[1]))


def block_diag_from(Wb):
    k, g, _ = Wb.shape
    W = np.zeros((k * g, k * g))
    for i in range(k):
        W[i * g:(i + 1) * g, i * g:(i + 1) * g] = Wb[i]
    return W


def pop_block_err(Sigma, g, perm=None):
    """Sai số xấp xỉ khi dùng Σ thật nhưng chỉ làm trắng từng khối g×g: ‖WᵀΣW − I‖_F/√d."""
    S = Sigma if perm is None else Sigma[np.ix_(perm, perm)]
    d = S.shape[0]
    k = d // g
    Sb = np.stack([S[i * g:(i + 1) * g, i * g:(i + 1) * g] for i in range(k)])
    W = block_diag_from(inv_sqrt_psd(Sb, 0.0))
    return float(np.linalg.norm(W.T @ S @ W - np.eye(d)) / math.sqrt(d))


# ----------------------------------------------------------------------------- kiểm tra bất biến
def self_tests():
    rng = np.random.default_rng(1)
    pop = Population(d=48, rng=rng)
    Z = pop.sample(400, rng)
    for g in (1, 4, 12, 48):
        perm = rng.permutation(48)
        P = fit_group_whitening(Z, g, perm, eps=0.0)
        H = apply_group_whitening(Z, P)
        Hp = H[:, perm].reshape(400, 48 // g, g).transpose(1, 0, 2)
        C = Hp.transpose(0, 2, 1) @ Hp / 400
        assert np.allclose(C, np.eye(g), atol=1e-8), f"nhóm g={g} chưa trắng"
        assert np.allclose(apply_group_whitening(Z, dict(P, W=np.broadcast_to(np.eye(g), P["W"].shape))),
                           Z - Z.mean(0)), "hoán vị ngược sai"
    assert len(set(rng.permutation(D))) == D
    print("  kiểm tra bất biến: OK (từng nhóm có Cov = I, Pᵀ khôi phục đúng thứ tự kênh)")


# ----------------------------------------------------------------------------- A0
def exp_A0(pop, rng):
    """Dị hướng & độ đều: dữ liệu thô → trừ trung bình → làm trắng (nhóm) trong batch."""
    N, reps = 128, 10
    variants = ["thô", "trừ trung bình", "ZCA toàn phần (Σ thật)"] + [f"SGW g={g}" for g in (2, 6, 24, 96, 768)]
    acc = {v: [] for v in variants}
    W_pop = inv_sqrt_psd(pop.Sigma, 0.0)
    for _ in range(reps):
        Z = pop.sample(N, rng)
        outs = {"thô": Z, "trừ trung bình": Z - Z.mean(0), "ZCA toàn phần (Σ thật)": (Z - pop.mu) @ W_pop}
        for g in (2, 6, 24, 96, 768):
            outs[f"SGW g={g}"] = sgw(Z, g, rng.permutation(D))
        for v, X in outs.items():
            acc[v].append((mean_cos(X), uniformity(X), eff_rank(X)))
    res = {v: dict(zip(["cos_tb", "l_uniform", "hang_hieu_dung"], np.mean(acc[v], 0).round(4).tolist()))
           for v in variants}
    R["A0"] = dict(N=N, so_lan=reps, ket_qua=res)
    return res


# ----------------------------------------------------------------------------- A1
def exp_A1(pop, rng):
    Zbig = pop.sample(20000, rng)
    Zc = Zbig - Zbig.mean(0)
    S = Zc.T @ Zc / len(Zc)
    w, U = np.linalg.eigh(S)
    o = np.argsort(w)[::-1]
    W = {
        "PCA": U[:, o] * w[o] ** -0.5,
        "ZCA": inv_sqrt_psd(S, 0.0),
        "ZCA·Q (quay ngẫu nhiên)": inv_sqrt_psd(S, 0.0) @ orth(D, rng),
    }
    part1 = {}
    for name, Wm in W.items():
        H = Zc @ Wm
        part1[name] = dict(
            loi_trang=float(np.linalg.norm(Wm.T @ S @ Wm - np.eye(D)) / math.sqrt(D)),
            cos_tb_voi_goc=float(np.mean(np.sum(l2n(Zc) * l2n(H), 1))),
            tuong_quan_cheo_trace=float(np.trace(Zc.T @ H) / len(Zc)),
        )
    # Đổi trục ngẫu nhiên: d=64, trị riêng đi theo cặp gần bằng nhau
    d, Nb, pairs = 64, 256, 20
    lam = np.repeat(np.linspace(3, 0.5, d // 2), 2) * (1 + 1e-3 * rng.random(d))
    pop64 = Population(d=d, rng=rng, lam=lam, cone=0.0)
    T = pop64.sample(4000, rng)
    stab = {"PCA": [], "ZCA": []}
    for _ in range(pairs):
        Hs = {"PCA": [], "ZCA": []}
        for _b in range(2):
            B = pop64.sample(Nb, rng)
            m = B.mean(0)
            Cb = (B - m).T @ (B - m) / Nb
            wb, Ub = np.linalg.eigh(Cb)
            ob = np.argsort(wb)[::-1]
            Hs["PCA"].append((T - m) @ (Ub[:, ob] * wb[ob] ** -0.5))
            Hs["ZCA"].append((T - m) @ inv_sqrt_psd(Cb, 0.0))
        for k in stab:
            a, b = Hs[k]
            c = [np.corrcoef(a[:, j], b[:, j])[0, 1] for j in range(d)]
            stab[k].append((np.mean(c), np.mean(np.abs(c))))
    part2 = {k: dict(tq_co_dau=float(np.mean(v, 0)[0]), tq_tri_tuyet_doi=float(np.mean(v, 0)[1]))
             for k, v in stab.items()}
    R["A1"] = dict(so_sanh_phep_lam_trang=part1, doi_truc_giua_hai_batch=part2,
                   ghi_chu="d=64, batch 256, 20 cặp batch, trị riêng xếp cặp gần bằng nhau")
    return part1, part2


# ----------------------------------------------------------------------------- A2 + A3
GS = [2, 3, 6, 12, 24, 48, 96, 192, 384, 768]


def exp_A2_A3(pop, rng):
    T = pop.sample(5000, rng)
    out = {}
    for N in (64, 128, 384):
        rows = []
        for g in GS:
            ranks, conds, ein, eout = [], [], [], []
            for _ in range(3):
                Z = pop.sample(N, rng)
                P = fit_group_whitening(Z, g, rng.permutation(D))
                wv = np.linalg.eigvalsh(P["C"])                  # k, g
                ranks.append(np.mean((wv > 1e-10 * wv.max(1, keepdims=True)).sum(1)))
                conds.append(np.median(wv.max(1) / np.clip(wv.min(1), 1e-300, None)))
                ein.append(whiteness_err(apply_group_whitening(Z, P)))
                eout.append(whiteness_err(apply_group_whitening(T, P)))
            rows.append(dict(g=g, hang_tb=float(np.mean(ranks)), hang_toi_da=min(g, N - 1),
                             so_dieu_kien=float(np.median(conds)),
                             loi_trong_batch=float(np.mean(ein)), loi_ngoai_batch=float(np.mean(eout))))
        out[N] = rows
    # A3: sai số xấp xỉ khối với Σ thật (trung bình 5 hoán vị)
    approx = []
    for g in GS:
        approx.append(dict(g=g, loi_xap_xi=float(np.mean([pop_block_err(pop.Sigma, g, rng.permutation(D))
                                                            for _ in range(5)]))))
    R["A3_khong_lam_trang"] = float(np.linalg.norm(pop.Sigma - np.eye(D)) / math.sqrt(D))
    R["A1_tong_can_lambda"] = float(np.sum(np.sqrt(pop.lam)))   # tr(Cov(x, h_ZCA)) lý thuyết = Σ √λ_i
    R["A2"] = {f"N={k}": v for k, v in out.items()}
    R["A3_xap_xi"] = approx
    return out, approx


def exp_A3_structure(rng):
    """Khi nào hoán vị có lợi? Hai cấu trúc tương quan giả định."""
    d = D
    # (a) tương quan giữa các kênh KỀ NHAU: khối 8 kênh liên tiếp, ρ = 0.6
    Sa = np.eye(d)
    for i in range(0, d, 8):
        Sa[i:i + 8, i:i + 8] = 0.6
    np.fill_diagonal(Sa, 1.0)
    # (b) tương quan giữa các kênh XA NHAU: kênh i ↔ i+384, ρ = 0.8
    Sb = np.eye(d)
    for i in range(d // 2):
        Sb[i, i + d // 2] = Sb[i + d // 2, i] = 0.8
    rows = []
    for g in (2, 6, 8, 24, 96):
        rows.append(dict(
            g=g,
            ke_khong_hv=pop_block_err(Sa, g), ke_co_hv=float(np.mean([pop_block_err(Sa, g, rng.permutation(d)) for _ in range(5)])),
            xa_khong_hv=pop_block_err(Sb, g), xa_co_hv=float(np.mean([pop_block_err(Sb, g, rng.permutation(d)) for _ in range(5)])),
            loi_khong_lam_trang_ke=float(np.linalg.norm(Sa - np.eye(d)) / math.sqrt(d)),
            loi_khong_lam_trang_xa=float(np.linalg.norm(Sb - np.eye(d)) / math.sqrt(d)),
        ))
    # xác suất hai kênh cố định chung nhóm
    prob = []
    for g in (2, 6, 24, 96):
        hits = 0
        n = 20000
        for _ in range(n):
            pos = np.argsort(rng.permutation(d))   # vị trí của kênh c sau hoán vị
            hits += (pos[0] // g) == (pos[1] // g)
        k = d // g
        log10_parts = (math.lgamma(d + 1) - k * math.lgamma(g + 1) - math.lgamma(k + 1)) / math.log(10)
        prob.append(dict(g=g, thuc_nghiem=hits / n, ly_thuyet=(g - 1) / (d - 1), log10_so_cach_chia=log10_parts))
    R["A3_cau_truc"] = rows
    R["A3_xac_suat_chung_nhom"] = prob
    return rows, prob


# ----------------------------------------------------------------------------- A4
def exp_A4(pop, rng):
    """SGW như phép tăng cường: bản dương còn nhận ra được không, và đa dạng tới đâu?"""
    N, reps = 128, 10
    res = {}
    for sigma in (0.0, 0.3):
        for g in (2, 6, 24, 96):
            acc = {k: [] for k in ("khong_lam_trang", "GW_khong_hv", "SGW_chung_hv", "SGW_rieng_hv")}
            for _ in range(reps):
                Z = pop.sample(N, rng)
                Z2 = Z + sigma * rng.standard_normal(Z.shape)      # thay cho nhiễu dropout
                p1, p2 = rng.permutation(D), rng.permutation(D)
                pairs = {
                    "khong_lam_trang": (Z - Z.mean(0), Z2 - Z2.mean(0)),
                    "GW_khong_hv": (sgw(Z, g), sgw(Z2, g)),
                    "SGW_chung_hv": (sgw(Z, g, p1), sgw(Z2, g, p1)),     # hành vi code công bố
                    "SGW_rieng_hv": (sgw(Z, g, p1), sgw(Z2, g, p2)),     # mô tả trong paper
                }
                for k, (A, B) in pairs.items():
                    S = l2n(A) @ l2n(B).T
                    pos = np.diag(S)
                    neg = (S.sum() - pos.sum()) / (N * (N - 1))
                    top1 = np.mean(S.argmax(1) == np.arange(N))
                    rel = np.mean(np.linalg.norm(A - B, axis=1) / np.linalg.norm(A, axis=1))
                    acc[k].append((pos.mean(), neg, top1, rel))
            for k, v in acc.items():
                m = np.mean(v, 0)
                res.setdefault(f"sigma={sigma}", {}).setdefault(k, {})[f"g={g}"] = dict(
                    cos_duong=round(float(m[0]), 4), cos_am=round(float(m[1]), 4),
                    top1=round(float(m[2]), 4), nhieu_tuong_doi=round(float(m[3]), 4))
    R["A4"] = res
    return res


# ----------------------------------------------------------------------------- A5
def losses(s, n, tau=TAU, m=None):
    """s: độ tương đồng của m mẫu dương; n: độ tương đồng với các mẫu âm."""
    m = len(s)
    es, en = np.exp(s / tau), np.exp(n / tau)
    Dall = es.sum() + en.sum()
    lse = lambda a: a.max() + np.log(np.exp(a - a.max()).sum())  # noqa: E731
    return {
        "Eq7 (code: tổng CE từng bản)": float(np.sum(-np.log(es / (es + en.sum())))),
        "Eq8 đúng như in": float(-(lse(-s / tau) - np.log(m)) + np.log(Dall)),
        "Eq8 bỏ dấu trừ (SupCon-in)": float(-(lse(s / tau) - np.log(m)) + np.log(Dall)),
        "Eq8 đổi dấu số hạng đầu (min mềm)": float((lse(-s / tau) - np.log(m)) + np.log(Dall)),
    }


def exp_A5(rng):
    s = np.array([0.9, 0.7, 0.5])
    n = np.clip(rng.normal(0.3, 0.1, 63), -1, 1)
    h = 1e-6
    grads = {}
    for name in losses(s, n):
        gvec = []
        for p in range(3):
            e = np.zeros(3)
            e[p] = h
            gvec.append((losses(s + e, n)[name] - losses(s - e, n)[name]) / (2 * h))
        grads[name] = [round(x, 4) for x in gvec]
    # Jensen: −(1/m)Σ log a_p ≥ −log((1/m)Σ a_p) với cùng mẫu số
    viol, gap = 0, []
    for _ in range(10000):
        ss = rng.uniform(-1, 1, 3)
        nn = rng.uniform(-1, 1, 63)
        Dall = np.exp(ss / TAU).sum() + np.exp(nn / TAU).sum()
        a = np.exp(ss / TAU) / Dall
        L_out = -np.mean(np.log(a))
        L_in = -np.log(np.mean(a))
        viol += L_out < L_in - 1e-12
        gap.append(L_out - L_in)
    R["A5"] = dict(s_duong=s.tolist(), tau=TAU, dao_ham_theo_s_p=grads,
                   jensen=dict(so_lan_vi_pham=int(viol), chenh_trung_binh=float(np.mean(gap))))
    return grads


# ----------------------------------------------------------------------------- A6
def grad_autograd_style(S, G, dtype):
    """Gradient của L = <G, Σ^{-1/2}> theo Σ, đi qua U và Λ riêng rẽ (như autograd của eigh)."""
    S, G = S.astype(dtype), G.astype(dtype)
    w, U = np.linalg.eigh(S)
    f, fp = w ** -0.5, -0.5 * w ** -1.5
    Ubar = (G + G.T) @ U * f[None, :]
    wbar = np.diag(U.T @ G @ U) * fp
    with np.errstate(divide="ignore", invalid="ignore"):
        F = 1.0 / (w[None, :] - w[:, None])
    np.fill_diagonal(F, 0)
    inner = np.diag(wbar) + F * (U.T @ Ubar)
    Sbar = U @ inner @ U.T
    return (Sbar + Sbar.T) / 2


def grad_stable(S, G, dtype):
    """Cùng gradient, nhưng dùng tỉ sai phân ổn định: (a^{-1/2}−b^{-1/2})/(a−b) = −1/(√a√b(√a+√b))."""
    S, G = S.astype(dtype), G.astype(dtype)
    w, U = np.linalg.eigh(S)
    r = np.sqrt(w)
    K = -1.0 / (r[:, None] * r[None, :] * (r[:, None] + r[None, :]))   # đường chéo = −½ λ^{-3/2}
    Gs = (G + G.T) / 2
    Sbar = U @ (K * (U.T @ Gs @ U)) @ U.T
    return (Sbar + Sbar.T) / 2


def exp_A6(rng):
    d = 8
    U = orth(d, rng)
    G = rng.standard_normal((d, d))
    base = np.array([2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    # kiểm tra công thức bằng sai phân hữu hạn (float64, khoảng cách trị riêng vừa phải)
    S0 = (U * np.r_[1.5, 1.0, base]) @ U.T
    num = np.zeros((d, d))
    h = 1e-6
    for i in range(d):
        for j in range(d):
            E = np.zeros((d, d))
            E[i, j] += h / 2
            E[j, i] += h / 2
            num[i, j] = (np.sum(G * inv_sqrt_psd(S0 + E, 0)) - np.sum(G * inv_sqrt_psd(S0 - E, 0))) / (2 * h)
    num = (num + num.T) / 2
    chk = {k: float(np.linalg.norm(fn(S0, G, np.float64) - num) / np.linalg.norm(num))
           for k, fn in (("autograd_style", grad_autograd_style), ("on_dinh", grad_stable))}
    rows = []
    for delta in [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 0.0]:
        S = (U * np.r_[1.0 + delta, 1.0, base]) @ U.T
        assert np.all(np.isfinite(S))
        ref = grad_stable(S, G, np.float64)
        assert np.all(np.isfinite(ref))
        row = dict(khoang_cach=delta)
        for name, fn in (("autograd_style", grad_autograd_style), ("on_dinh", grad_stable)):
            for dt in (np.float32, np.float64):
                with np.errstate(all="ignore"):
                    gr = fn(S, G, dt).astype(np.float64)
                err = np.linalg.norm(gr - ref) / np.linalg.norm(ref)
                row[f"{name}_{np.dtype(dt).name}"] = float(err) if np.isfinite(err) else "NaN/inf"
        rows.append(row)
    small = []
    for lmin in [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6]:
        S = (U * np.r_[lmin, 1.0, base]) @ U.T
        small.append(dict(lambda_min=lmin, chuan_gradient=float(np.linalg.norm(grad_stable(S, G, np.float64)))))
    R["A6"] = dict(kiem_tra_sai_phan=chk, theo_khoang_cach_tri_rieng=rows, theo_lambda_min=small)
    return chk, rows, small


# ----------------------------------------------------------------------------- hình
def plots(pop, a2, approx, a4, grads, a6rows, a6small):
    # Hình 1: phổ trị riêng + A0
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].loglog(np.arange(1, D + 1), pop.lam)
    ax[0].set_title("Phổ trị riêng của Σ tổng hợp (λ_i ∝ i^-1.2)")
    ax[0].set_xlabel("chỉ số i")
    ax[0].set_ylabel("λ_i")
    res = R["A0"]["ket_qua"]
    names = list(res)
    ax[1].barh(names, [res[n]["l_uniform"] for n in names], color="#4C72B0")
    ax[1].invert_yaxis()
    ax[1].set_xlabel("ℓ_uniform (càng âm càng đều)")
    ax[1].set_title("A0. Độ đều sau từng phép biến đổi (N=128)")
    fig.tight_layout()
    fig.savefig(FIG / "A0_pho_va_do_deu.png", dpi=150)
    plt.close(fig)

    # Hình 2: A2/A3 sai số theo g
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for N, rows in a2.items():
        ax[0].loglog([r["g"] for r in rows], [r["loi_ngoai_batch"] for r in rows], "o-", label=f"ngoài batch, N={N}")
    ax[0].loglog([r["g"] for r in approx], [r["loi_xap_xi"] for r in approx], "k--", label="xấp xỉ khối (Σ thật)")
    for g0, lab in ((2, "paper (384 nhóm)"), (6, "code (128 nhóm)")):
        ax[0].axvline(g0, color="gray", lw=0.8, ls=":")
        ax[0].text(g0 * 1.05, 0.95, lab, rotation=90, fontsize=8, color="gray", va="top",
                   transform=ax[0].get_xaxis_transform())
    ax[0].set_ylim(0.3, 3e5)
    ax[0].set_xlabel("số chiều mỗi nhóm g")
    ax[0].set_ylabel("‖Cov(H) − I‖_F / √d")
    ax[0].set_title("A2–A3. Đánh đổi: ước lượng (g lớn) vs xấp xỉ (g nhỏ)")
    ax[0].legend(fontsize=8)
    for N, rows in a2.items():
        ax[1].semilogx([r["g"] for r in rows], [r["hang_tb"] / r["g"] for r in rows], "o-", label=f"N={N}")
    ax[1].set_xlabel("số chiều mỗi nhóm g")
    ax[1].set_ylabel("hạng Σ̂ nhóm / g")
    ax[1].set_title("A2. Hạng ma trận hiệp phương sai nhóm (≤ N−1)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "A2_A3_danh_doi_kich_thuoc_nhom.png", dpi=150)
    plt.close(fig)

    # Hình 3: A4
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    gl = [2, 6, 24, 96]
    for j, sigma in enumerate(("sigma=0.0", "sigma=0.3")):
        for k, lab in (("khong_lam_trang", "không làm trắng"), ("GW_khong_hv", "làm trắng nhóm, không hoán vị"),
                       ("SGW_chung_hv", "SGW chung hoán vị (code)"), ("SGW_rieng_hv", "SGW hoán vị riêng (paper)")):
            ax[j].semilogx(gl, [a4[sigma][k][f"g={g}"]["cos_duong"] for g in gl], "o-", label=lab)
        ax[j].set_title(f"A4. Cosine giữa hai bản dương ({'không nhiễu dropout' if j == 0 else 'nhiễu σ=0.3'})")
        ax[j].set_xlabel("số chiều mỗi nhóm g")
        ax[j].set_ylabel("cosine trung bình bản dương")
        ax[j].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "A4_da_dang_ban_duong.png", dpi=150)
    plt.close(fig)

    # Hình 4: A5
    fig, ax = plt.subplots(figsize=(9, 4))
    names = list(grads)
    x = np.arange(3)
    for i, n in enumerate(names):
        bars = ax.bar(x + (i - 1.5) * 0.2, grads[n], width=0.2, label=n)
        ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
    ax.axhline(0, color="k", lw=0.7)
    ax.set_xticks(x, ["s₁=0.9 (dễ)", "s₂=0.7", "s₃=0.5 (khó)"])
    ax.set_ylabel("∂L/∂s_p  (âm = kéo lại gần)")
    ax.set_title("A5. Gradient của từng dạng loss theo độ tương đồng của mỗi mẫu dương (τ=0.05)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "A5_gradient_loss_nhieu_mau_duong.png", dpi=150)
    plt.close(fig)

    # Hình 5: A6
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    dl = [r["khoang_cach"] for r in a6rows if r["khoang_cach"] > 0]
    for key, lab in (("autograd_style_float32", "qua U, Λ riêng rẽ — float32"),
                     ("autograd_style_float64", "qua U, Λ riêng rẽ — float64"),
                     ("on_dinh_float32", "tỉ sai phân ổn định — float32")):
        ax[0].loglog(dl, [max(r[key], 1e-17) for r in a6rows if r["khoang_cach"] > 0], "o-", label=lab)
    ax[0].invert_xaxis()
    ax[0].set_xlabel("khoảng cách hai trị riêng λ₁ − λ₂")
    ax[0].set_ylabel("sai số tương đối của gradient")
    ax[0].set_title("A6. Lan truyền ngược qua phân rã trị riêng")
    ax[0].legend(fontsize=8)
    ax[1].loglog([r["lambda_min"] for r in a6small], [r["chuan_gradient"] for r in a6small], "o-", label="đo được")
    lm = np.array([r["lambda_min"] for r in a6small])
    ax[1].loglog(lm, a6small[0]["chuan_gradient"] * (lm / lm[0]) ** -1.5, "k--", label="∝ λ_min^{-3/2}")
    ax[1].invert_xaxis()
    ax[1].set_xlabel("λ_min")
    ax[1].set_ylabel("‖∂L/∂Σ‖")
    ax[1].set_title("A6. Gradient nổ khi trị riêng nhỏ nhất → 0")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "A6_gradient_qua_eigh.png", dpi=150)
    plt.close(fig)


def main():
    rng = np.random.default_rng(2023)
    print("Giai đoạn A — bắt đầu")
    self_tests()
    pop = Population(rng=rng)
    print("  A0 ..."); exp_A0(pop, rng)
    print("  A1 ..."); exp_A1(pop, rng)
    print("  A2/A3 ..."); a2, approx = exp_A2_A3(pop, rng)
    exp_A3_structure(rng)
    print("  A4 ..."); a4 = exp_A4(pop, rng)
    print("  A5 ..."); grads = exp_A5(rng)
    print("  A6 ..."); _, a6rows, a6small = exp_A6(rng)
    R["cau_hinh"] = dict(d=D, eps=EPS, tau=TAU, seed=2023, pho="λ_i ∝ i^-1.2, trung bình 1", cone=1.5)
    plots(pop, a2, approx, a4, grads, a6rows, a6small)
    (ROOT / "ket_qua.json").write_text(json.dumps(R, ensure_ascii=False, indent=1))
    print("Xong → ket_qua.json, figures/")


if __name__ == "__main__":
    main()
