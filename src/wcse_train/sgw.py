"""Shuffled group whitening with ZCA or Newton–Schulz."""
import torch


def inverse_root(matrix, method, iterations=5):
    if method == "eigh":
        values, vectors = torch.linalg.eigh(matrix)
        return (vectors * values.rsqrt().unsqueeze(-2)) @ vectors.mT
    if method == "pca":
        values, vectors = torch.linalg.eigh(matrix)
        return vectors * values.rsqrt().unsqueeze(-2)
    identity = torch.eye(matrix.shape[-1], device=matrix.device, dtype=matrix.dtype)
    scale = torch.linalg.matrix_norm(matrix, keepdim=True)
    y, z = matrix / scale, identity
    for _ in range(iterations):
        update = 0.5 * (3 * identity - z @ y)
        y, z = y @ update, update @ z
    return z / scale.sqrt()


def sample_transform(z, rotation, mode):
    if mode == "none":
        return None
    d = z.shape[-1]
    if rotation == "perm":
        return torch.randperm(d, device=z.device)
    q, r = torch.linalg.qr(torch.randn(d, d, device=z.device, dtype=torch.float32))
    return q * torch.where(r.diagonal() < 0, -1, 1)


def transform(z, t, inverse=False):
    if t is None:
        return z
    if t.ndim == 1:
        return z[:, t.argsort() if inverse else t]
    return z @ (t.mT if inverse else t)


def whitening_matrix(cov, method, iterations, eps, stop_grad):
    identity = torch.eye(cov.shape[-1], device=cov.device, dtype=cov.dtype)
    cov = cov.detach() if stop_grad else cov
    return inverse_root(cov + eps * identity, method, iterations)


def whiten(z, t, groups, method, iterations, eps, stop_grad, diagnostics=False):
    n, d = z.shape
    assert groups > 0 and d % groups == 0, "num_groups must divide the hidden size"
    with torch.autocast(device_type=z.device.type, enabled=False):
        x = z.float()
        x = transform(x - x.mean(0), t).reshape(n, groups, d // groups).transpose(0, 1)
        cov = x.mT @ x / n
        w = whitening_matrix(cov, method, iterations, eps, stop_grad)
        h = x @ w
        error = None
        if diagnostics:
            identity = torch.eye(h.shape[-1], device=h.device)
            with torch.no_grad():
                error = torch.linalg.matrix_norm(h.mT @ h / n - identity).mean()
        return transform(h.transpose(0, 1).reshape(n, d), t, inverse=True), error
