"""Unsupervised MAPLS (Dirichlet MAP-EM, Ye et al. WACV 2024) label-shift adaptation.

Locked zero-target-label defaults from Step-1 validation:
  - Prior anchor `pi_0 = p_src`
  - Dirichlet prior strength `tau = 200.0`
Produces target prior `q_hat(y)`, importance weights `w_hat(y) = q_hat(y) / p_src(y)`,
and Bayes-adapted posteriors `q_hat(y | x) propto w_hat(y) * p(y | x)`.
"""

from __future__ import annotations

import numpy as np


def mapls_label_shift(
    probs_target: np.ndarray,
    p_src: np.ndarray,
    tau: float = 200.0,
    pi0: np.ndarray | None = None,
    max_iter: int = 200,
    tol: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate target prior `q_hat(y)` and weights `w_hat(y)` using MAPLS Dirichlet MAP-EM."""
    p_s = np.clip(np.asarray(p_src, dtype=np.float64), 1e-6, 1.0)
    p_s = p_s / p_s.sum()

    if pi0 is None:
        pi_prior = p_s.copy()
    else:
        pi_prior = np.clip(np.asarray(pi0, dtype=np.float64), 1e-6, 1.0)
        pi_prior = pi_prior / pi_prior.sum()

    tau_val = max(0.0, float(tau))
    p_t = np.clip(np.asarray(probs_target, dtype=np.float64), 1e-7, 1.0)
    if p_t.size == 0:
        return p_s.copy(), np.ones_like(p_s)

    n_t = float(p_t.shape[0])
    q = p_s.copy()

    for _ in range(max_iter):
        w = q / p_s
        post = p_t * w[None, :]
        post = post / np.clip(post.sum(axis=1, keepdims=True), 1e-12, None)
        g_bar = post.mean(axis=0)
        if tau_val > 0.0:
            q_new = (n_t * g_bar + tau_val * pi_prior) / (n_t + tau_val)
        else:
            q_new = g_bar
        q_new = np.clip(q_new, 1e-6, 1.0)
        q_new = q_new / q_new.sum()
        if np.max(np.abs(q_new - q)) < tol:
            q = q_new
            break
        q = q_new

    w_hat = q / p_s
    return q, w_hat


def apply_importance_weights(
    probs: np.ndarray,
    weights: np.ndarray,
    lam: float = 1.0,
    weight_clip: tuple[float, float] = (1e-4, 50.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Bayes-adapted posteriors `q_hat(y|x) propto w_damped(y) * p(y|x)`."""
    w_d = (1.0 - float(lam)) + float(lam) * np.asarray(weights, dtype=np.float64)
    w_d = np.clip(w_d, float(weight_clip[0]), float(weight_clip[1]))
    q_post = np.asarray(probs, dtype=np.float64) * w_d[None, :]
    q_post = q_post / np.clip(q_post.sum(axis=1, keepdims=True), 1e-12, None)
    return q_post, w_d


def adapt_mapls(
    probs_target: np.ndarray,
    p_src: np.ndarray,
    tau: float = 200.0,
    pi0: np.ndarray | None = None,
    lam: float = 1.0,
    max_iter: int = 200,
    tol: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(q_post, q_hat, w_hat)` via zero-target-label MAPLS (defaults `pi0=p_src, tau=200.0`)."""
    q_hat, w_hat = mapls_label_shift(
        probs_target=probs_target,
        p_src=p_src,
        tau=tau,
        pi0=pi0,
        max_iter=max_iter,
        tol=tol,
    )
    q_post, _ = apply_importance_weights(probs_target, w_hat, lam=lam)
    return q_post, q_hat, w_hat
