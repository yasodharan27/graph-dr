import numpy as np

from graph_dr.certification.ltt_gate import (
    ScoreScaler,
    apply_gate,
    exact_binomial_pvalue,
    select_threshold,
    threshold_grid,
    validity_check,
)
from graph_dr.certification.mondrian import evaluate_marginal_vs_mondrian, make_subgroup_keys
from graph_dr.certification.ordinal_cp import (
    conformal_quantile,
    evaluate_ocp,
    ocp_nonconformity_scores,
    predict_contiguous_sets,
)
from graph_dr.eval.stats import paired_bootstrap_ci
from graph_dr.fusion_head.corn_head import decode_corn_logits


def test_ltt_exact_binomial_and_validity():
    rng = np.random.default_rng(7)
    n = 1800
    # Well-calibrated uncertainty scores: lower score => much lower error probability
    raw_scores = rng.uniform(0, 1, size=n)
    err = (rng.uniform(0, 1, size=n) < (0.005 + 0.25 * raw_scores)).astype(int)

    ref, cal, test = raw_scores[:600], raw_scores[600:1200], raw_scores[1200:]
    err_cal, err_test = err[600:1200], err[1200:]

    scaler = ScoreScaler(ref)
    s_cal, s_test = scaler(cal), scaler(test)
    grid = threshold_grid(0.15, 0.01)

    t = select_threshold(s_cal, err_cal, alpha=0.10, delta=0.05, grid=grid)
    assert t is not None
    res = apply_gate(s_test, err_test, t)
    assert res["n_answered"] > 0

    # Verify exact binomial p-value at chosen threshold is <= delta
    answered_cal = s_cal <= t
    assert exact_binomial_pvalue(answered_cal, err_cal, alpha=0.10) <= 0.05

    val = validity_check(scaler(raw_scores[200:]), err[200:], alpha=0.10, delta=0.05, grid=grid, n_resplits=50, seed=42)
    assert val["resplits"] == 50
    assert val["significant_violation_rate"] <= 0.15


def test_mondrian_vs_marginal_and_contiguous_ocp():
    rng = np.random.default_rng(99)
    n = 400
    logits = rng.normal(0.0, 2.0, size=(n, 4))
    probs, preds = decode_corn_logits(logits)
    # Sample true grades from probs so probabilities are realistic
    y = np.array([rng.choice(5, p=p) for p in probs])

    # Uncertainty score = 1 - max_prob
    scores = 1.0 - probs.max(axis=1)
    err = (preds != y).astype(int)
    tiers = np.where(np.arange(n) % 2 == 0, "Good", "Usable")
    dsets = np.where(np.arange(n) % 4 < 2, "aptos2019", "eyepacs")
    groups = make_subgroup_keys(tiers, dsets)

    df_m, summary = evaluate_marginal_vs_mondrian(
        scores[:200], err[:200], groups[:200],
        scores[200:], err[200:], groups[200:],
        alpha=0.20, delta=0.10, min_cal_per_group=20,
    )
    assert not df_m.empty
    assert "marginal_unsafe_cells" in summary
    assert "mondrian_unsafe_cells" in summary

    # OCP contiguous sets
    cal_s = ocp_nonconformity_scores(probs[:200], y[:200])
    q_hat = conformal_quantile(cal_s, alpha=0.10)
    lower, upper = predict_contiguous_sets(probs[200:], q_hat)
    assert (lower >= 0).all() and (upper <= 4).all() and (lower <= upper).all()

    ocp_res = evaluate_ocp(probs[200:], y[200:], q_hat)
    assert ocp_res["coverage"] >= 0.80  # finite-sample around 0.90
    assert 1.0 <= ocp_res["avg_set_size"] <= 5.0

    # Paired bootstrap CI
    boot = paired_bootstrap_ci(err[200:], np.zeros_like(err[200:]), n_boot=200, seed=42)
    assert boot["ci_low"] <= boot["diff"] <= boot["ci_high"]
