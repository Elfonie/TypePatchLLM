"""Post-hoc temperature & Platt calibration fitted strictly on held-out val_calib (pugixml)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from eval.scorer import _compute_ece_10bin, compute_selective_prediction_metrics

FIELD_PROBE_FEATURES = (
    "field_mean_logprob",
    "field_min_margin",
    "is_ptr_or_vtbl_pred",
    "has_observability_evidence",
    "is_aligned_offset",
    "has_clues_or_multi_acc",
    "is_vtbl_or_anon_ptr",
    "is_float_with_evidence",
    "has_interproc_support",
)
CALIBRATION_BUCKETS = ("x64", "x86_32", "arm32", "arm64", "mips32", "ppc32", "riscv", "rust")


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _extract_conf_pairs(
    per_fn_rows: list[dict[str, Any]],
    raw_results_by_addr: dict[str, dict[str, Any]],
) -> tuple[list[float], list[float], list[float]]:
    """Return (mean_logprobs, raw_confs, binary_strict_labels)."""
    lps: list[float] = []
    raw_confs: list[float] = []
    labels: list[float] = []
    for row in per_fn_rows:
        addr = str(row["addr"])
        raw_res = raw_results_by_addr.get(addr, {})
        mlp = raw_res.get("mean_logprob")
        is_clean = bool(row.get("clean", False))
        strict_ok = (
            1.0
            if (
                is_clean
                and bool(row.get("ret_ok", False))
                and bool(row.get("this_ok", False))
                and int(row.get("field_hits", 0)) == int(row.get("field_total", 0))
            )
            else 0.0
        )
        lp = float(mlp) if isinstance(mlp, (int, float)) else -3.0
        if not is_clean:
            lp = -10.0
        lps.append(lp)
        raw_confs.append(float(row.get("confidence", 0.0)))
        labels.append(strict_ok)
    return lps, raw_confs, labels


def fit_temperature_calibrator(
    val_per_fn: list[dict[str, Any]],
    val_raw_results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Grid-search temperature T on exp(mean_logprob / T) + Platt (a * logprob + b) on val_calib."""
    lps, raw_confs, labels = _extract_conf_pairs(val_per_fn, val_raw_results)
    if not lps:
        return {"kind": "identity", "T": 1.0, "a": 1.0, "b": 0.0}

    def _brier(probs: list[float]) -> float:
        return sum((p - y) ** 2 for p, y in zip(probs, labels, strict=True)) / len(probs)

    best_t = 1.0
    best_t_brier = 1e9
    for t_step in range(5, 100):  # T from 0.5 to 10.0
        t_val = t_step * 0.1
        probs = [
            0.0 if lp <= -9.5 else min(1.0, max(0.0, math.exp(max(lp, -10.0) / t_val)))
            for lp in lps
        ]
        br = _brier(probs)
        if br < best_t_brier:
            best_t_brier = br
            best_t = t_val

    # Also fit 2D Platt grid over (a, b) on logprobs (handling invalid patches as 0.0).
    best_ab = (1.0, 0.0)
    best_ab_brier = 1e9
    for a_i in range(1, 35):
        a = a_i * 0.5
        for b_i in range(-40, 21):
            b = b_i * 0.2
            probs = [0.0 if lp <= -9.5 else _sigmoid(a * lp + b) for lp in lps]
            br = _brier(probs)
            if br < best_ab_brier:
                best_ab_brier = br
                best_ab = (a, b)

    raw_ece, raw_brier = _compute_ece_10bin(raw_confs, labels)
    if best_ab_brier <= best_t_brier:
        return {
            "kind": "platt",
            "a": round(best_ab[0], 3),
            "b": round(best_ab[1], 3),
            "T": round(best_t, 3),
            "val_raw_ece": round(raw_ece, 4),
            "val_raw_brier": round(raw_brier, 4),
            "val_cal_brier": round(best_ab_brier, 4),
        }
    return {
        "kind": "temperature",
        "T": round(best_t, 3),
        "a": 1.0,
        "b": 0.0,
        "val_raw_ece": round(raw_ece, 4),
        "val_raw_brier": round(raw_brier, 4),
        "val_cal_brier": round(best_t_brier, 4),
    }


def apply_calibrator_to_eval_run(
    run_dir: Path,
    calibrator: dict[str, Any],
) -> dict[str, Any]:
    """Apply fitted calibrator to an eval run dir and return Raw vs Calibrated ECE/Brier."""
    per_fn_map = json.loads((run_dir / "per_function_scores.json").read_text(encoding="utf-8"))
    all_lps: list[float] = []
    all_raw_confs: list[float] = []
    all_labels: list[float] = []

    for split_name, rows in per_fn_map.items():
        raw_res = json.loads(
            (run_dir / split_name / "raw_results.json").read_text(encoding="utf-8")
        )
        lps, rconfs, labs = _extract_conf_pairs(rows, raw_res)
        all_lps.extend(lps)
        all_raw_confs.extend(rconfs)
        all_labels.extend(labs)

    kind = calibrator.get("kind", "temperature")
    if kind == "platt":
        a = float(calibrator["a"])
        b = float(calibrator["b"])
        cal_confs = [0.0 if lp <= -9.5 else _sigmoid(a * lp + b) for lp in all_lps]
    elif kind == "temperature":
        t_val = float(calibrator["T"])
        cal_confs = [
            0.0 if lp <= -9.5 else min(1.0, max(0.0, math.exp(max(lp, -10.0) / t_val)))
            for lp in all_lps
        ]
    else:
        cal_confs = list(all_raw_confs)

    raw_ece, raw_brier = _compute_ece_10bin(all_raw_confs, all_labels)
    cal_ece, cal_brier = _compute_ece_10bin(cal_confs, all_labels)
    return {
        "n_functions": len(all_labels),
        "raw_ece_10bin": round(raw_ece, 4),
        "raw_brier": round(raw_brier, 4),
        "calibrated_ece_10bin": round(cal_ece, 4),
        "calibrated_brier": round(cal_brier, 4),
        "calibrator": calibrator,
    }


def extract_field_probe_features(row: dict[str, Any]) -> list[float]:
    """Extract standardized field-level features for monotonic correctness & conformal gating."""
    pred_kind = str(row.get("pred_kind") or "data").lower()
    pred_ty = str(row.get("pred_ty") or "").strip().lower()
    has_obs = bool(
        row.get("has_deref_chain") or row.get("has_vtable_call") or row.get("has_float_op")
    )
    has_clues = (
        bool(row.get("has_string_or_api_clue"))
        or int(row.get("base_access_count") or 0) >= 3
    )
    is_vtbl_or_anon = (
        pred_kind == "vtbl"
        or (
            pred_kind == "ptr"
            and (pred_ty in {"void*", "void**", "unknown*"} or pred_ty.startswith("autostruct_"))
        )
    )
    is_float_obs = bool(row.get("has_float_op")) and pred_ty in {"float", "double"}
    has_interproc = bool(row.get("has_interproc_support"))
    return [
        float(row["field_mean_logprob"])
        if isinstance(row.get("field_mean_logprob"), (int, float))
        else -2.0,
        float(row["field_min_margin"])
        if isinstance(row.get("field_min_margin"), (int, float))
        else 0.0,
        1.0 if pred_kind in {"ptr", "vtbl"} else 0.0,
        1.0 if has_obs else 0.0,
        1.0 if bool(row.get("aligned_offset", True)) else 0.0,
        1.0 if has_clues else 0.0,
        1.0 if is_vtbl_or_anon else 0.0,
        1.0 if is_float_obs else 0.0,
        1.0 if has_interproc else 0.0,
    ]


def fit_field_correctness_probe(
    field_rows: list[dict[str, Any]],
    l2: float = 0.1,
    lr: float = 0.2,
    steps: int = 400,
) -> dict[str, Any]:
    """Fit a standardized non-negative L2 logistic regression field correctness probe."""
    d = len(FIELD_PROBE_FEATURES)
    if not field_rows:
        return {
            "feature_names": list(FIELD_PROBE_FEATURES),
            "feat_mean": [0.0] * d,
            "feat_std": [1.0] * d,
            "weights": [0.0] * d,
            "bias": 0.0,
            "val_brier": 0.0,
            "val_ece": 0.0,
            "val_aurc": 0.0,
        }

    xs = [extract_field_probe_features(r) for r in field_rows]
    ys = [1.0 if int(r.get("correct", 0)) > 0 else 0.0 for r in field_rows]
    n = len(xs)

    means = [sum(row[j] for row in xs) / n for j in range(d)]
    stds: list[float] = []
    for j in range(d):
        var = sum((row[j] - means[j]) ** 2 for row in xs) / n
        stds.append(math.sqrt(var) if var > 1e-12 else 1.0)

    x_std = [[(row[j] - means[j]) / stds[j] for j in range(d)] for row in xs]
    weights = [0.0] * d
    mean_y = sum(ys) / n
    clipped_p = min(0.999, max(0.001, mean_y))
    bias = math.log(clipped_p / (1.0 - clipped_p))

    if 0.0 < mean_y < 1.0:
        for _ in range(steps):
            grad_w = [l2 * weights[j] / n for j in range(d)]
            grad_b = 0.0
            for xi, yi in zip(x_std, ys, strict=True):
                z = bias + sum(wj * xij for wj, xij in zip(weights, xi, strict=True))
                pred = _sigmoid(max(-30.0, min(30.0, z)))
                err = pred - yi
                grad_b += err / n
                for j in range(d):
                    grad_w[j] += (err * xi[j]) / n
            for j in range(d):
                weights[j] = max(0.0, weights[j] - lr * grad_w[j])
            bias -= lr * grad_b

    probs = []
    for xi in x_std:
        z = bias + sum(wj * xij for wj, xij in zip(weights, xi, strict=True))
        probs.append(_sigmoid(max(-30.0, min(30.0, z))))

    val_ece, val_brier = _compute_ece_10bin(probs, ys)
    sel = compute_selective_prediction_metrics(probs, ys)
    return {
        "feature_names": list(FIELD_PROBE_FEATURES),
        "feat_mean": [round(m, 6) for m in means],
        "feat_std": [round(s, 6) for s in stds],
        "weights": [round(w, 6) for w in weights],
        "bias": round(bias, 6),
        "val_brier": round(val_brier, 4),
        "val_ece": round(val_ece, 4),
        "val_aurc": sel["aurc"],
    }


def predict_field_prob(row: dict[str, Any], probe: dict[str, Any]) -> float:
    """Predict calibrated field correctness probability using a fitted probe dict."""
    feats = extract_field_probe_features(row)
    weights = probe.get("weights") or [0.0] * len(feats)
    means = probe.get("feat_mean") or [0.0] * len(feats)
    stds = probe.get("feat_std") or [1.0] * len(feats)
    dim = min(len(feats), len(weights), len(means), len(stds))
    bias = float(probe.get("bias", 0.0))
    z = bias
    for xj, mj, sj, wj in zip(
        feats[:dim], means[:dim], stds[:dim], weights[:dim], strict=True
    ):
        std_val = float(sj) if float(sj) > 1e-12 else 1.0
        z += float(wj) * ((xj - float(mj)) / std_val)
    return _sigmoid(max(-30.0, min(30.0, z)))


def _binomial_cdf_le(k: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    log_p = math.log(p)
    log_q = math.log(1.0 - p)
    lg_n1 = math.lgamma(n + 1)
    total = 0.0
    for j in range(0, k + 1):
        log_term = lg_n1 - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * log_p + (n - j) * log_q
        if log_term > -745.0:
            total += math.exp(log_term)
    return min(1.0, total)


def _clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) Clopper-Pearson binomial upper confidence bound on k/n."""
    if n <= 0 or k >= n:
        return 1.0
    lo, hi = k / n, 1.0
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        if _binomial_cdf_le(k, n, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def solve_conformal_tau_apply(
    probs: list[float],
    labels: list[int],
    target_precision: float = 0.95,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Solve Split-Conformal tau_apply for precision >= target_precision."""
    n_total = len(probs)
    if n_total == 0 or n_total != len(labels):
        return {
            "tau_apply": 1.0,
            "target_precision": target_precision,
            "alpha": alpha,
            "val_precision": 0.0,
            "val_coverage": 0.0,
            "val_n_accepted": 0,
            "val_n_total": n_total,
            "err_upper_bound": 1.0,
            "guarantee_met": False,
        }

    candidates = sorted({0.0, 1.0, *(float(p) for p in probs)})
    best_guaranteed: dict[str, Any] | None = None
    best_empirical: dict[str, Any] | None = None
    best_fallback: dict[str, Any] | None = None

    for tau in candidates:
        acc_indices = [i for i, p in enumerate(probs) if p >= tau]
        n_acc = len(acc_indices)
        if n_acc == 0:
            continue
        errs = sum(1 for i in acc_indices if int(labels[i]) == 0)
        prec = (n_acc - errs) / n_acc
        cov = n_acc / n_total
        err_ub = _clopper_pearson_upper(errs, n_acc, alpha=alpha)
        rec = {
            "tau_apply": float(tau),
            "target_precision": target_precision,
            "alpha": alpha,
            "val_precision": round(prec, 4),
            "val_coverage": round(cov, 4),
            "val_n_accepted": n_acc,
            "val_n_total": n_total,
            "err_upper_bound": round(err_ub, 4),
            "guarantee_met": bool((1.0 - err_ub) >= target_precision),
        }
        if rec["guarantee_met"] and (
            best_guaranteed is None or n_acc > best_guaranteed["val_n_accepted"]
        ):
            best_guaranteed = rec
        if prec >= target_precision and (
            best_empirical is None or n_acc > best_empirical["val_n_accepted"]
        ):
            best_empirical = rec
        if best_fallback is None or (round(prec, 4), n_acc) > (
            best_fallback["val_precision"],
            best_fallback["val_n_accepted"],
        ):
            best_fallback = rec

    if best_guaranteed is not None:
        return best_guaranteed
    if best_empirical is not None:
        return best_empirical
    assert best_fallback is not None
    return best_fallback


def classify_calibration_bucket(split_name: str, meta: dict[str, Any] | None = None) -> str:
    """Map a split name or metadata dict into an architecture/language calibration regime."""
    nm = split_name.lower()
    arch = str((meta or {}).get("arch") or "").lower()
    lang = str((meta or {}).get("lang") or "").lower()
    bitness = (meta or {}).get("bitness")
    if "rust" in nm or lang == "rust":
        return "rust"
    if "arm64" in nm or "aarch64" in nm or "arm64" in arch or "aarch64" in arch:
        return "arm64"
    if "arm32" in nm or "thumb" in nm or arch == "arm32" or ("arm" in arch and bitness == 32):
        return "arm32"
    if "mips" in nm or "mips" in arch:
        return "mips32"
    if "ppc" in nm or "powerpc" in nm or "ppc" in arch or "powerpc" in arch:
        return "ppc32"
    if "riscv" in nm or "riscv" in arch:
        return "riscv"
    if (
        "x86_32" in nm
        or "_x86_" in nm
        or arch in {"x86", "i386", "x86_32"}
        or (bitness == 32 and arch in {"", "x86", "i386", "x86_32"})
    ):
        return "x86_32"
    return "x64"


def fit_multiarch_conformal(
    split_rows: dict[str, list[dict[str, Any]]],
    *,
    target_precision: float = 0.95,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Fit unified and per-regime Split-Conformal probes & tau_apply thresholds."""
    all_rows: list[dict[str, Any]] = []
    by_bucket: dict[str, list[dict[str, Any]]] = {b: [] for b in CALIBRATION_BUCKETS}
    for split_name in sorted(split_rows):
        rows = split_rows[split_name]
        all_rows.extend(rows)
        by_bucket[classify_calibration_bucket(split_name)].extend(rows)

    uni_probe = fit_field_correctness_probe(all_rows)
    uni_probs = [predict_field_prob(r, uni_probe) for r in all_rows]
    uni_labels = [1 if int(r.get("correct", 0)) > 0 else 0 for r in all_rows]
    uni_conf = solve_conformal_tau_apply(
        uni_probs, uni_labels, target_precision=target_precision, alpha=alpha
    )

    per_regime: dict[str, dict[str, Any]] = {}
    for bucket in CALIBRATION_BUCKETS:
        b_rows = by_bucket[bucket]
        if not b_rows:
            per_regime[bucket] = {"field_probe": uni_probe, "split_conformal": uni_conf}
            continue
        b_probe = fit_field_correctness_probe(b_rows)
        b_probs = [predict_field_prob(r, b_probe) for r in b_rows]
        b_labels = [1 if int(r.get("correct", 0)) > 0 else 0 for r in b_rows]
        b_conf = solve_conformal_tau_apply(
            b_probs, b_labels, target_precision=target_precision, alpha=alpha
        )
        per_regime[bucket] = {"field_probe": b_probe, "split_conformal": b_conf}

    return {
        "unified": {"field_probe": uni_probe, "split_conformal": uni_conf},
        "per_regime": per_regime,
    }


def predict_multiarch_prob_and_gate(
    row: dict[str, Any],
    split_name: str,
    bundle: dict[str, Any],
    *,
    mode: str = "per_regime",
) -> tuple[float, float, bool]:
    """Return `(prob, tau_apply, accepted)` using either unified or per-regime calibration."""
    if mode == "unified":
        entry = bundle["unified"]
    else:
        bucket = classify_calibration_bucket(split_name)
        entry = bundle.get("per_regime", {}).get(bucket) or bundle["unified"]
    prob = predict_field_prob(row, entry["field_probe"])
    tau = float(entry["split_conformal"]["tau_apply"])
    return prob, tau, prob >= tau
