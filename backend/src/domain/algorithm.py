"""Weibull accelerated-failure-time regression of time to a recorded reed burr."""

import numpy as np
from scipy.optimize import minimize
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.domain.numeric import matrix, number


INPUTS = ("density_teeth_cm", "abrasive_yarn_pct", "beatups_per_minute")
SEED = 6230
HOURS_SCALE = 500.0


def outcome(rows):
    log_times = np.log(np.asarray([row["run_hours"] for row in rows]) / HOURS_SCALE)
    event = np.asarray([row["burr_found"] for row in rows], dtype=float)
    return log_times, event


def negative_likelihood(coefficients, design, log_times, event):
    shape = np.exp(coefficients[-1])
    log_size = np.einsum("ij,j->i", design, coefficients[:-1])
    adjusted = shape * (log_times - log_size)
    cumulative_hazard = np.exp(adjusted)
    losses = cumulative_hazard - event * (coefficients[-1] + adjusted - log_times)
    hazard_error = cumulative_hazard - event
    regression_gradient = np.einsum("i,ij->j", -shape * hazard_error, design) / len(event)
    shape_gradient = np.mean(hazard_error * adjusted - event)
    return np.mean(losses), np.append(regression_gradient, shape_gradient)


def fit(design, rows):
    log_times, event = outcome(rows)
    bounds = [(-5, 5)] + [(-1.25, 1.25)] * (design.shape[1] - 1) + [(-1.4, 1)]
    initial = np.zeros(len(bounds))
    initial[0] = np.clip(np.median(log_times), -4.5, 4.5)
    result = minimize(negative_likelihood, initial, args=(design, log_times, event), jac=True,
                      bounds=bounds, method="L-BFGS-B")
    if not result.success or not np.all(np.isfinite(result.x)):
        raise ValueError("The censored lifetime fit did not converge.")
    return result.x


def predictors(rows, scaler):
    raw = matrix(rows, INPUTS)
    values = scaler.transform(raw)
    return np.column_stack((np.ones(len(rows)), np.clip(values, -5, 5)))


def fit_scaler(rows):
    return StandardScaler().fit(matrix(rows, INPUTS))


def evaluate(rows, params):
    ordered = sorted(rows, key=lambda row: row["id"])
    historical = [row for row in ordered if row["study_record"]]
    active = [row for row in ordered if not row["study_record"]]
    if min(np.bincount([row["burr_found"] for row in historical], minlength=2)) < 12:
        raise ValueError("Provide at least 12 observed burrs and 12 right-censored reed studies.")
    if any(row["burr_found"] for row in active):
        raise ValueError("Active reeds must be burr-free as of their current run_hours.")
    train, test = train_test_split(historical, test_size=.25, random_state=SEED,
                                   stratify=[row["burr_found"] for row in historical])
    scaler = fit_scaler(train)
    coefficients = fit(predictors(train, scaler), train)
    base = fit(np.ones((len(train), 1)), train)
    test_times, test_events = outcome(test)
    test_loss = negative_likelihood(coefficients, predictors(test, scaler), test_times, test_events)[0]
    base_loss = negative_likelihood(base, np.ones((len(test), 1)), test_times, test_events)[0]

    if active:
        scaler = fit_scaler(historical)
        coefficients = fit(predictors(historical, scaler), historical)
    fit_rows = historical if active else train
    if not active:
        candidates = [row for row in test if not row["burr_found"]]
    else:
        candidates = active
    log_scale = np.einsum("ij,j->i", predictors(candidates, scaler), coefficients[:-1])
    shape = np.exp(coefficients[-1])
    support = matrix(fit_rows, INPUTS)
    low, high = support.min(axis=0), support.max(axis=0)
    records = []
    for row, scale, vector in zip(candidates, HOURS_SCALE * np.exp(log_scale), matrix(candidates, INPUTS)):
        elapsed = row["run_hours"]
        hazard_today = (elapsed / scale) ** shape
        hazard_soon = ((elapsed + params.forecast_hours) / scale) ** shape
        risk = -np.expm1(hazard_today - hazard_soon)
        median_left = scale * (hazard_today + np.log(2)) ** (1 / shape) - elapsed
        out_of_range = bool(np.any((vector < low) | (vector > high)))
        records.append({
            "id": row["id"], "loom": row["loom"], "run_hours": elapsed, "needs_by_hours": row["needs_by_hours"],
            "conditional_burr_probability": number(risk), "conditional_median_hours_left": number(median_left),
            "review": out_of_range,
        })
    return {
        "metrics": {"holdout_censored_nll_gain": number(base_loss - test_loss),
                    "holdout_censored_nll": number(test_loss), "holdout_baseline_nll": number(base_loss)},
        "diagnostics": {"right_censored_holdout_rows": int(np.sum(test_events == 0)), "holdout_rows": len(test),
                        "forecast_hours": params.forecast_hours, "weibull_shape": number(shape),
                        "release_source": "active" if active else "censored-holdout-replay"},
        "records": records,
    }
