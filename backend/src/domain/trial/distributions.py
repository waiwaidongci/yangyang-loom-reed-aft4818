"""Lifetime distributions submitted by the competing reed-life model versions.

A sealed prediction is a parameterised survival distribution for a reed's time
to its first recorded burr.  Each reed contributes one negative log-likelihood
term:

* exact burr event at t   -> ``-log f(t)``
* right-censored at t     -> ``-log S(t)`` (still burr-free at t)

The round metric is the mean of those terms over the shared blind batch; the
version with the lower mean wins, an exact tie is a draw.
"""

import math
from collections.abc import Mapping

SUPPORTED = ("weibull", "exponential", "lognormal")
_LOG_2PI = math.log(2.0 * math.pi)
_SQRT2 = math.sqrt(2.0)
_EXP_LIMIT = 700.0


def _finite_number(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number.")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")
    return value


def _positive(name, value):
    value = _finite_number(name, value)
    if value <= 0:
        raise ValueError(f"{name} must be strictly positive.")
    return value


def validate_params(params) -> dict:
    """Validate one sealed prediction and return a normalised params dict."""
    if not isinstance(params, Mapping):
        raise ValueError("Prediction params must be an object.")
    distribution = params.get("distribution")
    if distribution not in SUPPORTED:
        raise ValueError(f"Unsupported distribution {distribution!r}; choose one of {', '.join(SUPPORTED)}.")
    if distribution == "weibull":
        if set(params) != {"distribution", "scale", "shape"}:
            raise ValueError("Weibull params require exactly: distribution, scale, shape.")
        return {
            "distribution": distribution,
            "scale": _positive("scale", params["scale"]),
            "shape": _positive("shape", params["shape"]),
        }
    if distribution == "exponential":
        if set(params) != {"distribution", "rate"}:
            raise ValueError("Exponential params require exactly: distribution, rate.")
        return {"distribution": distribution, "rate": _positive("rate", params["rate"])}
    if set(params) != {"distribution", "mu", "sigma"}:
        raise ValueError("Lognormal params require exactly: distribution, mu, sigma.")
    return {
        "distribution": distribution,
        "mu": _finite_number("mu", params["mu"]),
        "sigma": _positive("sigma", params["sigma"]),
    }


def _log_erfc(x: float) -> float:
    """log(erfc(x)) with an asymptotic fallback when erfc underflows to zero."""
    value = math.erfc(x)
    if value > 0.0:
        return math.log(value)
    # erfc(x) ~ exp(-x^2) / (x * sqrt(pi)) for large positive x.
    return -x * x - math.log(x * math.sqrt(math.pi))


def nll(params: Mapping, hours: float, burr_found: int) -> float:
    """Negative log-likelihood contribution of one reed outcome."""
    if isinstance(hours, bool) or not isinstance(hours, (int, float)):
        raise ValueError("hours must be a number.")
    t = float(hours)
    if t <= 0 or not math.isfinite(t):
        raise ValueError("hours must be a finite positive number.")
    distribution = params["distribution"]

    if distribution == "weibull":
        scale, shape = float(params["scale"]), float(params["shape"])
        log_z = math.log(t) - math.log(scale)
        log_hazard = shape * log_z
        cumulative_hazard = math.exp(log_hazard) if log_hazard <= _EXP_LIMIT else math.inf
        if burr_found:
            # f(t) = (shape / scale) * z^(shape - 1) * exp(-z^shape)
            return cumulative_hazard - math.log(shape / scale) - (shape - 1.0) * log_z
        return cumulative_hazard

    if distribution == "exponential":
        rate = float(params["rate"])
        hazard = rate * t
        if hazard > 1e300:
            hazard = math.inf
        if burr_found:
            return hazard - math.log(rate)
        return hazard

    # lognormal: log(T) ~ N(mu, sigma^2)
    mu, sigma = float(params["mu"]), float(params["sigma"])
    z = (math.log(t) - mu) / sigma
    if burr_found:
        return 0.5 * _LOG_2PI + math.log(sigma) + math.log(t) + 0.5 * z * z
    # S(t) = 0.5 * erfc(z / sqrt(2))
    return math.log(2.0) - _log_erfc(z / _SQRT2)
