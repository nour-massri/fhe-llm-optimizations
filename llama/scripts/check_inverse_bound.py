"""Reproduce the conditional ideal-arithmetic self-fill inverse bound.

The bound assumes at most 16 causal tiles, an eligible logit diameter of
at most 80 and unchanged mask scaling. See results/eligible.json.

The bound covers twelve steps in ideal arithmetic. It does not cover the
six-step first tile or bound encrypted error.
"""

import argparse
from fractions import Fraction
import json
from math import inf, nextafter

from mpmath import iv


CRITICAL = (
    (Fraction(36660504, 10**8), Fraction(36660506, 10**8)),
    (Fraction(67484069, 10**8), Fraction(67484072, 10**8)),
    (Fraction(91261964, 10**8), Fraction(91261967, 10**8)),
)


def derivative(x):
    t = x * x
    return 4589 + t * (-49731 + t * (128070 - 90020 * t))


def g(x):
    t = x * x
    return x * (4589 + t * (-16577 + t * (25614 - 12860 * t))) / 1024


def f(x):
    t = x * x
    return x * (35 + t * (-35 + t * (21 - 5 * t))) / 16


def interval_fraction(x):
    return iv.mpf(x.numerator) / x.denominator


def down(value):
    return nextafter(float(value), -inf)


def up(value):
    return nextafter(float(value), inf)


def critical_intervals():
    # The derivative is cubic in x². Three disjoint positive sign-changing
    # brackets certify that the list exhausts all stationary points on (0,1).
    verified = []
    for low, high in CRITICAL:
        assert derivative(low) * derivative(high) < 0
        interval = g(iv.mpf([interval_fraction(low).a, interval_fraction(high).b]))
        verified.append((down(interval_fraction(low).a), up(interval_fraction(high).b),
                         down(interval.a), up(interval.b)))
    assert all(0 < gl <= gh < 1 for _, _, gl, gh in verified)
    return verified


def monotone_g_range(left, right, extrema):
    a, b = g(iv.mpf(left)), g(iv.mpf(right))
    low = min(down(a.a), down(b.a))
    high = max(up(a.b), up(b.b))
    for x0, x1, z0, z1 in extrema:
        if x0 <= right and x1 >= left:
            low, high = min(low, z0), max(high, z1)
    return max(0, low), min(1, high)


def exp_envelopes(interval_count, extrema):
    positive, negative = [], []
    for index in range(interval_count):
        left, right = index / interval_count, (index + 1) / interval_count
        g0 = monotone_g_range(left, right, extrema)
        g1 = monotone_g_range(*g0, extrema)
        # f is monotone on [0,1]. Both endpoint intervals are rounded out.
        sl = f(f(iv.mpf(g1[0])) * 10 / 11).a
        sh = f(f(iv.mpf(g1[1])) * 10 / 11).b
        s = iv.mpf([max(0, sl), min(1, sh)])
        x = iv.mpf([left, right])
        positive.append(up(iv.exp(40 * x * (1 - s)).b))
        negative.append(up(iv.exp(-40 * x * (1 + s)).b))
    return list(zip(positive, negative))


def upper_sum(left, right):
    return nextafter(left + right, inf)


def upper_product(left, right):
    return nextafter(left * right, inf)


def tree_values(merge):
    values = []
    for p in range(1, 17):
        stage = [1.0] * p
        while len(stage) > 1:
            pairs = [merge(a, b) for a, b in zip(stage[::2], stage[1::2])]
            stage = pairs + stage[2 * (len(stage) // 2):]
        values.append(stage[0])
    return values


def residual_bound(lower, upper, steps):
    d0, d1 = Fraction(lower), Fraction(upper)
    e_min, e_max = 1 - d1 / 25, 1 - d0 / 25
    assert -2 < e_min <= e_max < 1
    update = lambda z: z * z * (3 + z) / 4
    # Exact first update with the extremum proven at one of these endpoints.
    # Directed interval recurrence after that avoids huge exact denominators.
    e = interval_fraction(max(update(e_min), update(e_max))).b
    for _ in range(steps - 1):
        e = update(e).b
    return up(e)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=argparse.FileType("w"), default="-")
    args = parser.parse_args()
    iv.dps = 40
    extrema = critical_intervals()
    assert g(Fraction(0)) == 0 and g(Fraction(1)) == Fraction(383, 512)

    intervals = 8192  # Exactly representable dyadic boundaries.
    envelopes = exp_envelopes(intervals, extrema)
    split = intervals // 64
    assert max(upper_sum(a, b) for a, b in envelopes[split:]) <= 2
    # Below 1/64, g(g(x)) >= (4.2**2)*x and is at most 0.32.
    # f(u) >= 1.9*u on this interval, and the final f input is below 2/3,
    # where f(u) >= u. Thus S(x) >= 20*x, which with log cosh(t) <= t²/2
    # for t=40*x proves the same equal-mass inequality near zero.

    def merge(left, right):
        if left == right:
            return 2 * left
        return max(max(upper_sum(upper_product(left, a), upper_product(right, b)),
                       upper_sum(upper_product(right, a), upper_product(left, b)))
                   for a, b in envelopes)

    bounds = []
    for tiles, envelope in enumerate(tree_values(merge), 1):
        # The seven equal-mass within-tile rounds contribute a factor 128.
        # Each score's polynomial exponential is bounded above by exp; the
        # maximum eligible lane contributes at least one. D includes 1/(2p).
        denominator_upper = up(upper_product(128, envelope) / (2 * tiles))
        lower = Fraction(1, 2 * tiles)
        bounds.append({"tiles": tiles, "D_upper": denominator_upper,
                       "relative_defect_upper": residual_bound(lower, denominator_upper, 12)})

    report = {
        "scope": "Conditional ideal arithmetic only. Does not bound encrypted error",
        "sign": "f(f(g(g(x)))/1.1)",
        "maximum_eligible_logit_diameter": 80,
        "maximum_tiles": 16,
        "native_mask_gain": 1,
        "inverse_steps": 12,
        "maximum_denominator": max(row["D_upper"] for row in bounds),
        "maximum_relative_reciprocal_defect_after_12_steps": max(row["relative_defect_upper"] for row in bounds),
        "bounds": bounds,
    }
    print(json.dumps(report, indent=2), file=args.output)


if __name__ == "__main__":
    main()
