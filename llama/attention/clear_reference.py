"""FP64 references for the native/tiled circuit and exact causal attention."""

import numpy as np


def g3(x):
    x2 = x * x
    return x * (4589 + x2 * (-16577 + x2 * (25614 - 12860 * x2))) / 1024


def f3(x):
    x2 = x * x
    return x * (35 + x2 * (-35 + x2 * (21 - 5 * x2))) / 16


def maximum(a, b):
    difference = a - b
    sign = f3(f3(g3(g3(difference))))
    return (a + b + difference * sign) / 2


def reduce_maximum(values, compare=maximum):
    while values.shape[-1] > 1:
        paired = compare(values[..., 0:-1:2], values[..., 1::2])
        if values.shape[-1] % 2:
            paired = np.concatenate([paired, values[..., -1:]], axis=-1)
        values = paired
    return values[..., 0]


def attention(q, k, v, context, stable=False, reordered_max=False, inverse_steps=12,
              corrected_sign=False, *, self_fill=False):
    """Use global causal attention with the selected native polynomial reduction order."""
    q, k, v = (np.asarray(x, dtype=np.float64)[:, :context] for x in (q, k, v))
    k = np.repeat(k, 4, axis=0)
    v = np.repeat(v, 4, axis=0)
    from sign_reference import native_maximum
    compare = (lambda a, b: native_maximum(a, b, g3, f3)) if corrected_sign else maximum
    native = np.empty_like(q)
    exact = np.empty_like(q)
    for start in range(0, context, 128):
        count = min(128, context - start)
        end = min(context, start + 128)
        packed_keys = ((end + 127) // 128) * 128
        keys = np.pad(k[:, :end], ((0, 0), (0, packed_keys - end), (0, 0)))
        values = np.pad(v[:, :end], ((0, 0), (0, packed_keys - end), (0, 0)))
        scores = (q[:, start:start + count] @ keys.transpose(0, 2, 1)) / np.sqrt(128)
        if self_fill:
            rows = np.arange(count)
            future = np.arange(packed_keys)[None, :] > (start + rows)[:, None]
            scores = np.where(future, scores[:, rows, start + rows, None], scores)
        maxima = []
        indices = (np.arange(count)[:, None] + np.arange(128)[None]) % 128
        for tile in range(packed_keys // 128):
            local = scores[:, :, tile * 128:(tile + 1) * 128] / 80
            local = np.take_along_axis(local, indices[None], axis=-1)
            maxima.append(local if reordered_max else reduce_maximum(local, compare))
        row_maximum = reduce_maximum(np.stack(maxima, axis=-1), compare)
        if reordered_max:
            row_maximum = reduce_maximum(row_maximum, compare)
        shift = row_maximum * 80
        weights = 1 + (scores - shift[..., None]) / 128
        for _ in range(7):
            weights = weights * weights
        causal = np.arange(packed_keys)[None] <= np.arange(start, start + count)[:, None]
        causal[:, end:] = False
        tiles = packed_keys // 128
        weights *= causal[None] / (tiles if stable and tiles > 1 else 1)
        denominator = weights.sum(axis=-1, keepdims=True) / 2
        inverse_sqrt = np.full_like(denominator, 0.2)
        for _ in range(inverse_steps if stable and tiles > 1 else 6):
            inverse_sqrt = inverse_sqrt * (3 - denominator * inverse_sqrt * inverse_sqrt) / 2
        weights *= inverse_sqrt * inverse_sqrt / (2 * 1.0001)
        native[:, start:start + count] = weights @ values
        masked = np.where(causal[None], scores, -np.inf)
        exact_weights = np.exp(masked - masked.max(axis=-1, keepdims=True))
        exact_weights /= exact_weights.sum(axis=-1, keepdims=True)
        exact[:, start:start + count] = exact_weights @ values
    return native, exact


def residual(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    dtype = np.result_type(actual.dtype, expected.dtype, np.float64)
    actual, expected = actual.astype(dtype, copy=False), expected.astype(dtype, copy=False)
    return {
        "relative_l2": float(np.linalg.norm(actual - expected) / np.linalg.norm(expected)),
        "max_abs": float(np.max(abs(actual - expected))),
        "cosine": float(np.clip(np.vdot(actual.ravel(), expected.ravel()).real /
                                 (np.linalg.norm(actual) * np.linalg.norm(expected)), -1, 1)),
    }
