"""Length-safe extension of Cerium's inverse-square-root primitive."""

import math


def build(llama, x, steps=12):
    prefix = "softmax_long"
    y = llama.PlaintextInput(f"{prefix}_isqrt_zeroPt2", 56, 10, scalar=True)
    for i in range(steps):
        if i == 0:
            squared = llama.PlaintextInput(f"{prefix}_isqrt_zeroPt04", 56, y.level() - 2, scalar=True)
        else:
            squared = (y * y).relinearize().doubleRescale()
        a, b = x, y
        while a.level() > b.level() + 2:
            a = a.modswitch()
        a *= llama.PlaintextInput(f"{prefix}_isqrt_xrescale_{i}", 56, a.level(), scalar=True)
        a = a.doubleRescale()
        product = a * b
        if i:
            product = product.relinearize()
        product = product.doubleRescale() * squared
        if i:
            product = product.relinearize()
        scale = llama.PlaintextInput(f"{prefix}_isqrt_yrescale_{i}", 112 if i == 0 else 56,
                                    y.level(), scalar=True)
        b = scale if i == 0 else y * scale
        b = b.modswitch().modswitch()
        y = b - product
        y = (y + y.conjugate()).doubleRescale()
        if y.level() == 2:
            y = llama.bootstrap(y, "b35", 10 if i == steps - 1 else 8)
    y *= llama.PlaintextInput(f"{prefix}_isqrt_y_bootstrap_sf", 0, y.level(), scalar=True)
    return y


def inputs(native, steps=12):
    p = native.Primes
    prefix = "softmax_long"
    x_scale = p[13] * p[12]
    y_scale = p[9] * p[8]
    final_scale = math.sqrt(p[11] * p[10] * p[7] * p[6])
    result = {f"{prefix}_isqrt_zeroPt2": (0.2, y_scale)}
    y_level = 10
    bootstrap_divisor = 1 << 10
    for i in range(steps):
        squared_scale = y_scale * y_scale / (p[y_level - 1] * p[y_level - 2])
        squared_level = y_level - 2
        if i == 0:
            result[f"{prefix}_isqrt_zeroPt04"] = (0.04, squared_scale)
        if i == steps - 1:
            next_scale = final_scale / bootstrap_divisor
        elif y_level == 6:
            next_scale = p[9] * p[8] / bootstrap_divisor
        else:
            next_scale = p[squared_level - 3] * p[squared_level - 4] / bootstrap_divisor
        next_scale *= p[squared_level - 1] * p[squared_level - 2]
        x_factor = next_scale * p[y_level + 1] * p[y_level] * p[y_level - 1] * p[y_level - 2]
        x_factor /= squared_scale * y_scale * x_scale
        y_factor = next_scale / y_scale
        result[f"{prefix}_isqrt_xrescale_{i}"] = (0.5, x_factor / 2)
        result[f"{prefix}_isqrt_yrescale_{i}"] = (
            (0.2 * 1.5, y_scale * y_factor / 2) if i == 0 else (1.5, y_factor / 2)
        )
        y_scale = next_scale / (p[squared_level - 1] * p[squared_level - 2])
        y_level = 10 if y_level == 6 else squared_level - 2
    result[f"{prefix}_isqrt_y_bootstrap_sf"] = (1, bootstrap_divisor)
    return result
