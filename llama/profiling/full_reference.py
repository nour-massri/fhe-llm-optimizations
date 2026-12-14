"""Ordinary FP32 and approximate FP64 Llama references with global RoPE."""


def hidden(state, tokens, layers, params, eps, circuit=False):
    import torch
    import torch.nn.functional as F

    dtype = torch.float64 if circuit else torch.float32
    weight = lambda name: state[name].to(dtype)
    x = F.embedding(tokens, weight("tok_embeddings.weight"))
    length = len(tokens)
    frequency = params.precompute_freqs_cis(128, length, 500000.0, True)
    for layer in range(layers):
        prefix = f"layers.{layer}."
        y = normalize(x, layer, eps, circuit)
        y = y * weight(prefix + "attention_norm.weight")
        q = F.linear(y, weight(prefix + "attention.wq.weight")).reshape(length, 32, 128)
        k = F.linear(y, weight(prefix + "attention.wk.weight")).reshape(length, 8, 128)
        v = F.linear(y, weight(prefix + "attention.wv.weight")).reshape(length, 8, 128)

        def rotate(z):
            complex_z = torch.view_as_complex(z.reshape(length, -1, 64, 2).contiguous())
            return torch.view_as_real(complex_z * frequency[:, None]).flatten(-2)

        q = rotate(q).transpose(0, 1)
        k = rotate(k).transpose(0, 1)
        v = v.transpose(0, 1)
        if circuit:
            from clear_reference import attention
            matched, _ = attention(q.numpy(), k.numpy(), v.numpy(), length,
                                   stable=True, corrected_sign=True)
            attended = torch.from_numpy(matched)
        else:
            attended = F.scaled_dot_product_attention(q, k.repeat_interleave(4, dim=0),
                                                       v.repeat_interleave(4, dim=0), is_causal=True)
        x = x + F.linear(attended.transpose(0, 1).reshape(length, 4096),
                         weight(prefix + "attention.wo.weight"))
        y = normalize(x, layer, eps, circuit)
        y = y * weight(prefix + "ffn_norm.weight")
        activated = F.linear(y, weight(prefix + "feed_forward.w1.weight"))
        middle = approximate_silu(activated) if circuit else F.silu(activated)
        middle *= F.linear(y, weight(prefix + "feed_forward.w3.weight"))
        x = x + F.linear(middle, weight(prefix + "feed_forward.w2.weight"))
    return x


def normalize(x, layer, eps, circuit):
    import torch
    variance = x.square().mean(-1, keepdim=True) + eps
    if not circuit:
        return x * torch.rsqrt(variance)
    divisor = torch.full_like(variance, 2.0 if layer > 28 else 0.01)
    if 2 <= layer <= 28:
        divisor[0] = 2.0
    argument = variance / divisor
    y = 1 + (-0.2 - argument / 2) / 128
    for _ in range(7):
        y = y * y
    y = y * 2 + 0.2
    for _ in range(10):
        y = y * (3 - argument * y * y) / 2
    return x * y / torch.sqrt(divisor)


def approximate_silu(x):
    from clear_reference import f3, g3
    sign = lambda value: f3(f3(g3(g3(value))))
    s0, s1, s2 = [sign((x + offset) / 50) for offset in (8, 4, -4)]
    negative = -0.3067541139982155 - 0.0819767021525476 * x - 0.0055465625580307 * x.square()
    central = (0.0085064025895951 + 0.5 * x + 0.2281430841728270 * x.square()
               - 0.011113046708173 * x ** 4 + 0.0002743776353465 * x ** 6)
    return ((s0 - s1) * negative + (s1 - s2) * central + (s2 + 1) * x) / 2


def logits(state, hidden, eps):
    import torch
    import torch.nn.functional as F
    normalized = hidden.float() * torch.rsqrt(hidden.float().square().mean(-1, keepdim=True) + eps)
    normalized *= state["norm.weight"].float()
    return F.linear(normalized, state["output.weight"].float())
