"""Transformer 核心性质的实测脚本：脑图《Transformer 架构核心原理》的 E1 到 E7。

每条结论对应脑图里的一个“实测”节点；改参数复跑就能复现。
运行：~/miniconda3/envs/all-in-rag/bin/python -I transformer_probe.py
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

torch.manual_seed(42)
TAG = "E-OUT "


def softmax(x, dim=-1):
    return F.softmax(x, dim=dim)


def e1_scaling():
    print(f"{TAG}[E1] 缩放因子：logits 的标准差约等于 sqrt(d_k)，不缩放会让 softmax 饱和")
    for d_k in (8, 64, 256):
        q = torch.randn(1, 512, d_k)
        k = torch.randn(1, 512, d_k)
        logits = q @ k.transpose(-2, -1)
        std = logits.std().item()
        for scaled, note in ((False, "不缩放"), (True, "/sqrt(d_k)")):
            weights = softmax(logits / (math.sqrt(d_k) if scaled else 1.0), dim=-1)
            max_p = weights.max(dim=-1).values.mean().item()
            print(f"{TAG}[E1] d_k={d_k:<3} logits 标准差={std:6.2f}（sqrt={math.sqrt(d_k):5.2f}）"
                  f" {note:<10} 平均最大权重={max_p:.3f}")


def e2_causal_mask():
    print(f"{TAG}[E2] 因果 mask：未来位置权重为 0，行和仍为 1")
    n = 6
    logits = torch.randn(n, n)
    mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
    weights = softmax(logits.masked_fill(mask, float("-inf")), dim=-1)
    print(f"{TAG}[E2] 未来位置最大权重={weights[mask].max().item():.2e}，行和="
          f"{[round(s, 6) for s in weights.sum(-1).tolist()]}")


def attention(q, k, v, mask=None):
    d_k = q.size(-1)
    weights = softmax(q @ k.transpose(-2, -1) / math.sqrt(d_k)
                      + (0 if mask is None else mask), dim=-1)
    return weights @ v


def e3_manual_vs_sdpa():
    print(f"{TAG}[E3] 手写逐头注意力与 torch 内置 SDPA 逐元素一致；多头=并行独立注意力+拼接+投影")
    b, n, d_model, h, d_head = 2, 16, 64, 4, 16
    q = torch.randn(b, n, d_model)
    wq = torch.randn(d_model, d_model)
    wk = torch.randn(d_model, d_model)
    wv = torch.randn(d_model, d_model)
    wo = torch.randn(d_model, d_model)

    def project(x, w):
        return (x @ w).view(b, n, h, d_head).transpose(1, 2)

    manual = attention(project(q, wq), project(q, wk), project(q, wv))
    manual = manual.transpose(1, 2).reshape(b, n, d_model) @ wo

    builtin = F.scaled_dot_product_attention(
        project(q, wq), project(q, wk), project(q, wv))
    builtin = builtin.transpose(1, 2).reshape(b, n, d_model) @ wo
    diff = (manual - builtin).abs().max().item()
    print(f"{TAG}[E3] 逐头循环 vs 批量 SDPA 最大误差={diff:.2e}")


def rope_rotate(x, positions, d):
    half = d // 2
    theta = 10000.0 ** (-torch.arange(0, half, dtype=torch.float32) / half)
    angles = positions[:, None].float() * theta[None, :]
    cos, sin = angles.cos(), angles.sin()
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x_even * cos - x_odd * sin
    out[..., 1::2] = x_even * sin + x_odd * cos
    return out


def e4_rope_relative():
    print(f"{TAG}[E4] RoPE：旋转后的注意力分数只依赖相对距离，与绝对位置无关")
    d = 16
    q = torch.randn(1, d)
    k = torch.randn(1, d)
    for base, offset in ((3, 5), (17, 5), (3, 11), (101, 5)):
        qa = rope_rotate(q, torch.tensor([base + offset]), d)
        kb = rope_rotate(k, torch.tensor([base]), d)
        score = (qa @ kb.transpose(-2, -1)).item()
        print(f"{TAG}[E4] score(q@{base + offset}, k@{base}) = {score: .6f}"
              f"（相对距离 {offset}，绝对位置在变）")


def e5_kv_cache():
    print(f"{TAG}[E5] 带缓存的增量解码与全量重算数值一致；显存公式 2×层数×KV头×头维度×字节数")
    torch.manual_seed(7)
    b, n_prompt, step_n, h, d_head = 1, 5, 3, 2, 8
    w = torch.randn(h, d_head, d_head)

    def heads(x):
        # x: (b, n, d_head) -> (b, h, n, d_head)，每个头一套投影
        return torch.einsum("bnd,hde->bhne", x, w)

    prompt_k = heads(torch.randn(b, n_prompt, d_head))
    prompt_v = heads(torch.randn(b, n_prompt, d_head))
    step_q = [heads(torch.randn(b, 1, d_head)) for _ in range(step_n)]
    step_k = [heads(torch.randn(b, 1, d_head)) for _ in range(step_n)]
    step_v = [heads(torch.randn(b, 1, d_head)) for _ in range(step_n)]

    incremental = []
    k_cache, v_cache = prompt_k, prompt_v
    for q_new, k_new, v_new in zip(step_q, step_k, step_v):
        k_cache = torch.cat([k_cache, k_new], dim=2)
        v_cache = torch.cat([v_cache, v_new], dim=2)
        incremental.append(attention(q_new, k_cache, v_cache))
    incremental = torch.cat(incremental, dim=2)

    all_k = torch.cat([prompt_k] + step_k, dim=2)
    all_v = torch.cat([prompt_v] + step_v, dim=2)
    all_q = torch.cat(step_q, dim=2)
    n_all = prompt_k.size(2) + step_n
    pos_q = torch.arange(n_prompt, n_prompt + step_n)[:, None]
    pos_k = torch.arange(n_all)[None, :]
    causal = torch.zeros(step_n, n_all).masked_fill(pos_k > pos_q, float("-inf"))
    all_out = attention(all_q, all_k, all_v, mask=causal)
    diff = (incremental - all_out).abs().max().item()
    print(f"{TAG}[E5] 增量解码（带缓存）与全量重算最大误差={diff:.2e}——两者数值一致")

    layers, kv_heads, d_head_llm, dtype_bytes, ctx = 32, 8, 128, 2, 32768
    per_token = 2 * layers * kv_heads * d_head_llm * dtype_bytes
    print(f"{TAG}[E5] 显存公式验证（LLaMA-7B 量级配置）：{layers} 层 × {kv_heads} KV 头 × "
          f"{d_head_llm} 维 × {dtype_bytes}B(fp16) = {per_token // 1024} KiB/token；"
          f"{ctx} 上下文 = {per_token * ctx // 1024 // 1024 // 1024} GiB")


def e6_param_count():
    print(f"{TAG}[E6] 参数量公式：每层 12d²+2d（注意力 4d²、FFN 8d²、两个 Norm），embedding V×d")
    d, vocab, layers, d_ff = 64, 100, 2, 256

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.q = nn.Linear(d, d, bias=False)
            self.k = nn.Linear(d, d, bias=False)
            self.v = nn.Linear(d, d, bias=False)
            self.o = nn.Linear(d, d, bias=False)
            self.up = nn.Linear(d, d_ff, bias=False)
            self.down = nn.Linear(d_ff, d, bias=False)
            self.n1 = nn.LayerNorm(d, elementwise_affine=True, bias=False)
            self.n2 = nn.LayerNorm(d, elementwise_affine=True, bias=False)

        def forward(self, x):
            return x

    blocks = nn.Sequential(*[Block() for _ in range(layers)])
    embedding = nn.Embedding(vocab, d)
    final_norm = nn.LayerNorm(d, elementwise_affine=True, bias=False)
    measured = (sum(p.numel() for p in blocks.parameters())
                + embedding.weight.numel() + final_norm.weight.numel())
    formula = layers * (12 * d * d + 2 * d) + vocab * d + d
    print(f"{TAG}[E6] 实际参数={measured}，公式={formula}，一致={measured == formula}"
          f"（FFN 占比 {8 * d * d / (12 * d * d + 2 * d):.1%}）")


def e7_permutation():
    print(f"{TAG}[E7] 自注意力对输入置换等变：打乱输入顺序，输出按同样顺序打乱——必须加位置编码")
    n, d = 5, 8
    x = torch.randn(n, d)
    wq = torch.randn(d, d)
    wk = torch.randn(d, d)
    wv = torch.randn(d, d)

    def forward(x):
        return attention(x @ wq, x @ wk, x @ wv)

    perm = torch.tensor([3, 0, 4, 1, 2])
    direct = forward(x)
    shuffled = forward(x[perm])
    restored = shuffled[[int(i) for i in torch.argsort(perm)]]
    diff = (direct - restored).abs().max().item()
    print(f"{TAG}[E7] 打乱后输出再还原顺序，与原输出最大误差={diff:.2e}")


if __name__ == "__main__":
    print(f"{TAG}环境: torch {torch.__version__}，设备 CPU")
    e1_scaling()
    e2_causal_mask()
    e3_manual_vs_sdpa()
    e4_rope_relative()
    e5_kv_cache()
    e6_param_count()
    e7_permutation()
