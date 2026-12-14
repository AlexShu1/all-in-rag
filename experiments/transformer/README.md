# Transformer 核心性质实测

《Transformer 架构核心原理（图解与实测锚点）》脑图（见 `notes/agent/`）里的 E1–E7 来自本目录的
`transformer_probe.py`：用 torch 2.6.0 在 CPU 上验证七个最容易讲错的核心性质。

## 实验 vs 结论

| 编号 | 验证的性质 | 实测结果（results.log） |
|---|---|---|
| E1 | 缩放因子 1/√d_k | logits 标准差≈√d_k；不缩放时平均最大权重随 d_k 从 0.27 涨到 0.87（softmax 饱和），缩放后稳定 0.028 |
| E2 | 因果 mask | 未来位置权重恰为 0，每行和仍为 1 |
| E3 | 多头注意力等价 | 手写逐头注意力与 `F.scaled_dot_product_attention` 最大误差 3.05e-05（fp32） |
| E4 | RoPE 相对性 | 相对距离 5 时，绝对位置 (8,3)、(22,17)、(106,101) 的分数同为 -1.074636 |
| E5 | KV cache | 增量解码与全量重算误差 0.00e+00；KV 显存 128 KiB/token（32 层 × 8 KV 头 × 128 维 × fp16），32k 上下文 ≈ 4 GiB |
| E6 | 参数量公式 | 每层 12d²+2d 与 `nn.Module` 实际计数一致；FFN 占单层参数 66.5% |
| E7 | 置换等变 | 打乱输入顺序、输出按同序还原后与原输出误差 4.77e-07——自注意力天然不知道顺序 |

## 复现

```bash
~/miniconda3/envs/all-in-rag/bin/python -I transformer_probe.py > results.log
```

改参数玩：E1 换 d_k 列表；E5 换层数/KV 头数/dtype（fp32 翻倍）；E4 换旋转基数 10000（长距离衰减更快）。
