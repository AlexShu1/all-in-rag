import torch
from visual_bge.visual_bge.modeling import Visualized_BGE

model = Visualized_BGE(model_name_bge="BAAI/bge-base-en-v1.5",
                      #Visual BGE的预训练权重文件，包含视觉编码器参数。
                      model_weight="../../models/bge/Visualized_base_en_v1.5.pth")
model.eval()

# 混合检索
# 两路并行召回，再融合排序：
#
# query ──┬─ BM25 召回 Top-K1 ──┐
#         │                      ├─ 融合（RRF / 加权）─ 可选 rerank ─ 最终 Top-N
#         └─ 向量召回 Top-K2 ────┘
# 融合常用 RRF（Reciprocal Rank Fusion），不用对齐两路分数量纲：
#
# score(d) = Σ  1 / (k + rank_i(d))    k 通常取 60
# 只看排名不看原始分，实现简单、效果稳健。另一条路是对各路分数做 min-max 归一后加权（权重需调参）。
# 检索网关 Service 并行调两路（向量库 + ES），在 Service 层做 RRF 融合与 rerank 调用，对上层暴露统一接口。

# Milvus 2.4+、Qdrant、Vespa 提供了统一混合检索接口，从业务代码看好像“只调了一次查库”，
# 但引擎内部跑的还是双路召回 + 融合。
# 1.查一次 Dense 索引拿 Top-K1；
# 2.查一次 Sparse 索引拿 Top-K2；
# 3.做融合（RRF 或加权和）。

# BGE-M3 干掉的是“多模型 / 分词器维护成本”，不是“双路召回架构”；在非强精确编码场景下，
# 它可以用“单模型双路（Dense + Learned Sparse）”替代传统的“Embedding + BM25”。

# 嵌入模型训练原理：现代嵌入模型的核心通常是 Transformer 的编码器（Encoder）部分，BERT 就是其中的典型代表。
# 它通过堆叠多个 Transformer Encoder 层来构建一个深度的双向表示学习网络。
# 1.主要训练任务
# 掩码语言模型 (Masked Language Model, MLM)：使用[Mask]遮住真实数据, 不断使用其余数据探测
# 下一句预测 (Next Sentence Prediction, NSP)
# 2.效果增强策略
# 度量学习 (Metric Learning) ：思想：直接以“相似度”作为优化目标。
# 对比学习 (Contrastive Learning) ：思想：在向量空间中，将相似的样本“拉近”，将不相似的样本“推远”。


# OpenAI 的 CLIP模型【多模态模型】
# 多模态模型定义：它采用**双编码器架构 (Dual-Encoder Architecture)**，包含一个图像编码器和一个文本编码器，
# 分别将图像和文本映射到同一个共享的向量空间中。
# 实现：通过对比学习策略，最大化正确图文对的向量相似度，同时最小化所有错误配对的相似度。
# 模型从海量数据中学会了将语义相关的图像和文本在向量空间中拉近。
# 这种大规模的对比学习赋予了 CLIP 有效的零样本（Zero-shot）识别能力。

# Embedding Model：Model选型的时候，需要根据场景选型。
# 工业场景中, 并不是选择一个大而全支持所有类型的Model; 而是，把不同类型的数据都清洗为文本，统一构建在文本Model中。
# 模态	转换手段	                                                落地产物
# 语音	ASR（Whisper / Paraformer），带时间戳	                    文本 chunk
# 视频	音轨 ASR + 关键帧 OCR（字幕/课件）+ VLM 生成 caption	    文本 chunk
# 图像	VLM caption（描述性场景才需要）	                        文本 chunk
# 优点：整个系统只有一个文本向量空间，前面聊的混合检索、rerank、分块策略全部照用；可解释（“因为第 14 分钟说了 XX 所以命中”）。
# 缺点：有信息损失——语音里的语调/情绪、音乐、爆炸声、狗叫这类“非语言语义”ASR 抓不到。
# 补一路专用声学/视觉向量（覆盖 ASR 的盲区）
# 对 ASR 抓不到的声学内容，补 CLAP（音频↔文本对齐）；对视觉细节，保留 CLIP/SigLIP/BGE-VL 关键帧向量。

text_source = "这是一只狗"
with torch.no_grad():
    text_emb = model.encode(text=text_source)
    img_emb_1 = model.encode(image="../../data/C3/imgs/datawhale01.png")
    # text 参数是用来描述图片的, 若强制修改了text，目前, 没有发现会直接忽略图片解析出来的真实内容
    # 依然是以图片为基准.
    multi_emb_1 = model.encode(image="../../data/C3/imgs/datawhale01.png", text=text_source)
    img_emb_2 = model.encode(image="../../data/C3/imgs/datawhale02.png")
    multi_emb_2 = model.encode(image="../../data/C3/imgs/datawhale02.png", text=text_source)

# 计算相似度
sim_1 = img_emb_1 @ img_emb_2.T
sim_2 = img_emb_1 @ multi_emb_1.T
# 所以 图片描述指定的是错误的, 所以最后给出来的向量相似度很大0.5
sim_3 = text_emb @ multi_emb_1.T
sim_4 = multi_emb_1 @ multi_emb_2.T

print("=== 相似度计算结果 ===")
print(f"纯图像 vs 纯图像: {sim_1}")
print(f"图文结合1 vs 纯图像: {sim_2}")
print(f"图文结合1 vs 纯文本: {sim_3}")
print(f"图文结合1 vs 图文结合2: {sim_4}")

# 向量信息分析
print("\n=== 嵌入向量信息 ===")
print(f"多模态向量维度: {multi_emb_1.shape}")
print(f"图像向量维度: {img_emb_1.shape}")
print(f"多模态向量示例 (前10个元素): {multi_emb_1[0][:10]}")
print(f"图像向量示例 (前10个元素):   {img_emb_1[0][:10]}")
