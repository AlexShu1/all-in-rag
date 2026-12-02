from langchain_experimental.text_splitter import SemanticChunker
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import TextLoader

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-zh-v1.5",
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)

# 语义化分割
# 实现步骤
# 1.句子分割：首先，使用标准的句子分割规则（例如，基于句号、问号、感叹号）将输入文本拆分成一个句子列表。
# 2.上下文感知嵌入：该分块器不是对每个句子独立进行嵌入，而是通过 buffer_size 参数（默认为1）来捕捉上下文信息。
# 对于列表中的每一个句子，这种方法会将其与前后各 buffer_size 个句子组合起来，然后对这个临时的、更长的组合文本进行嵌入。
# 3.计算语义距离：计算每对相邻句子的嵌入向量之间的余弦距离。
# 4.识别断点： 会分析所有计算出的距离值，并根据一个统计方法（默认为 percentile）来确定一个动态阈值。
# 例如，它可能会将所有距离中第95百分位的值作为切分阈值。所有距离大于此阈值的点，都被识别为语义上的“断点”。
# 5.合并成块：最后，根据识别出的所有断点位置，将原始的句子序列进行切分，并将每个切分后的部分内的所有句子合并起来，形成一个最终的、语义连贯的文本块。

# 归一化：
# 1.文本归一化：（tokenizer 的 normalizer 组件）：进模型前对字符的处理
# 1.1 四个层次
# 字节层	不可见/控制字符清理；
# Unicode 层	一形多码、兼容字符	NFC/NFKC、全角→半角；
# 语言层	同义书写形态	简繁转换（为↔爲）、大小写
# 业务层	领域口径	日期格式统一、金额/单位、型号别名、中英文数字

# 经验：
# 去重、检索、聚类场景 → 倾向激进（NFKC、简繁统一），召回优先
# 生成、存档场景 → 倾向保守（NFC 即可），保留原文
# 中文场景的默认安全线：字节层清理 + NFC；全角数字/字母按需折叠；别动全角标点（前面讲过，NFKC 会把 ，折成 , 而 。不动，造成风格分裂）
# ***：入库和查询必须走同一套管道。文档做了简繁转换而查询没做，检索直接掉召回——这是 RAG 质量问题的常见根因
# ***：落到实操就是三句话：入库与查询同一管道；模型已做的归一化别重复做、模型没做的（如生僻字治理）你来做且两侧一致；
# ***：检索场景的激进归一化（NFKC、简繁）要在入库前做，不要指望模型兜底。

# 2.向量归一化：（L2 normalize）：模型输出的向量模长是否为 1

# 初始化 SemanticChunker
text_splitter = SemanticChunker(
    embeddings,
    breakpoint_threshold_type="percentile" # 也可以是 "standard_deviation", "interquartile", "gradient"
)

# 断点识别方法
# 1.percentile：百分比（默认）; 默认为95, 只有最显著的5%的语义差异点会被选为切分点。
# 逻辑：计算所有相邻句子的语义差异值，并将这些差异值进行排序。当一个差异值超过某个百分位阈值时，就认为该差异值是一个断点。
# 2.standard_deviation：(标准差法):(默认为 3)，表示使用3倍标准差作为阈值。
# 标准差计算：先算均值，再算偏差平方的平均（方差），开根号就是标准差；实际使用时唯一要小心的就是分母用 n 【标准差】还是 n−1【样本标准差】，各工具默认不一致，对账前先确认口径。
# 逻辑: 计算所有差异值的平均值和标准差。当一个差异值超过“平均值 + N * 标准差”时，被视为异常高的跳跃，即断点。
# 3.interquartile： (四分位距法):(默认为 1.5)，表示使用1.5倍的IQR。
# 逻辑：使用统计学中的四分位距（IQR）来识别异常值。当一个差异值超过 Q3 + N * IQR 时，被视为断点
# 4.gradient：(梯度法):默认值为95.
# 逻辑: 这是一种更复杂的方法。它首先计算差异值的变化率（梯度），然后对梯度应用百分位法。
# 对于那些句子间语义联系紧密、差异值普遍较低的文本（如法律、医疗文档）特别有效，因为这种方法能更好地捕捉到语义变化的“拐点”。


loader = TextLoader("../../data/C2/txt/蜂医.txt", encoding="utf-8")
documents = loader.load()

docs = text_splitter.split_documents(documents)

print(f"文本被切分为 {len(docs)} 个块。\n")
print("--- 前2个块内容示例 ---")
for i, chunk in enumerate(docs[:2]):
    print("=" * 60)
    print(f'块 {i+1} (长度: {len(chunk.page_content)}):\n"{chunk.page_content}"')
