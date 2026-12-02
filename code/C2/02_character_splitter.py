from langchain.text_splitter import CharacterTextSplitter,RecursiveCharacterTextSplitter,Language
from langchain_community.document_loaders import TextLoader

# 文本分块的首要原因
# 1.嵌入模型 (Embedding Model): 负责将文本块转换为向量。这类模型有严格的输入长度上限。
# 任何超出此限制的文本块在输入时都会被截断，导致信息丢失，生成的向量也无法完整代表原文的语义。因此，文本块的大小必须小于等于嵌入模型的上下文窗口。
# 2.大语言模型 (LLM): 负责根据检索到的上下文生成答案。
# 检索到的所有文本块，连同用户问题和提示词，都必须能被放入这个窗口中。如果单个块过大，
# 可能会导致只能容纳少数几个相关的块，限制了LLM回答问题时可参考的信息广度。


# 这种方法的主要优势在于实现简单、处理速度快且计算开销小。劣势在于可能会在语义边界处切断文本，
# 影响内容的完整性和连贯性。实际的固定大小分块实现（如LangChain的 CharacterTextSplitter）
# 通常会结合分隔符来减少这种问题，在段落边界处优先切分，只有在必要时才会强制按大小切断。
# 因此，这种方法在日志分析、数据预处理等场景中仍有其应用价值。


# 文本 -> 分词 -> Token
# 中文: 1字1Token;
# 英文：按子词（subword）切。词表里有 is、a 整词，technique 这种词被拆成 tech + ##ni + ##que（## 表示接在上一个片段后面）。
#  词表外的直接变 [UNK]。  直接会丢失信息.

# 总结：好一点的分词器兜到字节层，任何文本都能表示（只是可能又长又碎）；
# 差一点的兜到 UNK，信息直接没了。 你用的具体是哪个模型/分词器，决定你处在哪种情况。

# 覆盖率检查	用你的业务语料跑一遍 tokenizer，统计UNK 率 / 字节兜底率，这决定要不要处理
# 文本归一化	NFC/NFKC 统一 Unicode 形态（全角半角、组合字符），很多「生僻」其实是归一化问题

# 确认目标模型用了什么范式（NFC 还是 NFKC），你的预处理往同一个口径上靠。两边口径不一致，就会出现你归一化了反而 token 变了的怪现象。

# 分块策略
# 1.固定大小分块：CharacterTextSplitter
# 核心特点：按单分隔符（默认 \n\n）切分后合并到上限
# 场景：格式高度规整的纯文本、日志流、快速跑通 Demo

# 2.递归字符分块: RecursiveCharacterTextSplitter / TokenTextSplitter； 从段落 -> 行 ->。 ->, -> ""; 不断迭代保证可以存储到窗口大小
# 特点：多级分隔符由粗到细递归（段→句→词→字）
# 场景：无明确结构的通用长文本、兜底二次切分（首选基线）

# 2.1 代码特化分块：RecursiveCharacterTextSplitter.from_language / CodeSplitter
# 特点：按类、函数、控制块边界切分
# 场景：代码库问答、API 文档、技术源码检索

# 3.语义分块:SemanticChunker / SemanticSplitterNodeParser
# 在语义主题发生显著变化的地方进行切分。这使得每个分块都具有高度的内部语义一致性。
# 特点：逐句算 Embedding，相邻句余弦距离突变处切开
# 场景：主题频繁切换、无标题无段落边界的文本（如会议转写、口述访谈、长篇散文/小说）

# 4.基于文档结构的分块：MarkdownHeaderTextSplitter / MarkdownNodeParser / JSONNodeParser
# 对于具有明确结构标记的文档格式（如Markdown、HTML、LaTex），可以利用这些标记来实现更智能、更符合逻辑的分割。
# 特点：按 #/##/###、HTML 标签、JSON 键切，并写入层级元数据
# 场景:Wiki、技术文档、操作手册、Markdown/HTML/JSON

# 5.Unstructured：Unstructured (basic / by_title)
# 基于文档元素的智能分块：分区 -> 分块.
# 特点：先做文档版面解析识别标题、段落、表格、列表，再按元素聚合
# 场景：复杂 PDF（研报、合同、论文、带表格/多栏的 Word）

# 6.LlamaIndex：面向节点的解析与转换
# 特点：单句做索引精准匹配，检索命中后展开前后 N 句送给 LLM
# 场景：精确事实问答、客服知识库、法规条款检索

# chunk_size 和 chunk_overlap 怎么定初始值
# 推荐起步值：通用文档 chunk_size = 300~500 字符，chunk_overlap = 10%~20%（约 50~80 字符）。

# 如何选型：
# 前端「探针路由 + 模态解析」把异构文件全部翻译成统一的中间表示（Element 流），后端「策略分发器」只看中间表示的结构特征来选分块方案。
# 原始文件（PDF / MD / 图片 / 音频 / 视频 / Excel）
#         │
#         ▼
# [1. 嗅探与路由层 Router] ──► 不只看后缀！读文件头(Magic Bytes) + 内容探针
#         │                     （例：同样是 .pdf，纯文本 PDF 走轻量提取，扫描 PDF 走版面/OCR）
#         ▼
# [2. 模态解析层 Parser]   ──► 各模态独立解析，统一输出标准 Element 列表
#         │                     （每条带：类型、文本/摘要、原始媒体指针、精准定位锚点）
#         ▼
# [3. 策略分发层 Dispatcher] ─► 按 Element 流的特征自动选分块器，与原文件格式解耦
#         │                     （表格单独保护、标题走层级切分、时间流走时间窗/语义切分）
#         ▼
# [4. 索引与溯源层 Indexer] ──► 写入向量库 + 原资源定位信息（页码/时间戳/原图URL）

# 生产中最稳的折中方案（混合双轨）：
#
# 检索阶段用「文本化描述 +（可选）多模态向量」双路召回；
# 生成阶段根据命中的 Chunk 锚点，把原图 URI / 原表格 HTML / 视频关键帧直接塞给多模态 LLM 看，让大模型对着原图回答，避免转写信息丢失。

# 落地避坑清单
# 别指望一个开源框架一步到位：Unstructured、LangChain 的默认 DirectoryLoader 只是按后缀分发的薄壳，遇到扫描 PDF、复杂跨页表格、中英文混排、长视频都会直接露馅。真正决定多模态 RAG 上限的，80% 是解析质量（Parser），20% 才是分块算法。
# 解析耗时差异巨大，必须异步解耦：MD 解析是毫秒级，一小时视频抽帧+ASR+VLM 是分钟级。生产上 Router 识别出重型模态（扫描 PDF / 音视频）后，应直接丢进异步任务队列（MQ/Celery），不要和轻量文档挤在一条同步管道里。
# 跨模态上下文别切散：PDF 里「如下图所示……」紧跟着一张图，如果图和正文被拆成毫无关联的两个孤立 Chunk，检索时会丢失指代关系。解析时记得把图片前后的紧邻段落或图注（Caption）写进图片 Chunk 的上下文里。

# 「内容探针路由 → 统一 Element 中间层 → 按元素类型组合分块 → 生成阶段回传原模态锚点」 四层解耦，让不同模态各走各的最优解析通道，在分块层实现自动化合流。


# 1. 文档加载
loader = TextLoader("../../data/C2/txt/蜂医.txt", encoding="utf-8")
docs = loader.load()

# 2. 初始化固定大小分块器
# chunk_size <= 向量模型的max_tokens
text_splitter = CharacterTextSplitter(
    chunk_size=200,    # 每个块的大小
    chunk_overlap=10   # 块之间的重叠大小
)

# 指定特定研发语言的分词器.
language_text_splitter = RecursiveCharacterTextSplitter.from_language(
    chunk_size=200,    # 每个块的大小
    chunk_overlap=10,   # 块之间的重叠大小
    language = Language.PYTHON
)


# 3. 执行分块
chunks = text_splitter.split_documents(docs)

# 4. 打印结果
print(f"文本被切分为 {len(chunks)} 个块。\n")
print("--- 前5个块内容示例 ---")
for i, chunk in enumerate(chunks[:5]):
    print("=" * 60)
    # chunk 是一个 Document 对象，需要访问它的 .page_content 属性来获取文本
    print(f'块 {i+1} (长度: {len(chunk.page_content)}): "{chunk.page_content}"')
