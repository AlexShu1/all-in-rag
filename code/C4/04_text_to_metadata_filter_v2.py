import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm_settings import get_openai_client, GLM_MODEL

from langchain_community.document_loaders import BiliBiliLoader
from langchain.chains.query_constructor.base import AttributeInfo
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
import logging

# 1.查询翻译（Query Translation）：将用户的原始问题转换成一个或多个更适合检索的形式。
# 1.1：prompt优化：通过prompt配置, 通过精心设计的提示词（Prompt），可以引导 LLM 将用户的原始查询改写得更清晰、更具体，或者转换成一种更利于检索的叙述风格。
# 1.2: 多查询分解：分解技术的核心思想是将这个复杂问题拆分成多个更简单、更具体的子问题。
# 然后，系统分别对每个子问题进行检索，最后将所有检索到的结果合并、去重，形成一个更全面的上下文，
# 再交给 LLM 生成最终答案。LangChain 提供了 MultiQueryRetriever 来完成这一过程。
# MultiQueryRetriever：它在内部利用 LLM 将原始问题从不同角度分解成多个子问题，然后并行为每个子问题检索相关文档。
# 最后，它将所有检索到的文档合并并去重，形成一个更全面的上下文，再传递给语言模型生成最终答案。
# 1.3: 退步提示：
# 背景：当面对一个细节繁多或过于具体的问题时，模型直接作答（即便是使用思维链）也容易出错。
# 核心流程：
# 1.抽象化：首先，引导 LLM 从用户的原始具体问题中，生成一个更高层次、更概括的“退步问题”，旨在探寻原始问题背后的通用原理或核心概念。
# 2.推理：接着，系统会先获取“退步问题”的答案（例如，一个物理定律、一段历史背景等），
# 然后将这个通用原理作为上下文，再结合原始的具体问题，进行推理并生成最终答案。
# 1.4：假设性文档嵌入(HyDE)：
# 背景：用户的查询（Query）通常简短、关键词有限，而数据库中存储的文档则内容详实、上下文丰富，
# 两者在语义向量空间中可能存在“鸿沟”，导致直接用查询向量进行搜索效果不佳。
# 实现：它不直接使用用户的原始查询，而是先利用一个生成式大语言模型（LLM）来生成一个“假设性”的、
# 能够完美回答该查询的文档。然后，HyDE 将这个内容详实的假设性文档进行向量化，
# 用其生成的向量去数据库中寻找与之最相似的真实文档。
#
# 2.查询路由（Query Routing）：根据问题的性质，将其智能地分发到最合适的数据源或检索器。
# 定义：当系统接入了多个不同的数据源或具备多种处理能力时，就需要一个“智能调度中心”来分析用户的查询，
# 并动态选择最合适的处理路径。其本质是替代硬编码规则，通过语义理解将查询分发至最匹配的数据源、处理组件或提示模板，
# 从而提升系统的效率与答案的准确性。
# 应用场景：1.数据源路由：根据查询意图，将其路由到不同的知识库 2.组件路由：根据问题的复杂性，将其分配给不同的处理组件，以平衡成本和效果。

# 3.提示模板路由：为不同类型的任务动态选择最优的提示词模板，以优化生成效果。
# 实现方式A:
# A.基于LLM的意图识别：
# 定义：通过设计一个包含路由选项的提示词，让大语言模型（LLM）直接对用户的查询进行分类，并输出一个代表路由选择的标签。
# 实现流程：
# a.定义清晰的路由选项（例如，数据源名称、功能分类）。
# b.LLM 分析查询并输出决策标签。
# c.代码根据标签调用相应的检索器或工具。
# 实现方式B：
# B.嵌入相似性路由
# 定义：它通过计算用户查询与预设的“路由示例语句”之间的向量嵌入相似度来做出决策。
# 实现流程：
# a.定义路由描述并向量化
# b.定义目标链
# c.定义路由函数
# d.组合并调用
# C.LlamaIndex 拓展:其思路是将不同的数据源或查询策略包装为“工具（Tool）”，然后通过一个“路由器（Router）”来为用户查询动态选择最合适的工具。

logging.basicConfig(level=logging.INFO)

# 1. 初始化视频数据
video_urls = [
    "https://www.bilibili.com/video/BV1Bo4y1A7FU", 
    "https://www.bilibili.com/video/BV1ug4y157xA",
    "https://www.bilibili.com/video/BV1yh411V7ge",
]

bili = []
try:
    loader = BiliBiliLoader(video_urls=video_urls)
    docs = loader.load()
    
    for doc in docs:
        original = doc.metadata
        
        # 提取基本元数据字段
        metadata = {
            'title': original.get('title', '未知标题'),
            'author': original.get('owner', {}).get('name', '未知作者'),
            'source': original.get('bvid', '未知ID'),
            'view_count': original.get('stat', {}).get('view', 0),
            'length': original.get('duration', 0),
        }
        
        doc.metadata = metadata
        bili.append(doc)
        
except Exception as e:
    print(f"加载BiliBili视频失败: {str(e)}")

if not bili:
    print("没有成功加载任何视频，程序退出")
    exit()

# 2. 创建向量存储
embed_model = HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")
vectorstore = Chroma.from_documents(bili, embed_model)

# 3. 配置元数据字段信息
metadata_field_info = [
    AttributeInfo(
        name="title",
        description="视频标题（字符串）",
        type="string", 
    ),
    AttributeInfo(
        name="author",
        description="视频作者（字符串）",
        type="string",
    ),
    AttributeInfo(
        name="view_count",
        description="视频观看次数（整数）",
        type="integer",
    ),
    AttributeInfo(
        name="length",
        description="视频长度（整数）",
        type="integer"
    )
]

# 4. 初始化LLM客户端
client = get_openai_client()

# 5. 获取所有文档用于排序
all_documents = vectorstore.similarity_search("", k=len(bili)) 

# 6. 执行查询示例
queries = [
    "时间最短的视频",
    "播放量最高的视频"
]

for query in queries:
    print(f"\n--- 原始查询: '{query}' ---")

    # 使用大模型将自然语言转换为排序指令
    prompt = f"""你是一个智能助手，请将用户的问题转换成一个用于排序视频的JSON指令。

你需要识别用户想要排序的字段和排序方向。
- 排序字段必须是 'view_count' (观看次数) 或 'length' (时长) 之一。
- 排序方向必须是 'asc' (升序) 或 'desc' (降序) 之一。

例如:
- '时间最短的视频' 或 '哪个视频时间最短' 应转换为 {{"sort_by": "length", "order": "asc"}}
- '播放量最高的视频' 或 '哪个视频最火' 应转换为 {{"sort_by": "view_count", "order": "desc"}}

请根据以下问题生成JSON指令:
原始问题: "{query}"

JSON指令:"""
    
    response = client.chat.completions.create(
        model=GLM_MODEL,
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0,
        response_format={"type": "json_object"}
    )
    
    try:
        import json
        instruction_str = response.choices[0].message.content
        instruction = json.loads(instruction_str)
        print(f"--- 生成的排序指令: {instruction} ---")

        sort_by = instruction.get('sort_by')
        order = instruction.get('order')

        if sort_by in ['length', 'view_count'] and order in ['asc', 'desc']:
            # 在代码中执行排序
            reverse_order = (order == 'desc')
            sorted_docs = sorted(all_documents, key=lambda doc: doc.metadata.get(sort_by, 0), reverse=reverse_order)
            
            # 获取排序后的第一个结果
            if sorted_docs:
                doc = sorted_docs[0]
                title = doc.metadata.get('title', '未知标题')
                author = doc.metadata.get('author', '未知作者')
                view_count = doc.metadata.get('view_count', '未知')
                length = doc.metadata.get('length', '未知')
                print(f"标题: {title}")
                print(f"作者: {author}")
                print(f"观看次数: {view_count}")
                print(f"时长: {length}秒")
                print("="*50)
            else:
                print("没有找到任何视频")
        else:
            print("生成的指令无效，无法执行排序")

    except (json.JSONDecodeError, KeyError) as e:
        print(f"解析或执行指令失败: {e}")
