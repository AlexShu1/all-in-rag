import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm_settings import get_llamaindex_llm

from llama_index.core import Settings, StorageContext, load_index_from_storage
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# 1. 配置 LLM（统一走智谱 GLM，见 code/llm_settings.py）与嵌入模型
Settings.llm = get_llamaindex_llm()
Settings.embed_model = HuggingFaceEmbedding(
    "BAAI/bge-small-zh-v1.5",
    cache_folder=os.path.expanduser("~/.cache/huggingface/hub"),
)

# 2. 从本地持久化目录加载索引
persist_path = "./llamaindex_index_store"
storage_context = StorageContext.from_defaults(persist_dir=persist_path)
index = load_index_from_storage(storage_context)

# 3. 构建查询引擎：先向量召回 top_k，再交由 LLM 结合上下文生成回答
# 向量查询Tok K的数据，相似度差也会查询出来
query_engine = index.as_query_engine(similarity_top_k=5)
query = "LlamaIndex是做什么的？它提供了哪些工具？"
# LLM处理，就会判断score，是否需要处理向量进行返回，相当于对于TopK进行了二次过滤.
response = query_engine.query(query)

print(f"\n查询: '{query}'")
print(f"\nLLM 回答:\n{response}")
print("\n参考的召回文档:")
for node in response.source_nodes:
    print(f"- [score={node.score:.4f}] {node.get_content()}")
