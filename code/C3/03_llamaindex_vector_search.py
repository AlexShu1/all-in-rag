from llama_index.core import Settings, StorageContext, load_index_from_storage
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# 1. 配置全局嵌入模型（需与构建索引时保持一致）
Settings.embed_model = HuggingFaceEmbedding("BAAI/bge-small-zh-v1.5")

# 2. 从本地持久化目录加载索引
persist_path = "./llamaindex_index_store"
storage_context = StorageContext.from_defaults(persist_dir=persist_path)
index = load_index_from_storage(storage_context)

# 3. 使用 retriever 执行纯向量相似性检索（不调用 LLM）
retriever = index.as_retriever(similarity_top_k=3)
query = "LlamaIndex是做什么的？"
nodes = retriever.retrieve(query)

print(f"\n查询: '{query}'")
print("相似度最高的文档:")
for node in nodes:
    print(f"- [score={node.score:.4f}] {node.get_content()}")
