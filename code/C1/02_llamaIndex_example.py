import os
os.environ['HF_ENDPOINT']='https://hf-mirror.com'
from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings 
from llama_index.llms.openai_like import OpenAILike
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

load_dotenv()

# 使用智谱 GLM 官方 API（OpenAI 兼容接口）
Settings.llm = OpenAILike(
    model="glm-5.3-flash",
    api_key=os.getenv("GLM_KEY"),
    api_base="https://open.bigmodel.cn/api/paas/v4",
    is_chat_model=True
)

# 注意：llama_index 默认缓存目录是 ~/Library/Caches/llama_index，
# 指定 cache_folder 复用 huggingface 通用缓存，避免重复下载模型
Settings.embed_model = HuggingFaceEmbedding(
    "BAAI/bge-small-zh-v1.5",
    cache_folder=os.path.expanduser("~/.cache/huggingface/hub")
)

docs = SimpleDirectoryReader(input_files=["../../data/C1/markdown/easy-rl-chapter1.md"]).load_data()

index = VectorStoreIndex.from_documents(docs)

# Settings.embed_model = ...              # ① 必须在 from_documents 之前
# index = VectorStoreIndex.from_documents(docs)
#
# Settings.llm = ...                      # ② 必须在 as_query_engine() 之前
# query_engine = index.as_query_engine()
query_engine = index.as_query_engine()

print(query_engine.get_prompts())

print(query_engine.query("文中举了哪些例子?"))