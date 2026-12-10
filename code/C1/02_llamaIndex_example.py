import os
import sys
from pathlib import Path

os.environ['HF_ENDPOINT']='https://hf-mirror.com'

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm_settings import get_llamaindex_llm

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# 统一走智谱 GLM，见 code/llm_settings.py
Settings.llm = get_llamaindex_llm()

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