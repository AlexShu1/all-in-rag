"""统一的 LLM 配置，指向智谱 GLM 官方 API（OpenAI 兼容接口）。

各章节脚本依赖 LLM 时从这里导入，不再各自维护 model/api_key/base_url。
脚本从章节目录直接运行时 code/ 不在 sys.path，需要先加引导：

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from llm_settings import get_chat_llm
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# 脚本运行目录不固定，按本文件位置加载 code/.env
load_dotenv(Path(__file__).resolve().parent / ".env")

GLM_MODEL = "glm-5.3-flash"
GLM_BASE_URL = "https://open.bigmodel.cn/api/paas/v4"
GLM_API_KEY = os.getenv("GLM_KEY")


def _require_api_key():
    if not GLM_API_KEY or GLM_API_KEY == "your_zhipu_api_key_here":
        raise ValueError("请在 code/.env 中配置 GLM_KEY（在 https://bigmodel.cn 获取）")


def get_chat_llm(temperature=0.7, max_tokens=4096):
    """LangChain 用 ChatOpenAI（智谱 OpenAI 兼容接口）"""
    from langchain_openai import ChatOpenAI

    _require_api_key()
    return ChatOpenAI(
        model=GLM_MODEL,
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=GLM_API_KEY,
        base_url=GLM_BASE_URL,
    )


def get_llamaindex_llm(temperature=0.1, max_tokens=4096):
    """LlamaIndex 用 OpenAILike（替代 DeepSeek 等）"""
    from llama_index.llms.openai_like import OpenAILike

    _require_api_key()
    return OpenAILike(
        model=GLM_MODEL,
        api_key=GLM_API_KEY,
        api_base=GLM_BASE_URL,
        is_chat_model=True,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def get_openai_client():
    """裸 OpenAI SDK 客户端（替代 moonshot/deepseek 的 client）"""
    from openai import OpenAI

    _require_api_key()
    return OpenAI(api_key=GLM_API_KEY, base_url=GLM_BASE_URL)
