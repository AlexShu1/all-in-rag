"""生成多语言问题集缓存：把中文金标问题翻译成英、俄、法、阿拉伯文，再模拟在线链路把它们翻译回中文。

两个方向的译文都写到 data/queries_multilingual.json，之后跑 run_playbook.py 不需要再调用模型。
外语问题由模型翻译得到，不是母语者写的，评测多语言检索时要知道这一点。

用法（需要环境变量 GLM_KEY）：
    python translate_queries.py            # 生成或补全缓存
    python translate_queries.py --refresh  # 全部重翻
"""
import argparse
import json
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR.parents[1] / "code"))

from llm_settings import GLM_MODEL, get_openai_client

import knowledge_base
from language import LANGUAGE_NAMES, translate_batch

CACHE_PATH = BASE_DIR / "data" / "queries_multilingual.json"
FOREIGN_LANGUAGES = ("en", "ru", "fr", "ar")


def forward_instruction(language):
    return (f"把下面编号的中文问题翻译成{LANGUAGE_NAMES[language]}，车名、品牌、港口、国家名和数字保持原样，"
            "保持买家提问的口语语气，不要回答问题。只输出一个 JSON 对象，键是编号，值是译文。")


def build_cache(client, model, refresh=False):
    cache = {} if refresh or not CACHE_PATH.exists() else json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    questions = [item for item in knowledge_base.build_questions() if item["expect"] == "answer"]
    chinese = [item["text"] for item in questions]
    cache.setdefault("questions", {}).setdefault("zh", {item["qid"]: item["text"] for item in questions})
    cache.setdefault("translated_zh", {}).setdefault("zh", {item["qid"]: item["text"] for item in questions})
    started = time.perf_counter()
    for language in FOREIGN_LANGUAGES:
        foreign = cache["questions"].get(language, {})
        todo = [item for item in questions if item["qid"] not in foreign]
        if todo:
            translated = translate_batch(client, model, [item["text"] for item in todo], forward_instruction(language))
            foreign.update({item["qid"]: text for item, text in zip(todo, translated)})
            cache["questions"][language] = foreign
        back = cache["translated_zh"].get(language, {})
        todo = [item for item in questions if item["qid"] not in back]
        if todo:
            translated = translate_batch(client, model, [foreign[item["qid"]] for item in todo])
            back.update({item["qid"]: text for item, text in zip(todo, translated)})
            cache["translated_zh"][language] = back
        print(f"{LANGUAGE_NAMES[language]}：{len(foreign)} 条外语问题，{len(back)} 条回译中文")
    cache["model"] = model
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"耗时 {time.perf_counter() - started:.0f} 秒，已写入 {CACHE_PATH.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refresh", action="store_true", help="丢弃已有缓存，全部重翻")
    args = parser.parse_args()
    build_cache(get_openai_client(), GLM_MODEL, refresh=args.refresh)


if __name__ == "__main__":
    main()
