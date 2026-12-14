"""查询语言识别和翻译：外语问题先识别语言，再翻译成中文去查中文知识库。

识别只用 Unicode 区间和停用词，不引入额外的语言识别依赖；识别不出时按英文处理。
"""
import json
import re

SCRIPT_RANGES = {"zh": r"[\u4e00-\u9fff]", "ru": r"[\u0400-\u04ff]", "ar": r"[\u0600-\u06ff]"}
LATIN_STOP_WORDS = {
    "fr": {"le", "la", "les", "de", "du", "des", "est", "quel", "quelle", "voiture", "pour", "une", "et", "ce", "cette", "combien"},
    "en": {"the", "is", "are", "what", "how", "much", "this", "car", "does", "of", "and", "to", "for", "can", "it"},
}
TRANSLATE_PROMPT = ("你是翻译。把用户的问题翻译成简体中文。车名、品牌、港口、国家名和数字保持原样。"
                    "不要回答问题，不要解释，只输出译文。")
BATCH_TRANSLATE_PROMPT = "把下面编号的问题翻译成简体中文，车名、品牌、港口、国家名和数字保持原样，不要回答问题。只输出一个 JSON 对象，键是编号，值是译文。"
TRANSLATE_BATCH_SIZE = 20
LANGUAGE_NAMES = {"zh": "中文", "en": "英文", "ru": "俄文", "fr": "法文", "ar": "阿拉伯文"}


def detect_language(text):
    """按出现次数最多的文字体系判断；拉丁字母再按停用词区分英文和法文。"""
    counts = {language: len(re.findall(pattern, text)) for language, pattern in SCRIPT_RANGES.items()}
    if max(counts.values()):
        return max(counts, key=counts.get)
    words = {word.strip("?!.,:;\"'…") for word in text.lower().split()}
    scores = {language: len(words & stop_words) for language, stop_words in LATIN_STOP_WORDS.items()}
    return max(scores, key=scores.get) if max(scores.values()) else "en"


def translate(client, model, text):
    """在线链路用：一次调用翻译一条问题。"""
    response = client.chat.completions.create(
        model=model, temperature=0.1, max_tokens=512, timeout=30,
        messages=[{"role": "system", "content": TRANSLATE_PROMPT}, {"role": "user", "content": text}],
        extra_body={"thinking": {"type": "disabled"}})
    return (response.choices[0].message.content or "").strip(), response.usage.total_tokens


def translate_batch(client, model, texts, instruction=BATCH_TRANSLATE_PROMPT):
    """批量翻译，返回顺序和输入一致的译文列表。instruction 换掉就能做别的方向，比如中文翻成外语。"""
    translations = []
    for start in range(0, len(texts), TRANSLATE_BATCH_SIZE):
        batch = texts[start:start + TRANSLATE_BATCH_SIZE]
        numbered = "\n".join(f"{index}. {text}" for index, text in enumerate(batch, start=1))
        response = client.chat.completions.create(
            model=model, temperature=0.1, max_tokens=4096, timeout=60,
            messages=[{"role": "user", "content": f"{instruction}\n{numbered}"}],
            extra_body={"thinking": {"type": "disabled"}})
        content = (response.choices[0].message.content or "").strip()
        parsed = json.loads(content[content.find("{"):content.rfind("}") + 1])
        missing = [index for index in range(1, len(batch) + 1) if not str(parsed.get(str(index), "")).strip()]
        if missing:
            raise ValueError(f"第 {start // TRANSLATE_BATCH_SIZE + 1} 批译文缺编号 {missing}")
        translations.extend(str(parsed[str(index)]).strip() for index in range(1, len(batch) + 1))
    return translations
