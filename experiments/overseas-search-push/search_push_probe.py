"""出海车源搜索实测：跨语言查询为什么需要向量、混合召回该怎么融合。

车源文案是中文（国内车源系统的口径），买家查询分中、英、俄、法四种语言。
金标集合由结构化字段（级别、能源、座位、价格等）计算，不依赖任何检索器的输出。
车源与价格均为合成示例数据，结论只说明机制，不代表线上指标。
"""
import argparse
import math
import re
import time
from collections import Counter

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

DEFAULT_MODEL = "BAAI/bge-m3"
RRF_K = 60
TOP = 50
RECALL_KS = (5, 20)
MRR_K = 10
LANGS = ("zh", "en", "ru", "fr")
ENERGY_SET = {"汽油", "柴油", "油电混合", "插电混动", "纯电动", "增程式"}
HYBRID = {"油电混合", "插电混动"}
NEW_ENERGY = {"纯电动", "插电混动", "增程式"}
LUXURY_BRANDS = {"奥迪", "奔驰", "宝马", "沃尔沃"}

# (品牌, 车系, 级别, 能源, 座位数, 驱动, [(年款, 配置, 美元价, 万公里, 标签), ...])
MODELS = [
    ("丰田", "卡罗拉", "轿车", "汽油", 5, "两驱", [
        (2021, "1.2T S-CVT 精英版", 12000, 4.2, "代步 一手车"),
        (2022, "1.5L CVT 豪华版", 13500, 1.8, "代步 准新车"),
    ]),
    ("丰田", "凯美瑞", "轿车", "汽油", 5, "两驱", [
        (2021, "2.0G 豪华版", 22000, 3.6, "家用 商务"),
        (2022, "2.5Q 旗舰版", 26000, 2.0, "商务 准新车"),
    ]),
    ("丰田", "汉兰达", "SUV", "油电混合", 7, "四驱", [
        (2021, "2.5L 四驱豪华版", 35000, 3.0, "家用 无事故"),
    ]),
    ("丰田", "RAV4荣放", "SUV", "汽油", 5, "两驱", [
        (2021, "2.0L CVT 风尚版", 21000, 4.0, "家用"),
        (2022, "2.0L CVT 尊贵版", 23000, 1.5, "家用 准新车"),
    ]),
    ("丰田", "塞纳", "MPV", "油电混合", 7, "两驱", [
        (2021, "2.5L 混动豪华版", 53000, 2.8, "商务 家用"),
    ]),
    ("丰田", "海拉克斯", "皮卡", "柴油", 5, "四驱", [
        (2020, "2.8T 柴油自动挡", 31000, 5.5, "越野 拉货"),
    ]),
    ("大众", "帕萨特", "轿车", "汽油", 5, "两驱", [
        (2021, "330TSI 精英版", 16500, 4.5, "商务"),
        (2022, "380TSI 旗舰版", 19500, 2.2, "商务 准新车"),
    ]),
    ("大众", "途观L", "SUV", "汽油", 5, "两驱", [
        (2021, "330TSI 两驱豪华版", 20500, 4.1, "家用"),
        (2022, "330TSI 尊贵版", 22500, 1.9, "家用 准新车"),
    ]),
    ("大众", "朗逸", "轿车", "汽油", 5, "两驱", [
        (2021, "1.5L 自动视野版", 10500, 3.8, "代步"),
        (2022, "1.5L 自动满逸版", 12000, 1.4, "代步 准新车"),
    ]),
    ("大众", "迈腾", "轿车", "汽油", 5, "两驱", [
        (2021, "330TSI 领先型", 19000, 4.0, "商务"),
    ]),
    ("大众", "途昂", "SUV", "汽油", 7, "四驱", [
        (2021, "380TSI 四驱旗舰版", 34000, 3.5, "家用 无事故"),
    ]),
    ("比亚迪", "宋PLUS", "SUV", "插电混动", 5, "两驱", [
        (2022, "DM-i 110KM 旗舰PLUS", 18000, 2.5, "家用 准新车"),
        (2023, "DM-i 110KM 尊贵型", 19500, 0.8, "家用 准新车"),
    ]),
    ("比亚迪", "秦PLUS", "轿车", "插电混动", 5, "两驱", [
        (2022, "DM-i 55KM 尊贵型", 12500, 3.0, "代步"),
        (2023, "DM-i 120KM 旗舰型", 14000, 0.9, "代步 准新车"),
    ]),
    ("比亚迪", "汉", "轿车", "纯电动", 5, "两驱", [
        (2022, "EV 610KM 尊享型", 22500, 2.6, "家用"),
        (2023, "EV 715KM 旗舰型", 26000, 0.6, "豪华 准新车"),
    ]),
    ("比亚迪", "唐", "SUV", "插电混动", 7, "四驱", [
        (2022, "DM-p 四驱旗舰型", 27000, 2.4, "家用 无事故"),
    ]),
    ("比亚迪", "海豚", "轿车", "纯电动", 5, "两驱", [
        (2022, "401km 自由版", 12000, 1.8, "代步"),
        (2023, "420km 时尚版", 13000, 0.5, "代步 准新车"),
    ]),
    ("比亚迪", "元PLUS", "SUV", "纯电动", 5, "两驱", [
        (2022, "510KM 旗舰型PLUS", 15500, 2.2, "家用 代步"),
    ]),
    ("特斯拉", "Model 3", "轿车", "纯电动", 5, "两驱", [
        (2022, "后轮驱动版", 22500, 3.1, "家用"),
        (2023, "后轮驱动版", 24000, 1.0, "家用 准新车"),
    ]),
    ("特斯拉", "Model Y", "SUV", "纯电动", 5, "四驱", [
        (2022, "长续航全轮驱动版", 27000, 3.4, "家用"),
        (2023, "Performance 高性能全轮驱动版", 30000, 0.9, "家用 准新车"),
    ]),
    ("本田", "CR-V", "SUV", "油电混合", 5, "两驱", [
        (2021, "锐·混动 2.0L 两驱净速版", 19500, 3.9, "家用 无事故"),
    ]),
    ("本田", "雅阁", "轿车", "汽油", 5, "两驱", [
        (2021, "260TURBO 豪华版", 17000, 4.3, "家用 商务"),
    ]),
    ("本田", "思域", "轿车", "汽油", 5, "两驱", [
        (2021, "220TURBO CVT 燃动版", 14000, 3.3, "代步"),
    ]),
    ("本田", "奥德赛", "MPV", "油电混合", 7, "两驱", [
        (2021, "锐·混动 2.0L 锐·耀享版", 30000, 4.0, "家用 商务"),
    ]),
    ("日产", "轩逸", "轿车", "汽油", 5, "两驱", [
        (2021, "1.6L CVT 舒适版", 10000, 4.6, "代步"),
        (2022, "1.6L CVT 智享版", 11500, 2.0, "代步"),
    ]),
    ("日产", "天籁", "轿车", "汽油", 5, "两驱", [
        (2021, "2.0L XL 舒适版", 16500, 3.7, "家用 商务"),
    ]),
    ("日产", "逍客", "SUV", "汽油", 5, "两驱", [
        (2021, "2.0L CVT 智享版", 14000, 3.2, "代步 家用"),
    ]),
    ("奥迪", "A6L", "轿车", "汽油", 5, "四驱", [
        (2021, "45 TFSI quattro 臻选动感型", 39000, 3.8, "豪华 商务"),
        (2022, "45 TFSI quattro 尊享动感型", 43000, 1.6, "豪华 准新车"),
    ]),
    ("奥迪", "A4L", "轿车", "汽油", 5, "两驱", [
        (2021, "40 TFSI 时尚动感型", 28000, 3.5, "豪华"),
    ]),
    ("奥迪", "Q5L", "SUV", "汽油", 5, "四驱", [
        (2021, "40 TFSI 荣享时尚型", 33000, 4.1, "豪华 家用"),
    ]),
    ("奔驰", "C级", "轿车", "汽油", 5, "两驱", [
        (2021, "C 260 L 运动版", 34000, 3.0, "豪华"),
        (2022, "C 260 L 运动星耀臻藏版", 38000, 1.2, "豪华 准新车"),
    ]),
    ("奔驰", "E级", "轿车", "汽油", 5, "两驱", [
        (2021, "E 300 L 豪华型", 46000, 4.4, "豪华 商务"),
    ]),
    ("奔驰", "GLC", "SUV", "汽油", 5, "四驱", [
        (2021, "GLC 260 L 4MATIC 豪华型", 38000, 3.6, "豪华 家用"),
    ]),
    ("宝马", "3系", "轿车", "汽油", 5, "两驱", [
        (2021, "325Li M运动套装", 32000, 3.1, "豪华"),
        (2022, "325Li M运动曜夜套装", 35000, 1.5, "豪华 准新车"),
    ]),
    ("宝马", "5系", "轿车", "汽油", 5, "两驱", [
        (2021, "530Li 尊享型M运动套装", 43000, 4.0, "豪华 商务"),
    ]),
    ("宝马", "X3", "SUV", "汽油", 5, "四驱", [
        (2021, "xDrive25i M运动套装", 36000, 3.9, "豪华 家用"),
    ]),
    ("沃尔沃", "XC60", "SUV", "汽油", 5, "四驱", [
        (2021, "T5 四驱智远豪华版", 29500, 4.2, "家用 无事故"),
    ]),
    ("沃尔沃", "S90", "轿车", "汽油", 5, "两驱", [
        (2021, "T5 智逸豪华版", 27000, 4.5, "商务"),
    ]),
    ("吉利", "星越L", "SUV", "汽油", 5, "两驱", [
        (2022, "2.0TD 高功自动旗舰型", 15500, 2.7, "家用"),
        (2023, "2.0TD 高功自动尊贵型", 17000, 0.7, "家用 准新车"),
    ]),
    ("吉利", "帝豪", "轿车", "汽油", 5, "两驱", [
        (2021, "第4代 1.5L CVT 豪华型", 7000, 3.4, "代步"),
    ]),
    ("长城", "哈弗H6", "SUV", "汽油", 5, "两驱", [
        (2021, "第三代 1.5T 两驱Max", 12500, 4.0, "家用"),
        (2022, "第三代 1.5T 两驱Supreme+", 14000, 1.9, "家用"),
    ]),
    ("长城", "炮", "皮卡", "柴油", 5, "四驱", [
        (2021, "2.0T 柴油自动四驱尊享版", 14000, 4.4, "拉货 越野"),
        (2022, "2.0T 柴油自动四驱乘用版", 15500, 1.6, "拉货"),
    ]),
    ("长城", "坦克300", "SUV", "汽油", 5, "四驱", [
        (2022, "2.0T 征服版", 22500, 2.8, "越野"),
        (2023, "2.0T 挑战者版", 24000, 0.6, "越野 准新车"),
    ]),
    ("长安", "CS75PLUS", "SUV", "汽油", 5, "两驱", [
        (2022, "2.0T 自动尊贵型", 13000, 2.4, "家用"),
    ]),
    ("长安", "逸动", "轿车", "汽油", 5, "两驱", [
        (2021, "1.6L GDI CVT 尊贵型", 7500, 3.9, "代步"),
    ]),
    ("五菱", "宏光MINIEV", "轿车", "纯电动", 4, "两驱", [
        (2022, "马卡龙臻享款 磷酸铁锂", 5000, 1.5, "代步"),
        (2023, "马卡龙绘景款 磷酸铁锂", 5500, 0.3, "代步 准新车"),
    ]),
    ("五菱", "凯捷", "MPV", "汽油", 6, "两驱", [
        (2021, "1.5T CVT 旗舰型", 11000, 3.6, "家用"),
    ]),
    ("奇瑞", "瑞虎8", "SUV", "汽油", 5, "两驱", [
        (2022, "鲲鹏 1.6T DCT 扶摇版", 12500, 2.6, "家用"),
    ]),
    ("理想", "L7", "SUV", "增程式", 7, "四驱", [
        (2023, "Max 版", 35000, 1.2, "家用 准新车"),
    ]),
    ("蔚来", "ES6", "SUV", "纯电动", 5, "四驱", [
        (2022, "75kWh 签名版", 25000, 3.2, "家用"),
    ]),
    ("小鹏", "P7", "轿车", "纯电动", 5, "两驱", [
        (2022, "670E 后驱超长续航版", 20000, 3.5, "豪华"),
        (2023, "P7i 702 Max 后驱版", 23000, 0.8, "豪华 准新车"),
    ]),
    ("别克", "GL8", "MPV", "汽油", 7, "两驱", [
        (2021, "ES陆尊 653T 尊享型", 31000, 4.7, "商务"),
    ]),
    ("别克", "英朗", "轿车", "汽油", 5, "两驱", [
        (2021, "1.3T 自动精英型", 8000, 4.1, "代步"),
    ]),
    ("福特", "探险者", "SUV", "汽油", 7, "四驱", [
        (2021, "EcoBoost 285 四驱钛金版", 32000, 4.0, "家用 越野"),
    ]),
    ("福特", "福克斯", "轿车", "汽油", 5, "两驱", [
        (2021, "两厢 EcoBoost 180 自动锋潮型", 9500, 3.3, "代步"),
    ]),
    ("福特", "Ranger", "皮卡", "柴油", 5, "四驱", [
        (2022, "2.0T 柴油自动四驱野地版", 32000, 2.0, "越野 拉货"),
    ]),
    ("五十铃", "D-MAX", "皮卡", "柴油", 5, "四驱", [
        (2021, "1.9T 柴油自动四驱型", 21000, 5.0, "拉货"),
    ]),
    ("日产", "纳瓦拉", "皮卡", "汽油", 5, "四驱", [
        (2020, "2.5L 自动四驱豪华版", 17000, 6.2, "拉货 越野"),
    ]),
    ("上汽大通", "T90", "皮卡", "柴油", 5, "四驱", [
        (2022, "2.0T 柴油自动四驱旗舰版", 18500, 3.0, "拉货"),
    ]),
    ("现代", "伊兰特", "轿车", "汽油", 5, "两驱", [
        (2021, "1.5L CVT GLX精英版", 9500, 3.4, "代步"),
    ]),
    ("现代", "途胜", "SUV", "汽油", 5, "两驱", [
        (2021, "1.5T DCT 两驱GLX精英版", 15000, 3.8, "家用"),
    ]),
    ("三菱", "欧蓝德", "SUV", "汽油", 7, "四驱", [
        (2021, "2.4L 四驱畅享版", 18000, 4.6, "家用 越野"),
    ]),
    ("本田", "缤智", "SUV", "汽油", 5, "两驱", [
        (2021, "1.5L CVT 先锋版", 12000, 3.0, "代步"),
    ]),
    ("零跑", "C11", "SUV", "纯电动", 5, "两驱", [
        (2023, "舒享版", 15000, 1.0, "家用 准新车"),
    ]),
    ("深蓝", "SL03", "轿车", "增程式", 5, "两驱", [
        (2023, "200Max 增程版", 13000, 0.9, "代步 准新车"),
    ]),
]

# 标签写成文案时用的说法；词典里只收标签本身，查询和文案才能对上
TAG_TEXT = {
    "代步": "城市代步",
    "一手车": "个人一手车",
    "拉货": "拉货载物",
    "商务": "商务接待",
    "无事故": "无事故无泡水",
}
SYNONYMS = {
    "混动": "混合动力",
    "油电混合": "混合动力",
    "七座": "7座",
    "六座": "6座",
    "五座": "5座",
    "四座": "4座",
    "电动汽车": "纯电动",
    "电动车": "纯电动",
    "越野车": "越野",
}
# 查询侧的同义扩展：一个词展开成多种说法，等价于搜索引擎的同义词配置
EXPANSIONS = {
    "混合动力": ("混合动力", "插电混动", "增程式"),
    "新能源": ("纯电动", "插电混动", "增程式"),
}
# 品牌和车系数量有限，可以人工维护多语言别名；意图词没法穷举
ALIASES = {
    "比亚迪": {"byd"},
    "大众": {"volkswagen", "фольксваген"},
    "帕萨特": {"passat", "пассат"},
    "特斯拉": {"tesla", "тесла"},
    "丰田": {"toyota", "тойота"},
}

# (名称, 四种语言的查询, 金标条件)
INTENTS = [
    ("混动SUV",
     {"zh": "混动SUV", "en": "hybrid SUV", "ru": "гибридный кроссовер", "fr": "SUV hybride"},
     lambda r: r["level"] == "SUV" and r["energy"] in HYBRID),
    ("七座家用车",
     {"zh": "七座家用车", "en": "7-seater family car", "ru": "семиместный автомобиль для семьи",
      "fr": "voiture familiale 7 places"},
     lambda r: r["seats"] == 7),
    ("皮卡",
     {"zh": "皮卡", "en": "pickup truck", "ru": "пикап", "fr": "pick-up"},
     lambda r: r["level"] == "皮卡"),
    ("比亚迪纯电车",
     {"zh": "比亚迪纯电动车", "en": "BYD electric car", "ru": "электромобиль BYD",
      "fr": "voiture électrique BYD"},
     lambda r: r["brand"] == "比亚迪" and r["energy"] == "纯电动"),
    ("帕萨特",
     {"zh": "帕萨特", "en": "Volkswagen Passat", "ru": "Фольксваген Пассат", "fr": "Volkswagen Passat"},
     lambda r: r["series"] == "帕萨特"),
    ("特斯拉Model Y",
     {"zh": "特斯拉Model Y", "en": "Tesla Model Y", "ru": "Тесла Model Y", "fr": "Tesla Model Y"},
     lambda r: r["series"] == "Model Y"),
    ("豪华品牌轿车",
     {"zh": "豪华品牌轿车", "en": "luxury sedan", "ru": "роскошный седан", "fr": "berline de luxe"},
     lambda r: r["brand"] in LUXURY_BRANDS and r["level"] == "轿车"),
    ("四驱越野车",
     {"zh": "四驱越野车", "en": "4x4 off-road vehicle", "ru": "полноприводный внедорожник",
      "fr": "4x4 tout-terrain"},
     lambda r: r["drive"] == "四驱" and "越野" in r["tags"]),
    ("准新车",
     {"zh": "准新车", "en": "nearly new car", "ru": "почти новый автомобиль", "fr": "voiture quasi neuve"},
     lambda r: r["year"] >= 2023 and r["mileage"] <= 1.0),
]
CONSTRAINTS = [
    ("8000美元以内",
     {"zh": "8000美元以内的车", "en": "cars under $8,000", "ru": "автомобиль до 8000 долларов",
      "fr": "voiture à moins de 8000 dollars"},
     lambda r: r["price_usd"] <= 8000),
    ("2022年上牌的丰田",
     {"zh": "2022年上牌的丰田", "en": "Toyota registered in 2022", "ru": "Тойота 2022 года",
      "fr": "Toyota de 2022"},
     lambda r: r["brand"] == "丰田" and r["year"] == 2022),
    ("2.5万美元以上的新能源SUV",
     {"zh": "2.5万美元以上的新能源SUV", "en": "electric SUV over $25,000",
      "ru": "электрический кроссовер дороже 25000 долларов", "fr": "SUV électrique à plus de 25000 dollars"},
     lambda r: r["price_usd"] >= 25000 and r["level"] == "SUV" and r["energy"] in NEW_ENERGY),
]


def build_listings():
    colors = ("白色", "黑色", "银灰色", "蓝色", "红色")
    rows = []
    for brand, series, level, energy, seats, drive, variants in MODELS:
        for year, trim, price_usd, mileage, tag_text in variants:
            tags = tag_text.split()
            features = "、".join(TAG_TEXT.get(tag, tag) for tag in tags)
            text = (
                f"{year}款 {brand} {series} {trim}，{level}，{energy}，{seats}座，{drive}，"
                f"{colors[len(rows) % len(colors)]}，{mileage}万公里，{features}，车况良好可出口"
            )
            rows.append({
                "title": f"{year}款 {brand} {series} {trim}",
                "text": text,
                "brand": brand,
                "series": series,
                "level": level,
                "energy": energy,
                "seats": seats,
                "drive": drive,
                "year": year,
                "mileage": mileage,
                "price_usd": price_usd,
                "tags": tags,
            })
    return rows


def build_lexicon():
    # 词典要收全：级别、能源、座位、标签、品牌车系，以及同义词的每一个说法
    words = set(SYNONYMS) | set(EXPANSIONS) | set(TAG_TEXT) | ENERGY_SET
    words |= {"两驱", "四驱", "家用", "越野", "豪华", "准新车", "万公里"}
    words |= {f"{seats}座" for _, _, _, _, seats, _, _ in MODELS}
    for brand, series, level, *_ in MODELS:
        words.update((brand, series, level))
    return {word.lower() for word in words}


class LexicalTokenizer:
    """词典最长匹配加英文、数字、西里尔字母串，等价于搜索引擎里配好词典分词的关键词列。"""

    def __init__(self, lexicon):
        self.words = sorted(lexicon, key=len, reverse=True)
        self.alnum = re.compile(r"[a-z0-9]+")
        self.cyrillic = re.compile(r"[а-яё]+")

    def tokenize(self, text):
        text = text.lower()
        tokens, pos = [], 0
        while pos < len(text):
            hit = next((word for word in self.words if text.startswith(word, pos)), None)
            if hit:
                tokens.append(hit)
                pos += len(hit)
                continue
            match = self.alnum.match(text, pos) or self.cyrillic.match(text, pos)
            if match:
                tokens.append(match.group())
                pos = match.end()
                continue
            pos += 1
        return [SYNONYMS.get(token, token) for token in tokens]

    def query_tokens(self, text, use_alias):
        tokens = self.tokenize(text)
        if use_alias:
            tokens = [next((zh for zh, aliases in ALIASES.items() if token in aliases), token)
                      for token in tokens]
        expanded = []
        for token in tokens:
            expanded.extend(EXPANSIONS.get(token, (token,)))
        return expanded


class BM25Index:
    def __init__(self, tokenized_docs, k1=1.2, b=0.75):
        self.term_freqs = [Counter(tokens) for tokens in tokenized_docs]
        self.doc_count = len(tokenized_docs)
        self.doc_len = np.array([len(tokens) for tokens in tokenized_docs], dtype=float)
        self.avg_len = self.doc_len.mean()
        self.doc_freq = Counter(token for freq in self.term_freqs for token in freq)
        self.k1, self.b = k1, b

    def search(self, query_tokens):
        scores = np.zeros(self.doc_count)
        for token in set(query_tokens):
            df = self.doc_freq[token]
            if not df:
                continue
            idf = math.log(1 + (self.doc_count - df + 0.5) / (df + 0.5))
            for i, freq in enumerate(self.term_freqs):
                tf = freq[token]
                if tf:
                    norm = 1 - self.b + self.b * self.doc_len[i] / self.avg_len
                    scores[i] += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        order = sorted(range(self.doc_count), key=lambda i: (-scores[i], i))
        return [(i, float(scores[i])) for i in order[:TOP] if scores[i] > 0]


class DenseIndex:
    def __init__(self, model_name, offline, texts):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=offline)
        self.model = AutoModel.from_pretrained(model_name, local_files_only=offline).eval()
        started = time.perf_counter()
        self.vectors = self.embed(texts, max_length=256)
        # 文档里估算“全量车源向量化要多久”的依据，所以单独计时
        self.encode_seconds = time.perf_counter() - started

    def embed(self, texts, max_length):
        batch = self.tokenizer(texts, padding=True, truncation=True, max_length=max_length,
                               return_tensors="pt")
        with torch.no_grad():
            hidden = self.model(**batch).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(hidden, dim=-1)

    def search(self, text):
        # 相似度留在 torch 里算：本机 numpy 走 Accelerate，matmul 会报一串假的溢出告警
        sims = (self.embed([text], max_length=64)[0] @ self.vectors.T).numpy()
        assert np.isfinite(sims).all()
        order = sorted(range(len(sims)), key=lambda i: (-sims[i], i))
        return [(i, float(sims[i])) for i in order[:TOP]]


def ranks(scored):
    return [doc for doc, _ in scored]


def rrf_fuse(rankings, k=RRF_K):
    scores = Counter()
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] += 1.0 / (k + rank)
    return [doc for doc, _ in scores.most_common(TOP)]


def weighted_fuse(lexical, semantic, normalize, alpha=0.5):
    lex_scores = dict(lexical)
    sem_scores = dict(semantic)
    if normalize and len(lexical) > 1:
        values = np.array([score for _, score in lexical])
        low, high = values.min(), values.max()
        if high > low:
            lex_scores = {doc: (score - low) / (high - low) for doc, score in lexical}
    docs = sorted(lex_scores.keys() | sem_scores.keys())

    def fused(doc):
        return alpha * lex_scores.get(doc, 0) + (1 - alpha) * sem_scores.get(doc, 0)

    return sorted(docs, key=lambda doc: (-fused(doc), doc))[:TOP]


def recall_at(ranking, gold, k):
    return len(set(ranking[:k]) & gold) / len(gold)


def mrr_at(ranking, gold, k=MRR_K):
    return next((1.0 / rank for rank, doc in enumerate(ranking[:k], start=1) if doc in gold), 0.0)


def summarize(records, method):
    """一条查询集合在一个方法下的 Recall@5 / Recall@20 / MRR@10。"""
    return tuple(np.mean([recall_at(r[4][method], r[3], k) for r in records]) for k in RECALL_KS) + (
        np.mean([mrr_at(r[4][method], r[3]) for r in records]),
    )


def format_summary(values):
    return " /".join(f"{value:5.2f}" for value in values)


def run_query(bm25, dense, tokenizer, text):
    lexical = bm25.search(tokenizer.query_tokens(text, use_alias=False))
    aliased = bm25.search(tokenizer.query_tokens(text, use_alias=True))
    semantic = dense.search(text)
    return {
        "BM25": ranks(lexical),
        "BM25+别名": ranks(aliased),
        "向量": ranks(semantic),
        "RRF": rrf_fuse([ranks(lexical), ranks(semantic)]),
        "别名+RRF": rrf_fuse([ranks(aliased), ranks(semantic)]),
        "原分相加": weighted_fuse(lexical, semantic, normalize=False),
        "归一后相加": weighted_fuse(lexical, semantic, normalize=True),
    }, lexical, semantic


def evaluate_queries(bm25, dense, tokenizer, listings, specs):
    """返回 [(名称, 语言, 查询文本, 金标集合, {方法: 排序})]。"""
    records = []
    for name, texts, predicate in specs:
        gold = {i for i, row in enumerate(listings) if predicate(row)}
        assert len(gold) >= 2, f"{name} 的金标集合太小"
        for lang in LANGS:
            rankings, _, _ = run_query(bm25, dense, tokenizer, texts[lang])
            records.append((name, lang, texts[lang], gold, rankings))
    return records


def print_intent_tables(records):
    methods = ["BM25", "BM25+别名", "向量", "RRF", "别名+RRF"]
    print(f"[表 1] 意图类查询（9 个意图，按语言平均）：Recall@{RECALL_KS[0]} / Recall@{RECALL_KS[1]} / MRR@{MRR_K}")
    print(f"{'方法':<12}" + "".join(f"{lang:>20}" for lang in LANGS))
    for method in methods:
        cells = [format_summary(summarize([r for r in records if r[1] == lang], method)) for lang in LANGS]
        print(f"{method:<12}" + "".join(f"{cell:>20}" for cell in cells))
    foreign = [r for r in records if r[1] != "zh"]
    hit = {m: sum(1 for r in foreign if set(r[4][m][:RECALL_KS[1]]) & r[3]) for m in methods}
    print(f"     非中文查询 {len(foreign)} 条里，前 {RECALL_KS[1]} 条至少命中 1 台金标车的条数：{hit}")
    print(f"     参照：同一个意思改用中文查，向量 Recall@{RECALL_KS[0]} = {summarize([r for r in records if r[1] == 'zh'], '向量')[0]:.2f}、"
          f"RRF = {summarize([r for r in records if r[1] == 'zh'], 'RRF')[0]:.2f}；"
          f"英俄法直接跨语言查向量平均 {summarize(foreign, '向量')[0]:.2f}、RRF {summarize(foreign, 'RRF')[0]:.2f}")
    print("     中文查询相当于外语被完美翻译后的上界：先做查询理解，再检索")


def print_per_intent(records, chinese_only, methods):
    scope = "中文" if chinese_only else "英俄法合计"

    def in_scope(record):
        return (record[1] == "zh") == chinese_only

    print(f"[表 2] {scope}：各意图的 Recall@{RECALL_KS[0]}")
    print(f"{'意图':<16}" + "".join(f"{m:>12}" for m in methods))
    for name, _, _ in INTENTS:
        picked = [r for r in records if r[0] == name and in_scope(r)]
        cells = [np.mean([recall_at(r[4][m], r[3], RECALL_KS[0]) for r in picked]) for m in methods]
        print(f"{name:<16}" + "".join(f"{cell:>12.2f}" for cell in cells))


def print_constraint_table(records):
    methods = ["BM25", "BM25+别名", "向量", "别名+RRF"]
    k = RECALL_KS[1]
    print(f"[表 3] 硬约束类查询（3 个约束，按语言平均）：Recall@{k}")
    print(f"{'方法':<12}" + "".join(f"{lang:>10}" for lang in LANGS))
    for method in methods:
        cells = [np.mean([recall_at(r[4][method], r[3], k) for r in records if r[1] == lang]) for lang in LANGS]
        print(f"{method:<12}" + "".join(f"{cell:>10.2f}" for cell in cells))
    print(f"{'结构化过滤':<12}" + "".join(f"{1.0:>10.2f}" for _ in LANGS))
    print("     条件抽取正确时过滤是精确的；数值区间不能交给检索器，检索器只负责排序")


def print_fusion_table(records):
    print(f"[表 4] 融合方式对比（意图类 {len(records)} 条查询整体）："
          f"Recall@{RECALL_KS[0]} / Recall@{RECALL_KS[1]} / MRR@{MRR_K}")
    for method in ("原分相加", "归一后相加", "RRF"):
        print(f"{method:<12}{format_summary(summarize(records, method))}")


def print_example(listings, bm25, dense, tokenizer, spec):
    _, texts, predicate = spec
    text = texts["ru"]
    gold = sum(1 for row in listings if predicate(row))
    rankings, lexical, semantic = run_query(bm25, dense, tokenizer, text)
    names = "；".join(listings[doc]["title"] for doc in rankings["BM25"][:3]) or "一条都没召回"
    print(f"[示例] 俄语查询「{text}」，金标 {gold} 台：")
    print(f"     BM25   {names}")
    for method in ("向量", "RRF"):
        top = "；".join(listings[doc]["title"] for doc in rankings[method][:3])
        marks = " ".join("对" if predicate(listings[doc]) else "错" for doc in rankings[method][:3])
        print(f"     {method:<5}{top}  命中 {marks}")
    print(f"     BM25 最高分 {lexical[0][1] if lexical else 0:.2f}，向量最高余弦 {semantic[0][1]:.3f}"
          "：两路分数量纲不同，不能直接相加")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--offline", action="store_true", help="模型已在本地时不去网络解析")
    args = parser.parse_args()

    listings = build_listings()
    tokenizer = LexicalTokenizer(build_lexicon())
    bm25 = BM25Index([tokenizer.tokenize(row["text"]) for row in listings])
    dense = DenseIndex(args.model, args.offline, [row["text"] for row in listings])
    print(f"车源 {len(listings)} 条，{len({row['brand'] for row in listings})} 个品牌；"
          f"向量模型 {args.model}，维度 {dense.vectors.shape[1]}；torch {torch.__version__}")
    print(f"向量化耗时：{len(listings)} 条车源文案批量编码 {dense.encode_seconds:.2f} 秒，"
          f"平均每条 {dense.encode_seconds * 1000 / len(listings):.0f} 毫秒（CPU，随机器不同而变）")

    intents = evaluate_queries(bm25, dense, tokenizer, listings, INTENTS)
    constraints = evaluate_queries(bm25, dense, tokenizer, listings, CONSTRAINTS)
    print_intent_tables(intents)
    print_per_intent(intents, True, ("BM25", "向量", "RRF"))
    print_per_intent(intents, False, ("BM25", "BM25+别名", "向量", "别名+RRF"))
    print_constraint_table(constraints)
    print_fusion_table(intents)
    print_example(listings, bm25, dense, tokenizer, INTENTS[0])


if __name__ == "__main__":
    main()
