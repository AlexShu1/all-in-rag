"""核对文档和日志：文档里标了【实测】的行，其中的比例、毫秒、MB、秒、条数都必须能在结果日志里原样找到。

重跑实验以后日志变了，文档里的数字可能过期，用它找出来：

    python -I check_doc.py <文档.md> <results.log>

由日志直接生成的表格一定对得上，这里主要抓正文里手写的数字。
"""
import re
import sys
from pathlib import Path

LABEL = "【实测】"
NUMBER_PATTERN = re.compile(r"\d+\.\d%|\d+\.\d+ 毫秒|\d+\.\d+ MB|\d+\.\d 秒|平均(?:只)?返回 \d+\.\d 条")
SNIPPET_WIDTH = 90


def numbers_in(line):
    """取出这一行里带单位或带小数的实测数字；条数那一种只取数字本身。"""
    return [found.split("返回 ")[1] if "返回" in found else found.split(" ")[0] for found in NUMBER_PATTERN.findall(line)]


def main():
    document = Path(sys.argv[1]).read_text(encoding="utf-8")
    log = Path(sys.argv[2]).read_text(encoding="utf-8")
    checked = missing = 0
    for number, line in enumerate(document.splitlines(), start=1):
        if LABEL not in line:
            continue
        for value in numbers_in(line):
            checked += 1
            if value not in log:
                missing += 1
                print(f"第 {number} 行的数字 {value} 在日志里找不到：{line[:SNIPPET_WIDTH]}")
    print(f"核对了 {checked} 个数字，找不到的 {missing} 个")
    if missing:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
