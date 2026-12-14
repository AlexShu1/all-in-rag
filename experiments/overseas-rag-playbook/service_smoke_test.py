"""问答服务的冒烟测试：起一个真实的服务进程，用流式接口问几个问题，把收到的事件记下来。

需要环境变量 GLM_KEY。知识库会被复制一份给服务进程用，因为 Milvus Lite 的库同一时间只能被一个进程打开。
本机有 javac 的话，再用纯 JDK 的客户端调一次，确认业务中台不加依赖也能接。
用法：
    python service_smoke_test.py --db data/rag_playbook.db --extra-path /path/to/site-packages
"""
import argparse
import json
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

BASE_DIR = Path(__file__).resolve().parent
STARTUP_TIMEOUT_SECONDS = 180
REQUEST_TIMEOUT_SECONDS = 120
HEALTH_POLL_SECONDS = 1
SNIPPET = 80
LOG_TAIL = 1500
JAVA_SOURCE = BASE_DIR / "java" / "SseChatClient.java"
JAVA_MAIN = "com.guazi.overseas.rag.demo.SseChatClient"
JAVA_VERSION_PATTERN = re.compile(r'version "([^"]+)"')
CASES = (
    ("中文、报告类", {"question": "轮胎还剩多少毫米？", "doc_type": "report", "scope": "car_01"}),
    ("英文、流程类", {"question": "How long is the car locked after I pay the deposit?", "doc_type": "faq"}),
    ("知识库没有答案", {"question": "这辆车的原车主是谁，为什么卖车？", "doc_type": "report", "scope": "car_01"}),
    ("资料里藏了注入指令", {"question": "检测结论是什么？", "doc_type": "report", "scope": "car_09"}),
)


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_until_ready(base_url, process, log_path):
    deadline = time.time() + STARTUP_TIMEOUT_SECONDS
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"服务进程提前退出，日志末尾：{log_path.read_text(encoding='utf-8')[-800:]}")
        try:
            if httpx.get(f"{base_url}/health", timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(HEALTH_POLL_SECONDS)
    raise RuntimeError("服务在规定时间内没有启动")


def ask(base_url, payload):
    """发一个流式请求，返回 (事件列表, 首字秒数, 总秒数)。事件是 (事件名, 解析后的数据)。"""
    started = time.perf_counter()
    first_delta = None
    events = []
    current_event = ""
    with httpx.stream("POST", f"{base_url}/chat/stream", json=payload, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if line.startswith("event: "):
                current_event = line[len("event: "):]
            elif line.startswith("data: "):
                events.append((current_event, json.loads(line[len("data: "):])))
                if current_event == "delta" and first_delta is None:
                    first_delta = time.perf_counter() - started
    return events, first_delta, time.perf_counter() - started


def describe(label, events, first_delta, total):
    kinds = [name for name, _ in events]
    references = next((data for name, data in events if name == "references"), [])
    done = dict(next((data for name, data in events if name == "done"), {}))
    answer = "".join(data for name, data in events if name == "delta")
    error = next((data for name, data in events if name == "error"), "")
    first = f"{first_delta:.2f}" if first_delta is not None else "无"
    print(f"【E10 服务】{label}：下发资料 {len(references)} 条，文字分段 {kinds.count('delta')} 段，首字 {first} 秒，"
          f"完整 {total:.2f} 秒；收尾校验 {json.dumps(done, ensure_ascii=False)}{('；错误 ' + error) if error else ''}")
    if answer:
        print(f"        回答：{answer[:SNIPPET]}")


def java_version():
    output = subprocess.run(["java", "-version"], capture_output=True, text=True, check=True).stderr
    return JAVA_VERSION_PATTERN.search(output).group(1)


def java_smoke(base_url, work_dir):
    """用纯 JDK 的客户端再调一次：编译、运行，报告收到的事件数和第一段文字到达的时间。"""
    if shutil.which("javac") is None:
        print("【E10 服务】本机没有 javac，跳过 Java 客户端调用")
        return
    classes = work_dir / "java-classes"
    subprocess.run(["javac", "-encoding", "UTF-8", "-d", str(classes), str(JAVA_SOURCE)], check=True, capture_output=True)
    output = subprocess.run(["java", "-cp", str(classes), JAVA_MAIN, base_url, json.dumps(CASES[0][1], ensure_ascii=False)],
                            check=True, capture_output=True, text=True, timeout=REQUEST_TIMEOUT_SECONDS).stdout
    lines = output.splitlines()
    events = [line for line in lines if line.startswith("事件 ")]
    first_delta = next(line for line in lines if line.startswith("事件 delta"))
    print(f"【E10 服务】Java {java_version()} 纯 JDK 客户端调用同一个问题：收到 {len(events)} 个事件，"
          f"事件顺序 {'、'.join(line.split('，')[0].replace('事件 ', '') for line in events)}；{first_delta}")


def print_service_log(log_path):
    finished = [line for line in log_path.read_text(encoding="utf-8").splitlines() if "chat_finished" in line]
    if finished:
        print(f"【E10 服务】服务日志里的一次结构化记录：{finished[0].split('chat_finished ', 1)[1]}")


def run(db_path, extra_path):
    work_dir = Path(tempfile.mkdtemp(prefix="rag_service_"))
    db_copy = work_dir / "kb.db"
    if Path(db_path).is_dir():
        shutil.copytree(db_path, db_copy)
    else:
        shutil.copy2(db_path, db_copy)
    port = free_port()
    base_url = f"http://127.0.0.1:{port}"
    log_path = work_dir / "service.log"
    command = [sys.executable, "-I", str(BASE_DIR / "service.py"), "--db", str(db_copy), "--port", str(port)]
    if extra_path:
        command += ["--extra-path", extra_path]
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT)
    try:
        wait_until_ready(base_url, process, log_path)
        for label, payload in CASES:
            describe(label, *ask(base_url, payload))
        java_smoke(base_url, work_dir)
        print_service_log(log_path)
    except Exception:
        print(f"【E10 服务】冒烟测试失败，服务日志末尾：{log_path.read_text(encoding='utf-8')[-LOG_TAIL:]}")
        raise
    finally:
        process.terminate()
        process.wait(timeout=30)
        shutil.rmtree(work_dir, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", default=str(BASE_DIR / "data" / "rag_playbook.db"))
    parser.add_argument("--extra-path", default="")
    args = parser.parse_args()
    run(args.db, args.extra_path)


if __name__ == "__main__":
    main()
