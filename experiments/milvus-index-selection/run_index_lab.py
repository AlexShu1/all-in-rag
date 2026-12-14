"""一条命令跑完全部实验，输出就是文档里引用的 results.log。

每个阶段一个子进程：有的尝试会让进程直接崩溃（比如先加载 torch 再建索引），分开跑才不会一处崩了全部结果都没了。

    support     E1 本机支持哪些索引、功能和写法
    baseline    E2 暴力检索基准，以及自动选型到底选了什么
    hnsw        E2 HNSW 和 HNSW_SQ 的查询参数 ef
    ivf         E2 IVF_FLAT 和 IVF_SQ8 的查询参数 nprobe
    buildparams E2 建索引参数有没有被本机版用上
    unlisted    E2 未列入支持范围的类型
    filter      E3 过滤条件对召回、返回条数、延迟的影响
    topk        E4 返回条数变多后的延迟
    realscale   E6 真实向量从两千条加到一万条
    files       E7 库文件里原始数据和索引文件各占多少
    scale       E5 规模实验（合成向量）

用法：
    python run_index_lab.py --model /path/to/bge-m3 [--cache 本机缓存.npz] [--rows 条数] [--stages support,baseline,...]
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_LEVELS_UP = 2
REAL_STAGES = ("baseline", "hnsw", "ivf", "buildparams", "unlisted", "filter", "topk", "realscale", "files")
STAGES = ("support",) + REAL_STAGES + ("scale",)
CACHE_NAME = "real_vectors.npz"
sys.path.insert(0, str(HERE))

from dataset import MAX_CHUNKS  # noqa: E402
from index_lab import run_stage  # noqa: E402


def run_subprocess(command, label):
    done = subprocess.run(command)
    if done.returncode != 0:
        print(f"【阶段失败】{label} 退出码 {done.returncode}，后面的阶段继续", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="BGE-M3 模型目录")
    parser.add_argument("--repo", default=str(HERE.parents[REPO_LEVELS_UP]), help="仓库根目录，取里面的文本当语料")
    parser.add_argument("--cache", help="真实向量缓存的保存位置；不给就临时算一份")
    parser.add_argument("--rows", type=int, default=MAX_CHUNKS, help="真实向量的条数")
    parser.add_argument("--sizes", default="10000,100000", help="规模实验的条数，逗号分隔")
    parser.add_argument("--stages", default=",".join(STAGES), help=f"要跑的阶段，可选 {', '.join(STAGES)}")
    parser.add_argument("--only", choices=STAGES, help="内部使用：只跑一个阶段")
    return parser.parse_args()


def child_command(args, stage):
    command = [sys.executable, "-I", str(HERE / "run_index_lab.py"), "--only", stage]
    return command + (["--cache", args.cache] if args.cache else [])


def run_single(args):
    if args.only == "scale":
        run_subprocess([sys.executable, "-I", str(HERE / "scale_lab.py"), "--sizes", args.sizes], "scale")
        return
    if args.only == "support":
        run_subprocess([sys.executable, "-I", str(HERE / "support_matrix.py")], "support")
        return
    vectors = np.load(args.cache)["vectors"][:args.rows]
    print(f"【数据】真实文本块 {len(vectors)} 条，每条 {vectors.shape[1]} 维", flush=True)
    with tempfile.TemporaryDirectory() as work_dir:
        run_stage(args.only, work_dir, vectors)


def ensure_vectors(args):
    """真实向量算一次要两分钟，先算好存成文件，各阶段子进程直接读。向量化必须单独起进程，原因见 encode_corpus.py。"""
    cache = Path(args.cache) if args.cache else Path(tempfile.mkdtemp()) / CACHE_NAME
    if not cache.exists():
        if not args.model:
            raise SystemExit("没有现成的向量缓存，需要用 --model 指定模型现场向量化")
        run_subprocess([sys.executable, "-I", str(HERE / "encode_corpus.py"), "--repo", args.repo,
                        "--model", args.model, "--out", str(cache)], "encode")
    return str(cache)


def main():
    args = parse_args()
    if args.only:
        if args.only in REAL_STAGES:
            args.cache = ensure_vectors(args)
        run_single(args)
        return
    stages = [stage.strip() for stage in args.stages.split(",") if stage.strip()]
    if any(stage in REAL_STAGES for stage in stages):
        args.cache = ensure_vectors(args)
    for stage in stages:
        run_subprocess(child_command(args, stage), stage)


if __name__ == "__main__":
    main()
