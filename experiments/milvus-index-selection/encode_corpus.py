"""把仓库里的文本切成小块，用 BGE-M3 向量化，存成缓存文件。

单独一个脚本、单独一个进程跑：向量化要加载 torch，而加载了 torch 的进程再用本机版向量库建图索引会崩溃（见 E1）。
用法：
    python encode_corpus.py --repo 仓库根目录 --model BGE-M3 模型目录 --out 缓存文件.npz
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import VECTOR_DIM, collect_chunks  # noqa: E402

ENCODE_BATCH_SIZE = 64
ENCODE_MAX_LENGTH = 128


def encode_texts(texts, model_path):
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModel.from_pretrained(model_path, local_files_only=True).eval().to(device)
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(texts), ENCODE_BATCH_SIZE):
            batch = tokenizer(texts[start:start + ENCODE_BATCH_SIZE], padding=True, truncation=True,
                              max_length=ENCODE_MAX_LENGTH, return_tensors="pt").to(device)
            vectors.append(model(**batch).last_hidden_state[:, 0].float().cpu())
        if device == "mps":
            torch.mps.synchronize()
    # 取 [CLS] 向量再做 L2 归一化，这样点积就是余弦相似度
    return torch.nn.functional.normalize(torch.cat(vectors), p=2, dim=1).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", required=True, help="仓库根目录")
    parser.add_argument("--model", required=True, help="BGE-M3 模型目录")
    parser.add_argument("--out", required=True, help="缓存文件")
    args = parser.parse_args()
    texts = collect_chunks(args.repo)
    started = time.perf_counter()
    vectors = encode_texts(texts, args.model)
    if vectors.shape[1] != VECTOR_DIM:
        raise SystemExit(f"向量维度是 {vectors.shape[1]}，实验按 {VECTOR_DIM} 维设计的")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, vectors=vectors)
    print(f"【数据】文本块 {len(texts)} 条，向量化 {len(texts) / (time.perf_counter() - started):.0f} 条每秒", flush=True)


if __name__ == "__main__":
    main()
