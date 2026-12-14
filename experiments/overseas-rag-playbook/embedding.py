"""向量化（BGE-M3 稠密向量）和重排（bge-reranker-v2-m3），都在 CPU 上跑。"""
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

MAX_LENGTH = 512
ENCODE_BATCH_SIZE = 16
RERANK_BATCH_SIZE = 8
# 候选块都不长，重排时截到 256 个 token 就够，再长只是白耗 CPU
RERANK_MAX_LENGTH = 256


class DenseEncoder:
    """BGE-M3 的稠密向量：取 [CLS] 位置的隐藏层输出再做 L2 归一化，这样点积就是余弦相似度。"""

    def __init__(self, model_path):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_path, local_files_only=True).eval()

    def encode(self, texts, max_length=MAX_LENGTH, batch_size=ENCODE_BATCH_SIZE):
        vectors = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch = self.tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                                       max_length=max_length, return_tensors="pt")
                vectors.append(self.model(**batch).last_hidden_state[:, 0])
        matrix = torch.cat(vectors).float()
        return torch.nn.functional.normalize(matrix, p=2, dim=1).numpy()


class Reranker:
    """交叉编码器：把问题和候选块拼成一对一起送进模型，比向量相似度更准，但只能用于重排少量候选。"""

    def __init__(self, model_path):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True).eval()

    def score(self, query, texts, max_length=RERANK_MAX_LENGTH, batch_size=RERANK_BATCH_SIZE):
        scores = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch = self.tokenizer([query] * len(texts[start:start + batch_size]), texts[start:start + batch_size],
                                       padding=True, truncation=True, max_length=max_length, return_tensors="pt")
                scores.extend(self.model(**batch).logits.view(-1).float().tolist())
        return scores
