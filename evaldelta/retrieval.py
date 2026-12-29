"""Retrievers under test: BM25, dense (MiniLM) and a hybrid of the two."""

import hashlib
import re
from pathlib import Path

import numpy as np

CACHE = Path(".cache")
STOPWORDS = frozenset(
    "a an and are as at be by did do does for from had has have how in is it its of on or "
    "that the their there these they this to was were what when where which who whom why "
    "will with".split()
)


def tokenize(text: str, drop_stopwords: bool = False) -> list[str]:
    words = re.findall(r"\w+", text.lower())
    return [w for w in words if w not in STOPWORDS] if drop_stopwords else words


class BM25:
    def __init__(self, docs: dict[str, str], k1: float = 1.5, b: float = 0.75,
                 drop_stopwords: bool = False):
        self.ids = list(docs)
        self.drop_stopwords = drop_stopwords
        tokens = [tokenize(t, drop_stopwords) for t in docs.values()]
        lengths = np.array([len(t) for t in tokens])
        length_norm = k1 * (1 - b + b * lengths / lengths.mean())

        counts: dict[str, dict[int, int]] = {}
        for doc, words in enumerate(tokens):
            for word in words:
                counts.setdefault(word, {}).setdefault(doc, 0)
                counts[word][doc] += 1

        # Term weights do not depend on the query, so compute them once.
        self.postings = {}
        for word, by_doc in counts.items():
            doc_ids = np.fromiter(by_doc.keys(), int)
            tf = np.fromiter(by_doc.values(), float)
            idf = np.log(1 + (len(docs) - len(doc_ids) + 0.5) / (len(doc_ids) + 0.5))
            self.postings[word] = doc_ids, idf * tf * (k1 + 1) / (tf + length_norm[doc_ids])

    def search(self, query: str, k: int) -> list[str]:
        scores = np.zeros(len(self.ids))
        for word in tokenize(query, self.drop_stopwords):
            if word in self.postings:
                doc_ids, weights = self.postings[word]
                scores[doc_ids] += weights
        return [self.ids[i] for i in np.argsort(-scores, kind="stable")[:k]]


class MiniLM:
    """all-MiniLM-L6-v2 sentence embeddings through ONNX Runtime."""

    def __init__(self, model_dir="models/minilm", threads: int = 4):
        import onnxruntime as ort
        from tokenizers import Padding, Tokenizer, Truncation

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            f"{model_dir}/model.onnx", options, providers=["CPUExecutionProvider"]
        )
        tokenizer = Tokenizer.from_file(f"{model_dir}/tokenizer.json")
        tokenizer.truncation = Truncation(max_length=256)
        tokenizer.padding = Padding()
        self.tokenizer = tokenizer.compile()

    def encode(self, texts: list[str], batch: int = 32) -> np.ndarray:
        out = []
        for start in range(0, len(texts), batch):
            enc = self.tokenizer.encode_batch(texts[start : start + batch])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            hidden = self.session.run(
                None,
                {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)},
            )[0]
            mean = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
            out.append(mean / np.linalg.norm(mean, axis=1, keepdims=True))
        return np.concatenate(out)


class Dense:
    def __init__(self, docs: dict[str, str]):
        self.ids = list(docs)
        self.encoder = MiniLM()
        key = hashlib.sha256("\0".join(docs.values()).encode()).hexdigest()[:12]
        cached = CACHE / f"minilm-{key}.npy"
        if cached.exists():
            self.vectors = np.load(cached)
        else:
            self.vectors = self.encoder.encode(list(docs.values()))
            CACHE.mkdir(exist_ok=True)
            np.save(cached, self.vectors)

    def search(self, query: str, k: int) -> list[str]:
        scores = self.vectors @ self.encoder.encode([query])[0]
        return [self.ids[i] for i in np.argsort(-scores, kind="stable")[:k]]


class Hybrid:
    """Reciprocal rank fusion: score(doc) = sum of 1 / (60 + rank) over both lists."""

    def __init__(self, docs: dict[str, str], depth: int = 50, **bm25_options):
        self.retrievers = [BM25(docs, **bm25_options), Dense(docs)]
        self.depth = depth

    def search(self, query: str, k: int) -> list[str]:
        scores: dict[str, float] = {}
        for retriever in self.retrievers:
            for rank, doc in enumerate(retriever.search(query, self.depth), start=1):
                scores[doc] = scores.get(doc, 0.0) + 1 / (60 + rank)
        return sorted(scores, key=scores.get, reverse=True)[:k]


RETRIEVERS = {"bm25": BM25, "dense": Dense, "hybrid": Hybrid}
