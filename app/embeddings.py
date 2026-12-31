"""Local semantic embeddings offloaded from the LLM.

Uses all-MiniLM-L6-v2 quantized ONNX via onnxruntime on CPU (~22 MB, ~3 ms/call)
with a pure-Python WordPiece tokenizer and an in-memory cache. Falls back to a
fast deterministic 384-d bag-of-words + trigram vector when ONNX is unavailable.
"""
from __future__ import annotations

import hashlib
import os
import re
import threading
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

DIM = 384
TOKEN_RE = re.compile(r"[a-z0-9']+|[^\s\w]")


class _WordPieceTokenizer:
    def __init__(self, vocab_path: Path, max_len: int = 128):
        self.max_len = max_len
        self.vocab: Dict[str, int] = {}
        with vocab_path.open(encoding="utf-8") as f:
            for i, line in enumerate(f):
                self.vocab[line.rstrip("\n")] = i
        self.cls_id = self.vocab.get("[CLS]", 101)
        self.sep_id = self.vocab.get("[SEP]", 102)
        self.unk_id = self.vocab.get("[UNK]", 100)

    def encode(self, text: str) -> List[int]:
        ids = [self.cls_id]
        for tok in TOKEN_RE.findall(text.lower()):
            if len(ids) >= self.max_len - 1:
                break
            if tok in self.vocab:
                ids.append(self.vocab[tok])
                continue
            # Greedy longest-match WordPiece
            start = 0
            sub_ids: List[int] = []
            bad = False
            while start < len(tok):
                end = len(tok)
                found = None
                while start < end:
                    piece = tok[start:end] if start == 0 else "##" + tok[start:end]
                    if piece in self.vocab:
                        found = self.vocab[piece]
                        break
                    end -= 1
                if found is None:
                    bad = True
                    break
                sub_ids.append(found)
                start = end
            if bad:
                ids.append(self.unk_id)
            else:
                ids.extend(sub_ids[: max(0, self.max_len - 1 - len(ids))])
        ids.append(self.sep_id)
        return ids


class LocalEmbedder:
    def __init__(self, model_dir: Optional[str] = None):
        self.model_dir = Path(model_dir or os.environ.get("EMBED_MODEL_DIR", "/app/models/minilm"))
        self.backend = "hash-tfidf"
        self._session = None
        self._tokenizer: Optional[_WordPieceTokenizer] = None
        self._cache: Dict[str, np.ndarray] = {}
        self._lock = threading.Lock()
        self.cache_hits = 0
        self.cache_misses = 0
        self._try_load_onnx()

    def _try_load_onnx(self) -> None:
        onnx_path = self.model_dir / "model_quantized.onnx"
        vocab_path = self.model_dir / "vocab.txt"
        if not (onnx_path.is_file() and vocab_path.is_file()):
            return
        try:
            import onnxruntime as ort  # type: ignore

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            self._session = ort.InferenceSession(
                str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._tokenizer = _WordPieceTokenizer(vocab_path)
            self.backend = "minilm-onnx-int8"
        except Exception:
            self._session = None
            self._tokenizer = None
            self.backend = "hash-tfidf"

    def embed(self, text: str) -> np.ndarray:
        key = text.strip().lower()[:300]
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self.cache_hits += 1
                return cached
            self.cache_misses += 1

        if self._session is not None and self._tokenizer is not None:
            vec = self._embed_onnx(key)
        else:
            vec = self._embed_hash(key)

        with self._lock:
            if len(self._cache) > 8192:
                # Evict oldest quarter
                for k in list(self._cache.keys())[:2048]:
                    self._cache.pop(k, None)
            self._cache[key] = vec
        return vec

    def _embed_onnx(self, text: str) -> np.ndarray:
        assert self._session is not None and self._tokenizer is not None
        ids = self._tokenizer.encode(text)
        arr = np.array([ids], dtype=np.int64)
        mask = np.ones_like(arr, dtype=np.int64)
        ttype = np.zeros_like(arr, dtype=np.int64)
        inputs = {"input_ids": arr, "attention_mask": mask}
        in_names = {i.name for i in self._session.get_inputs()}
        if "token_type_ids" in in_names:
            inputs["token_type_ids"] = ttype
        out = self._session.run(None, inputs)[0]  # (1, seq, 384)
        vec = out[0].mean(axis=0).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-8 else vec

    @staticmethod
    def _embed_hash(text: str) -> np.ndarray:
        vec = np.zeros(DIM, dtype=np.float32)
        words = TOKEN_RE.findall(text)
        for w in words:
            if len(w) < 2:
                continue
            h = int.from_bytes(hashlib.blake2b(w.encode(), digest_size=4).digest(), "little")
            vec[h % DIM] += 2.0
            if len(w) >= 4:
                for i in range(len(w) - 2):
                    tri = w[i : i + 3]
                    ht = int.from_bytes(hashlib.blake2b(tri.encode(), digest_size=4).digest(), "little")
                    vec[ht % DIM] += 0.5
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-8 else vec

    @staticmethod
    def cosine(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b))
