"""
Embedding multilingual-e5-small chạy onnxruntime (bản ONNX int8 của Xenova, ~118MB) + tokenizers.
Dùng tiền tố "query: " / "passage: " như hướng dẫn của e5. Mean pooling theo attention mask, chuẩn hoá L2.
Dùng lại được cho content_fit (độ hợp ngách) sau này.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger("koc_content.embed")

MAX_TOKENS = 256
BATCH = 32


class E5Embedder:

    def __init__(self, repo: str, revision: str | None, cache_dir: str, threads: int,
                 onnx_file: str = "onnx/model_quantized.onnx"):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        model_path = hf_hub_download(repo, onnx_file, revision=revision, cache_dir=cache_dir)
        tok_path = hf_hub_download(repo, "tokenizer.json", revision=revision, cache_dir=cache_dir)
        self.version = f"{repo}@{Path(model_path).parent.parent.name if 'onnx/' in onnx_file else Path(model_path).parent.name}"
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}
        self.tokenizer = Tokenizer.from_file(tok_path)
        self.tokenizer.enable_truncation(MAX_TOKENS)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("<pad>") or 1, pad_token="<pad>")
        log.info("Embedding sẵn sàng: %s (inputs %s)", self.version, sorted(self.inputs))

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed(["query: " + text])[0]

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._embed(["passage: " + t for t in texts])

    def _embed(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), BATCH):
            enc = self.tokenizer.encode_batch(texts[i:i + BATCH])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.inputs:
                feeds["token_type_ids"] = np.zeros_like(ids)
            hidden = self.session.run(None, {k: v for k, v in feeds.items() if k in self.inputs})[0]
            m = mask[..., None].astype(np.float32)
            pooled = (hidden * m).sum(axis=1) / np.clip(m.sum(axis=1), 1e-9, None)
            out.append(pooled / np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None))
        return np.vstack(out).astype(np.float32)
