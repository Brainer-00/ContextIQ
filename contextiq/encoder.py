"""Frozen quantized MiniLM token encoder, shared by both classifiers."""

from pathlib import Path

import numpy as np

from .data import CACHE, fetch

LENGTH = 64
DIM = 384


class Encoder:
    def __init__(self, cache=CACHE, threads=4):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        cache = Path(cache)
        self.tokenizer = Tokenizer.from_file(str(fetch("tokenizer.json", cache)))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(fetch("encoder.onnx", cache)),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def token_count(self, text):
        return len(self.tokenizer.encode(text).ids)

    def encode(self, texts):
        texts = list(texts)
        if not texts:
            raise ValueError("No text provided")
        tokens = self.tokenizer.encode_batch(texts)
        width = max(2, min(LENGTH, max(len(t.ids) for t in tokens)))
        ids = np.zeros((len(texts), width), dtype=np.int64)
        mask = np.zeros_like(ids)
        for i, t in enumerate(tokens):
            seq = t.ids[:width]
            if len(t.ids) > width:
                seq[-1] = 102  # SEP is retained after truncation
            ids[i, : len(seq)] = seq
            mask[i, : len(seq)] = 1
        features = self.session.run(
            ["last_hidden_state"],
            {
                "input_ids": ids,
                "attention_mask": mask,
                "token_type_ids": np.zeros_like(ids),
            },
        )[0]
        output = np.zeros((len(texts), LENGTH, DIM), dtype=np.float16)
        # Ignore special and padding tokens in both classifier heads.
        mask[ids == 101] = 0
        mask[ids == 102] = 0
        output[:, :width, :] = features * mask[:, :, None]
        return output

    def embeddings(self, rows, path, batch=128):
        """Disk-backed feature cache tied to the exact rows by its caller."""
        from numpy.lib.format import open_memmap

        temp = path.with_suffix(".part.npy")
        out = open_memmap(
            temp, mode="w+", dtype=np.float16, shape=(len(rows), LENGTH, DIM)
        )
        for i in range(0, len(rows), batch):
            out[i : i + batch] = self.encode([t for t, _ in rows[i : i + batch]])
            if i % max(batch * 20, 256) == 0:
                print(f"{path.stem}: {i}/{len(rows)}", flush=True)
        out.flush()
        del out
        temp.replace(path)
        return np.load(path, mmap_mode="r")
