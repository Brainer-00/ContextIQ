"""Shared local RoBERTa ONNX inference for text and text-pair classification."""

import numpy as np

from .assets import CACHE, fetch

MAX_TOKENS = 128


class OnnxClassifier:
    def __init__(self, name, cache=CACHE, threads=4):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(
            str(fetch(f"{name}_tokenizer.json", cache))
        )
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(fetch(f"{name}.onnx", cache)),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.inputs = {i.name for i in self.session.get_inputs()}

    def token_count(self, text):
        return len(self.tokenizer.encode(text).ids)

    def logits(self, items):
        if not items:
            raise ValueError("No text provided")
        tokens = self.tokenizer.encode_batch(items)
        width = min(MAX_TOKENS, max(len(t.ids) for t in tokens))
        ids = np.ones((len(tokens), width), dtype=np.int64)
        mask = np.zeros_like(ids)
        types = np.zeros_like(ids)
        for i, token in enumerate(tokens):
            seq = token.ids[:width]
            if len(token.ids) > width:
                if isinstance(items[i], tuple):
                    raise ValueError("Text pair exceeds the verification token limit")
                seq[-1] = 2
            ids[i, : len(seq)] = seq
            mask[i, : len(seq)] = 1
            types[i, : len(seq)] = token.type_ids[: len(seq)]
        values = {"input_ids": ids, "attention_mask": mask, "token_type_ids": types}
        output = self.session.run(
            ["logits"], {name: values[name] for name in self.inputs}
        )[0]
        if output.ndim != 2 or not np.isfinite(output).all():
            raise ValueError("Invalid model logits")
        return output


def softmax(logits):
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)
