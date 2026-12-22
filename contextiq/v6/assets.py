"""Pinned public pretrained assets and emotion evaluation data."""

from pathlib import Path
from urllib.request import urlretrieve

from contextiq.v5.data import digest

CACHE = Path(".cache/v6")
EMOTION = "https://huggingface.co/SamLowe/roberta-base-go_emotions-onnx/resolve/90ee0c1c4796d370e68968687b8ba51fc11224f4/"
NLI = "https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768/resolve/b95119ce93d3e065de6214e38cd4a97b0f2f2c6d/"
GO = "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/"
MASSIVE = "https://huggingface.co/datasets/AmazonScience/massive/resolve/1a5b2b362bcb4a6f5694396ee1ab577f91583ce2/en-US/"
BASIC = "https://huggingface.co/onnx-community/emotion-english-distilroberta-base-ONNX/resolve/f4407dc20b99ae081ab2e4f089595e70c1609f59/"
DAIR = "https://huggingface.co/datasets/dair-ai/emotion/resolve/cab853a1dbdf4c42c2b3ef2173804746df8825fe/split/"
ASSETS = {
    "dair-test.parquet": (
        DAIR + "test-00000-of-00001.parquet",
        "6f8407fa1ca9c310f55781f082ed73812f6551e8dda2c61973123a121869245b",
    ),
    "dair-validation.parquet": (
        DAIR + "validation-00000-of-00001.parquet",
        "c70f0e660b5ebd1ea9a37d2a851f516f08a6d6477cdfc11be204e22a2f1102fd",
    ),
    "basic.onnx": (
        BASIC + "onnx/model_quantized.onnx",
        "bb7779bc1a2c8019e52446219c00ac183432298578bb240ac241653559be16a4",
    ),
    "basic_tokenizer.json": (
        BASIC + "tokenizer.json",
        "4638eb0eae8b1e4dfd58155f9b2a798253ef06da7776a76d295e5c033f429f5a",
    ),
    "massive-train.parquet": (
        MASSIVE + "massive-train.parquet",
        "9c8b3ce8a96ec3b0d4aee104d8778d9f6bacdbd18f2cea232f6d8333d24401b1",
    ),
    "massive-validation.parquet": (
        MASSIVE + "massive-validation.parquet",
        "cf22bf142963c86ee164c5bb1fe22c67c1261df5c52dfd7217ea87b977c7bb43",
    ),
    "massive-test.parquet": (
        MASSIVE + "massive-test.parquet",
        "c418da9a5f3a7425b5cf44941bcea032a31040dbda2da85e0dd9323785c7731e",
    ),
    "emotion.onnx": (
        EMOTION + "onnx/model_quantized.onnx",
        "0c1981c5b479674747911c8e2228f0c4ec90bf47bf66e830f7d4fc62be082958",
    ),
    "emotion_tokenizer.json": (
        EMOTION + "tokenizer.json",
        "90e2336a1cdacffe5d4328ab323aa9e5c33889026e4e4881323bebdeeb0e179d",
    ),
    "nli.onnx": (
        NLI + "onnx/model_quint8_avx2.onnx",
        "44391a5241a62e0083c1a8899a71e69a092b95aea5ba89e14062925468eceac7",
    ),
    "nli_tokenizer.json": (
        NLI + "tokenizer.json",
        "82139106e603ee4e1d5bc99d056ccbed5a92bc24848b1b5a7137c26e00d0dbf6",
    ),
    "dev.tsv": (
        GO + "dev.tsv",
        "575489c079c9de1097062a01738f998590d6b7ead66dd1c9fd1d2ba01fd8bc62",
    ),
    "test.tsv": (
        GO + "test.tsv",
        "0587b2dd8b27b97352adbfc3fb083d46005c8946657fdc2b1ca8b1cc7f1f8be4",
    ),
    "emotions.txt": (
        GO + "emotions.txt",
        "45c3ef86782d2a4d7fedcd6d8c111aa0d0e94720689bd164fac94fefb4495a89",
    ),
}


def fetch(name, cache=CACHE):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / name
    url, expected = ASSETS[name]
    if not path.exists():
        temp = path.with_suffix(path.suffix + ".part")
        urlretrieve(url, temp)
        if digest(temp) != expected:
            temp.unlink()
            raise ValueError(f"Checksum mismatch: {name}")
        temp.replace(path)
    if digest(path) != expected:
        raise ValueError(f"Checksum mismatch: {name}")
    return path
