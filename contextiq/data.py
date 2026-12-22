"""Pinned sources and artifact integrity checks."""

import hashlib
from pathlib import Path
from urllib.request import urlretrieve


CACHE = Path(".cache/v5")
BANK = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/"
TWEET = (
    "https://raw.githubusercontent.com/cardiffnlp/tweeteval/main/datasets/sentiment/"
)
CLINC = "https://raw.githubusercontent.com/clinc/oos-eval/master/data/"
ENCODER = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/321b1453a093b6ed637ddb765600dbdd288610c8/"
ROBERTA = "https://huggingface.co/Xenova/twitter-roberta-base-sentiment-latest/resolve/f3ec4d0925f90c3ca7ee7814f52d6ee7cf180445/"
SOURCES = {
    "sentiment_roberta.onnx": (
        ROBERTA + "onnx/model_quantized.onnx",
        "046f7e4cc46b399558fa9b2de966f6b0d42c69e4b01f582bfb4099b01a0bb5d7",
    ),
    "sentiment_roberta_tokenizer.json": (
        ROBERTA + "tokenizer.json",
        "1e6506713f00e34406a757acb80f9f3233c1c3950857d32bbc41bcd419d5d8b6",
    ),
    "bank_train.csv": (
        BANK + "train.csv",
        "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    ),
    "bank_test.csv": (
        BANK + "test.csv",
        "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
    ),
    "clinc.json": (
        CLINC + "data_full.json",
        "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0",
    ),
    "domains.json": (
        CLINC + "domains.json",
        "b947b579d3b8e74b06f93b01083d8efaff2888b43a3e362533bd88a6e1211b3a",
    ),
    "encoder.onnx": (
        ENCODER + "onnx/model_quint8_avx2.onnx",
        "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
    ),
    "tokenizer.json": (
        ENCODER + "tokenizer.json",
        "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    ),
}
for split, hashes in {
    "train": (
        "368f01052ea6fd8ffc408a2a2e6ac9669e31542581a0396ef16591ea26eb98a6",
        "122bfb1732fb6995b0e5c5f726c0ba457c469c3b6e60513007ce5037f23e65d4",
    ),
    "val": (
        "e5b021e6fc45064c260b09814b803d8f56cada519c4d952d72f43d48a350a964",
        "b4566926c72e2e4e2916c864def94e76c4cdde52446af2c7ba4fc2006e057e51",
    ),
    "test": (
        "09a93a55c63fd93f97485ef7302889d7edb4091cd49733aa37da094f0bfa0675",
        "6afb4afe9374d1f983bcf9a7c79b108d0f37fdf020a83f30488309bed215db9d",
    ),
}.items():
    for kind, sha in zip(("text", "labels"), hashes):
        SOURCES[f"sent_{split}_{kind}.txt"] = (TWEET + f"{split}_{kind}.txt", sha)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(name, cache=CACHE):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / name
    url, expected = SOURCES[name]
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
