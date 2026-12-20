"""Train and lock identical-data MLP/CNN comparisons on DBpedia entity abstracts."""
import argparse
import json
import locale
import codecs
import time
from pathlib import Path

import numpy as np
from contextiq.embeddings import glove_matrix
from contextiq.v2.data import CACHE as CLINC_CACHE, SOURCES, load_task
from contextiq.v4.data import CACHE, GLOVE_URL, GLOVE_MD5, LABELS, digest, fetch, load
from contextiq.v4.policy import choose

ARCHITECTURES = ("mlp", "cnn")


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def external_requests(cache, split, seed=2026, count=500):
    """External rejection benchmark, not training data for either classifier."""
    from urllib.request import urlretrieve
    cache.mkdir(parents=True, exist_ok=True)
    path = cache/"clinc.json"
    if not path.exists():
        temp = path.with_suffix(".part")
        urlretrieve(SOURCES["clinc.json"], temp)
        temp.replace(path)
    rows, _, _ = load_task("intent", cache)
    candidates = [text for text, _ in rows[split]]
    ids = np.random.default_rng(seed).choice(len(candidates), count, replace=False)
    return [candidates[i] for i in ids]


def tf_dataset(x, y, batch, shuffle=False, seed=42):
    import tensorflow as tf
    ds = tf.data.Dataset.from_tensor_slices((x,y))
    if shuffle:
        ds = ds.shuffle(len(y), seed=seed)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    return ds.batch(batch).with_options(options).prefetch(1)


def predict_batches(model, texts, batch=256):
    import tensorflow as tf
    return np.concatenate([model(tf.constant(texts[i:i+batch]), training=False).numpy()
                           for i in range(0, len(texts), batch)])


def require_utf8():
    if codecs.lookup(locale.getpreferredencoding(False)).name != "utf-8":
        raise SystemExit("The Keras vocabulary requires UTF-8. Restart with python -X utf8 -m contextiq.v4.train ...")


def train(output, cache, clinc_cache, seed=42, per_class=4000, val_per_class=500, epochs=8, batch=256):
    require_utf8()
    import tensorflow as tf
    import keras
    from contextiq.models import export_model
    from contextiq.v4.models import build, vectorizer_for

    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    rows, audit = load(cache, seed, per_class, val_per_class)
    unknown = external_requests(clinc_cache, "validation")
    glove = cache/"glove-wiki-gigaword-100.gz"
    fetch(glove, GLOVE_URL, GLOVE_MD5, "md5")
    output.mkdir(parents=True, exist_ok=False)
    texts = {split: [text for text, _ in rows[split]] for split in ("train", "validation")}
    y = {split: np.array([label for _, label in rows[split]], dtype=np.int32) for split in texts}
    keras.utils.set_random_seed(seed)
    vectorizer = vectorizer_for(tf.constant(texts["train"]))
    vocab = vectorizer.get_vocabulary()
    matrix, matched = glove_matrix(vocab, glove, seed)
    x = {split: vectorizer(tf.constant(values)).numpy() for split, values in texts.items()}
    settings = {"version": 4, "seed": seed, "per_class": per_class, "val_per_class": val_per_class,
                "epochs": epochs, "batch": batch, "labels": LABELS, "tensorflow": tf.__version__,
                "keras": keras.__version__, "audit": audit, "glove_sha256": digest(glove),
                "glove_matched": matched, "vocabulary": len(vocab),
                "external_requests_sha256": digest(clinc_cache/"clinc.json"), "models": {}}
    print("Training counts:", {s: v["count"] for s,v in audit.items()}, "GloVe:", matched, "/",len(vocab)-2, flush=True)
    for architecture in ARCHITECTURES:
        keras.backend.clear_session()
        keras.utils.set_random_seed(seed)
        model = build(architecture, matrix)
        print("Training",architecture,flush=True)
        start = time.perf_counter()
        history = model.fit(tf_dataset(x["train"],y["train"],batch,True,seed),
                            validation_data=tf_dataset(x["validation"],y["validation"],batch),
                            epochs=epochs, callbacks=[
                                keras.callbacks.EarlyStopping(monitor="val_loss",patience=2,restore_best_weights=True),
                                keras.callbacks.ReduceLROnPlateau(monitor="val_loss",patience=1,factor=.5,min_lr=1e-5)
                            ], verbose=2)
        elapsed = time.perf_counter()-start
        path = output/f"{architecture}.keras"
        export_model(model, vectorizer, path)
        saved = keras.models.load_model(path, compile=False)
        np.testing.assert_allclose(saved(tf.constant(texts["validation"][:16]),training=False).numpy(),
                                   model(x["validation"][:16],training=False).numpy(),atol=1e-5,rtol=1e-5)
        val_scores = predict_batches(saved, texts["validation"], batch)
        unknown_scores = predict_batches(saved, unknown, batch)
        if not np.isfinite(val_scores).all() or not np.isfinite(unknown_scores).all():
            raise ValueError("Non-finite output.")
        policy, metrics = choose(y["validation"], val_scores, unknown_scores)
        settings["models"][architecture] = {"policy": policy,"validation":metrics,"seconds":elapsed,
                                          "parameters":model.count_params(),"sha256":digest(path),
                                          "history":{k:[float(v) for v in values] for k,values in history.history.items()}}
        print(json.dumps({"model":architecture,"policy":policy,"validation":metrics}, indent=2),flush=True)
    write_json(output/"run.json",settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--cache",type=Path,default=CACHE)
    parser.add_argument("--clinc-cache",type=Path,default=CLINC_CACHE)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--per-class",type=int,default=4000)
    parser.add_argument("--val-per-class",type=int,default=500)
    parser.add_argument("--epochs",type=int,default=8)
    parser.add_argument("--batch",type=int,default=256)
    args=parser.parse_args()
    if args.output.exists() or min(args.epochs,args.batch,args.per_class,args.val_per_class)<1:
        parser.error("Use a new output directory and positive training settings.")
    train(args.output,args.cache,args.clinc_cache,args.seed,args.per_class,args.val_per_class,args.epochs,args.batch)


if __name__=="__main__":
    main()
