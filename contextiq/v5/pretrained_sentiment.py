"""Supplementary pretrained sentiment classifier; not a third trained comparison head."""
import numpy as np

from .data import CACHE, fetch
from .policy import checked, decision, metrics

LABELS = ("negative", "neutral", "positive")
MODEL_ID = "cardiffnlp/twitter-roberta-base-sentiment-latest"
LENGTH = 128


class Sentiment:
    def __init__(self, cache=CACHE, threads=4):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(fetch("sentiment_roberta_tokenizer.json",cache)))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(fetch("sentiment_roberta.onnx",cache)),
                                            sess_options=options,providers=["CPUExecutionProvider"])

    @staticmethod
    def preprocess(text):
        return " ".join("@user" if w.startswith("@") and len(w)>1 else "http" if w.startswith("http") else w
                        for w in text.split())

    def token_count(self, text):
        return len(self.tokenizer.encode(self.preprocess(text)).ids)

    def scores(self, texts, batch=32):
        texts = list(texts)
        if not texts:
            raise ValueError("No text provided")
        result = []
        for start in range(0,len(texts),batch):
            tokens=self.tokenizer.encode_batch([self.preprocess(t) for t in texts[start:start+batch]])
            width=max(2,min(LENGTH,max(len(t.ids) for t in tokens)))
            ids=np.ones((len(tokens),width),dtype=np.int64)
            mask=np.zeros_like(ids)
            for i,t in enumerate(tokens):
                seq=t.ids[:width]
                if len(t.ids)>width:
                    seq[-1]=2
                ids[i,:len(seq)]=seq
                mask[i,:len(seq)]=1
            logits=self.session.run(["logits"],{"input_ids":ids,"attention_mask":mask})[0]
            p=np.exp(logits-logits.max(axis=1,keepdims=True))
            result.append(p/p.sum(axis=1,keepdims=True))
        return checked(np.concatenate(result))


def select_sentiment_policy(y, probs):
    best=None
    for score in (.0,.5,.6,.7,.8,.85,.9,.93,.95,.97,.99):
        for margin in (0.,.1,.2):
            policy={"score":score,"margin":margin}
            m=metrics(y,decision(probs,score,margin))
            accuracy=m["accepted_accuracy"] or 0.
            feasible=accuracy>=.95 and m["accepted"]>=100
            rank=(feasible,m["correct_rate"] if feasible else accuracy,m["coverage"])
            if best is None or rank>best[0]:
                best=rank,policy,m
    return best[1],best[2],best[0][0]


def suggest(model, text, policy):
    from .predict import input_problem

    problem=input_problem(text,model,LENGTH)
    if problem:
        return {"suggested":None,"reason":problem,"scores":[]}
    probs=model.scores([text])
    chosen=int(decision(probs,policy["score"],policy["margin"])[0])
    return {"suggested":LABELS[chosen] if chosen>=0 else None,
            "reason":"Pretrained sentiment score passes the review policy." if chosen>=0 else "Insufficient sentiment score or separation.",
            "scores":[{"label":label,"score":float(probs[0,i])} for i,label in enumerate(LABELS)]}
