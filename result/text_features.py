import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from kairos_outreach.data import load_profile


def clean(text):
    return re.sub(r"\s+", " ", re.sub(r"⟨[^⟩]+⟩|https?://\S+", " ", text or "")).strip()


def documents(data, pairs):
    rows = {}
    for path in (data / "posts").glob("AUTHOR_*.json"):
        feed = json.loads(path.read_text(encoding="utf-8"))
        person = feed["author"]
        p = load_profile(person, data)
        own = [x for x in feed["posts"] if (x.get("author") or {}).get("code") == person]
        own.sort(key=lambda x: x.get("postedDateTimestamp") or 0, reverse=True)
        texts = [clean(x.get("text")) for x in own]
        jobs = p.get("fullPositions") or p.get("position") or []
        years = [(job.get("start") or {}).get("year") for job in jobs]
        years = [int(y) for y in years if str(y).isdigit() and 1940 <= int(y) <= 2026]
        size = (jobs[0].get("companyStaffCountRange") or "").split() if jobs else []
        skills = p.get("skills") or []
        rows[person] = {
            "fe_creator": int(bool(p.get("isCreator"))),
            "fe_company_size": int(size[0].rstrip("+")) if size and size[0].rstrip("+").isdigit() else np.nan,
            "fe_career_span": max(years) - min(years) if years else np.nan,
            "fe_certificates": len(p.get("certifications") or []),
            "fe_endorsements": sum(s.get("endorsementsCount") or 0 for s in skills),
            "fe_endorsed_share": np.mean([bool(s.get("endorsementsCount")) for s in skills]) if skills else np.nan,
            "fe_mentions": np.mean([bool(x.get("mentions")) for x in own]) if own else np.nan,
            "fe_discussion": np.mean([bool(x.get("commentsCount")) for x in own]) if own else np.nan,
            "profile": clean((p.get("headline") or "") + " " + (p.get("summary") or "")),
            "posts": " ".join(t[:220] for t in texts[:5]).strip(),
            "question_rate": np.mean(["?" in t for t in texts]) if texts else np.nan,
            "hashtags": np.mean([t.count("#") for t in texts]) if texts else np.nan,
            "post_gap": np.median(-np.diff([x["postedDateTimestamp"] for x in own])) / 86400000
                        if len(own) > 1 and all(x.get("postedDateTimestamp") for x in own) else np.nan,
        }

    messages = {}
    with (data / "sequences.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            seq = json.loads(line)
            steps = [(s.get("subject") or "") + " " + (s.get("text") or "") for s in seq["steps"]]
            msg = " ".join(steps)
            messages[seq["pair"]] = {
                "message": clean(msg)[:1800],
                "msg_len": len(msg),
                "quotes": msg.count("⟨QUOTE⟩"),
                "company_mentions": msg.count("⟨RECIPIENT_ORG⟩"),
            }

    df = pairs[["person", "pair"]].join(pd.DataFrame.from_dict(rows, orient="index"), on="person")
    df = df.join(pd.DataFrame.from_dict(messages, orient="index"), on="pair")
    df["job"] = (pairs.lead_title + " " + pairs.lead_industry).map(clean)
    cols = ["message", "profile", "posts", "job"]
    return df[cols].fillna(""), df.drop(columns=cols + ["person", "pair"])


def encode(texts):
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    def model_file(name):
        path = Path("results/e5/onnx", name)
        if path.is_file():
            return str(path)
        return hf_hub_download("intfloat/multilingual-e5-small", "onnx/" + name,
                               revision="614241f622f53c4eeff9890bdc4f31cfecc418b3",
                               local_dir="results/e5")

    tokenizer = Tokenizer.from_file(model_file("tokenizer.json"))
    tokenizer.enable_truncation(max_length=128)
    tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
    session = ort.InferenceSession(model_file("model_qint8_avx512_vnni.onnx"),
                                   providers=["CPUExecutionProvider"])
    out = np.empty((len(texts), 384), dtype=np.float32)
    order = np.argsort([len(x) for x in texts])
    for start in range(0, len(order), 32):
        idx = order[start:start + 32]
        batch = tokenizer.encode_batch([texts[i] for i in idx])
        ids = np.array([x.ids for x in batch], dtype=np.int64)
        mask = np.array([x.attention_mask for x in batch], dtype=np.int64)
        inputs = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        hidden = session.run(None, {x.name: inputs[x.name] for x in session.get_inputs()})[0]
        emb = (hidden * mask[:, :, None]).sum(axis=1)
        out[idx] = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)
    return out


def matching(docs, train, embeddings=True):
    vocab = pd.unique(docs.loc[train].to_numpy().ravel())
    tfidf = TfidfVectorizer(min_df=2, sublinear_tf=True, max_features=40000, dtype=np.float32)
    tfidf.fit(vocab)
    strings = docs.copy()
    for col in docs:
        strings[col] = ("query: " if col == "message" else "passage: ") + docs[col]
    codes, texts = pd.factorize(strings.to_numpy().ravel())
    ids = pd.DataFrame(codes.reshape(docs.shape), columns=docs.columns)
    if embeddings:
        vectors = encode(texts)
    words = tfidf.transform([s.split(": ", 1)[1] for s in texts])
    scores = pd.DataFrame(index=docs.index)
    for a, b in [("message", "profile"), ("message", "posts"), ("message", "job"), ("profile", "posts")]:
        i, j = ids[a], ids[b]
        valid = docs[a].ne("") & docs[b].ne("")
        tf = words[i.to_numpy()].multiply(words[j.to_numpy()]).sum(axis=1)
        scores[f"tf_{a}_{b}"] = np.where(valid, np.asarray(tf).ravel(), np.nan)
        if embeddings:
            sim = np.einsum("ij,ij->i", vectors[i], vectors[j])
            scores[f"e5_{a}_{b}"] = np.where(valid, sim, np.nan)
    return scores
