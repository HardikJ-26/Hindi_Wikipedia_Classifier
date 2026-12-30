import json
import os
import re
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Hindi Wikipedia Subject Classifier", layout="centered")
ART_DIR = os.path.dirname(os.path.abspath(__file__))


@st.cache_resource
def load_bundle():
    manifest_p = os.path.join(ART_DIR, "manifest.json")
    manifest = json.load(open(manifest_p, encoding="utf-8")) if os.path.exists(manifest_p) else {}
    labels = {
        int(k): v
        for k, v in json.load(open(os.path.join(ART_DIR, "labels.json"), encoding="utf-8")).items()
    }

    vec_p = os.path.join(ART_DIR, "tfidf_vectorizer.joblib")
    vec = joblib.load(vec_p) if os.path.exists(vec_p) else None

    sk_p = os.path.join(ART_DIR, "model.joblib")
    sk_model = joblib.load(sk_p) if os.path.exists(sk_p) else None

    svd_p = os.path.join(ART_DIR, "truncated_svd.joblib")
    svd = joblib.load(svd_p) if os.path.exists(svd_p) else None

    norm_p = os.path.join(ART_DIR, "svd_norm_stats.npz")
    norm = np.load(norm_p) if os.path.exists(norm_p) else None

    w_p = os.path.join(ART_DIR, "best_scratch_dnn_weights.npz")
    Ws, bs = [], []
    if os.path.exists(w_p):
        w_npz = np.load(w_p)
        n_layers = sum(1 for k in w_npz.files if k.startswith("W_"))
        Ws = [w_npz[f"W_{i}"] for i in range(n_layers)]
        bs = [w_npz[f"b_{i}"] for i in range(n_layers)]

    return manifest, labels, vec, sk_model, svd, norm, Ws, bs


def clean_hindi(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def predict_dnn(x_svd_s: np.ndarray, Ws, bs, activation: str = "relu") -> np.ndarray:
    h = x_svd_s
    for i in range(len(Ws) - 1):
        z = h @ Ws[i] + bs[i]
        if activation == "sigmoid":
            h = 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))
        elif activation == "tanh":
            h = np.tanh(z)
        elif activation == "leaky_relu":
            h = np.where(z > 0.0, z, 0.01 * z)
        else:
            h = np.maximum(0.0, z)
    logits = h @ Ws[-1] + bs[-1]
    logits = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(logits)
    return (e / np.sum(e, axis=1, keepdims=True))[0]


manifest, labels, vec, sk_model, svd, norm, Ws, bs = load_bundle()
class_names = [labels[i] for i in sorted(labels)]

st.title("Hindi Wikipedia Subject Classifier")
st.caption("UCS551 Project | 9-Class Hindi NLP without Transfer Learning")

if vec is None:
    st.error("Missing `tfidf_vectorizer.joblib` in this folder.")
    st.stop()

model_options = []
sk_label = f"{manifest.get('streamlit_model_key', 'LinearSVC_cal')} (TF-IDF 10k)"
if sk_model is not None:
    model_options.append(sk_label)

dnn_ready = bool(Ws and svd is not None and norm is not None)
dnn_label = "ScratchDNN (SVD 300, NumPy)"
if dnn_ready:
    model_options.append(dnn_label)

if not model_options:
    st.error("No model artifacts found (`model.joblib` or `best_scratch_dnn_weights.npz`).")
    st.stop()

selected_model = st.sidebar.radio("Choose Model", model_options, index=0)
threshold = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=0.90,
    value=float(manifest.get("default_confidence_threshold", 0.45)),
    step=0.05,
)

text = st.text_area("Paste Hindi article text", height=160, placeholder="यहाँ हिंदी पाठ पेस्ट करें...")

if st.button("Classify") and text.strip():
    cleaned = clean_hindi(text)
    X_tfidf = vec.transform([cleaned])

    t0 = time.perf_counter()
    if selected_model == sk_label:
        if hasattr(sk_model, "predict_proba"):
            probs = sk_model.predict_proba(X_tfidf)[0]
        else:
            scores = sk_model.decision_function(X_tfidf)[0]
            e = np.exp(scores - np.max(scores))
            probs = e / np.sum(e)
    else:
        x_svd = svd.transform(X_tfidf)
        x_svd_s = (x_svd - norm["mu"]) / norm["sd"]
        probs = predict_dnn(x_svd_s, Ws, bs, activation=manifest.get("dnn_activation", "relu"))
    latency_ms = (time.perf_counter() - t0) * 1000.0

    top_idx = int(np.argmax(probs))
    top_conf = float(probs[top_idx])
    pred_label = labels[top_idx]

    if top_conf < threshold:
        st.warning(f"Uncertain / Needs Review — max confidence {top_conf:.2f} < {threshold:.2f} ({latency_ms:.1f} ms)")
    else:
        st.success(f"Predicted: **{pred_label}** ({top_conf:.2f} confidence | {latency_ms:.1f} ms)")

    prob_df = pd.DataFrame({"Subject": class_names, "Probability": probs}).sort_values("Probability", ascending=False)
    st.bar_chart(prob_df.set_index("Subject"))

    st.session_state["last_pred"] = {
        "model": selected_model,
        "text": cleaned[:240],
        "pred": pred_label,
        "conf": round(top_conf, 4),
    }

if "last_pred" in st.session_state:
    st.divider()
    st.subheader("Feedback")
    is_correct = st.radio("Was this prediction correct?", ["Yes", "No"], horizontal=True)
    corrected = (
        st.session_state["last_pred"]["pred"]
        if is_correct == "Yes"
        else st.selectbox("Actual subject", class_names)
    )
    if st.button("Save Feedback"):
        fb_path = os.path.join(ART_DIR, "feedback_log.csv")
        row = pd.DataFrame([{
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model": st.session_state["last_pred"]["model"],
            "pred_label": st.session_state["last_pred"]["pred"],
            "confidence": st.path if False else st.session_state["last_pred"]["conf"],
            "is_correct": is_correct == "Yes",
            "corrected_label": corrected,
            "snippet": st.session_state["last_pred"]["text"],
        }])
        row.to_csv(fb_path, mode="a", header=not os.path.exists(fb_path), index=False)
        st.success("Feedback logged.")

fb_file = os.path.join(ART_DIR, "feedback_log.csv")
if os.path.exists(fb_file):
    with open(fb_file, "rb") as f:
        st.sidebar.download_button("Download feedback_log.csv", f, file_name="feedback_log.csv")
