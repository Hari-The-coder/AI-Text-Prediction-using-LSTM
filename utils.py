import os
import pickle
import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_resources():
    paths = {
        "model": os.path.join(BASE_DIR, "lstm_model.h5"),
        "tokenizer": os.path.join(BASE_DIR, "tokenizer.pkl"),
        "maxlen": os.path.join(BASE_DIR, "maxlen.pkl"),
    }
    missing = [name for name, path in paths.items() if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError(
            "Missing model resource(s): " + ", ".join(missing) +
            ". Place lstm_model.h5, tokenizer.pkl and maxlen.pkl in the project root."
        )
    model = load_model(paths["model"], compile=False)
    with open(paths["tokenizer"], "rb") as f:
        tokenizer = pickle.load(f)
    with open(paths["maxlen"], "rb") as f:
        max_len = int(pickle.load(f))
    if max_len < 2:
        raise ValueError("maxlen.pkl must contain an integer of at least 2.")
    return model, tokenizer, max_len

def predict_next_word(text, model, tokenizer, max_len, top_k=5):
    sequence = tokenizer.texts_to_sequences([text])[0]
    if not sequence:
        return None, []
    padded = pad_sequences([sequence], maxlen=max_len - 1, padding="pre")
    scores = np.asarray(model.predict(padded, verbose=0)[0], dtype=float)
    # Normalize model outputs when they are logits rather than probabilities.
    if np.any(scores < 0) or not np.isclose(scores.sum(), 1.0, atol=1e-3):
        scores = np.exp(scores - np.max(scores))
        scores = scores / scores.sum()
    results = []
    for idx in np.argsort(scores)[-top_k:][::-1]:
        word = tokenizer.index_word.get(int(idx))
        if word:
            results.append({"word": word, "confidence": float(scores[idx] * 100)})
    return (results[0] if results else None), results

def model_status():
    required = ["lstm_model.h5", "tokenizer.pkl", "maxlen.pkl"]
    missing = [name for name in required if not os.path.isfile(os.path.join(BASE_DIR, name))]
    return "Model resources ready" if not missing else "Add model files to project root"

def inject_css():
    st.markdown("""
    <style>
    .stApp {background: radial-gradient(ellipse at 15% 0%, #172554 0%, #0b1120 42%, #080d18 100%); color:#f1f5f9;}
    .block-container {max-width:1250px; padding-top:2rem; padding-bottom:3rem;}
    [data-testid="stSidebar"] {background:#0e1728; border-right:1px solid #26364f;}
    .hero {font-size:clamp(2.2rem,5vw,3.6rem);font-weight:850;letter-spacing:-2px;color:#f8fafc;margin-bottom:0;}
    .hero span {background:linear-gradient(90deg,#818cf8,#d8b4fe);-webkit-background-clip:text;-webkit-text-fill-color:transparent;}
    .subhead {color:#9fb0c8;font-size:1.05rem;margin-top:.5rem;}
    .eyebrow {color:#a5b4fc;font-size:.75rem;font-weight:800;letter-spacing:2px;}
    .panel,.result {background:linear-gradient(145deg,#17243b,#111a2b);border:1px solid #2b3b56;border-radius:18px;padding:22px;}
    .step {display:flex;gap:15px;align-items:center;padding:13px 0;border-bottom:1px solid #2b3b56;color:#dbeafe;}
    .step:last-child {border-bottom:0;}
    .step b {color:#a5b4fc;font-size:1.1rem;}
    .result {background:linear-gradient(120deg,#28266d,#4c1d69);border-color:#7655c7;margin:1rem 0;}
    .pred-word {font-size:2.7rem;font-weight:850;color:white;margin:.3rem 0;}
    .confidence {color:#ddd6fe;}
    .stTextArea textarea {background:#121e32!important;color:#f8fafc!important;border:1px solid #344765!important;border-radius:12px!important;}
    .stButton>button {border-radius:11px;font-weight:750;min-height:46px;}
    [data-testid="stMetric"] {background:#142137;border:1px solid #2b3b56;padding:16px;border-radius:14px;}
    .footer {text-align:center;color:#71829c;padding:30px 0 10px;font-size:.85rem;}
    hr {border-color:#26364f;}
    </style>
    """, unsafe_allow_html=True)
