import streamlit as st
from utils import load_resources, predict_next_word, inject_css, model_status

st.set_page_config(page_title="LSTM Studio | AI Text Prediction", page_icon="🧠", layout="wide")
inject_css()

st.sidebar.markdown("## 🧠 LSTM Studio")
st.sidebar.caption("AI Language Intelligence")
st.sidebar.markdown("---")
st.sidebar.success(model_status())

model, tokenizer, max_len = load_resources()

st.markdown('<div class="eyebrow">LANGUAGE INTELLIGENCE WORKSPACE</div>', unsafe_allow_html=True)
st.markdown('<h1 class="hero">AI Text <span>Prediction Studio</span></h1>', unsafe_allow_html=True)
st.markdown('<p class="subhead">Explore next-word prediction powered by a Long Short-Term Memory network.</p>', unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)
c1.metric("Architecture", "LSTM")
c2.metric("Vocabulary size", f"{len(tokenizer.word_index):,}")
c3.metric("Input window", f"{max_len - 1} tokens")

st.markdown("---")
left, right = st.columns([1.35, 1], gap="large")
with left:
    st.markdown("### ✍️ Prediction playground")
    prompt = st.text_area("Enter a sentence", placeholder="Example: artificial intelligence is changing...", height=150)
    predict = st.button("✨ Predict next word", type="primary", use_container_width=True)
    if predict:
        if not prompt.strip():
            st.warning("Enter a sentence before predicting.")
        else:
            with st.spinner("The model is processing your sequence..."):
                best, candidates = predict_next_word(prompt, model, tokenizer, max_len)
            if not best:
                st.warning("No known vocabulary tokens were found. Try different wording.")
            else:
                st.session_state["last_prompt"] = prompt
                st.session_state["last_candidates"] = candidates
                st.session_state["last_best"] = best

with right:
    st.markdown("### How to use")
    st.markdown("""
    <div class="panel">
      <div class="step"><b>01</b><span>Type a phrase or sentence.</span></div>
      <div class="step"><b>02</b><span>Submit it to the trained LSTM.</span></div>
      <div class="step"><b>03</b><span>Review the top candidate words and scores.</span></div>
    </div>
    """, unsafe_allow_html=True)
    st.caption("Prediction quality depends on the training corpus and vocabulary.")

if "last_best" in st.session_state:
    best = st.session_state["last_best"]
    st.markdown("### Prediction result")
    st.markdown(f"""
    <div class="result">
      <div class="eyebrow">TOP PREDICTION</div>
      <div class="pred-word">{best['word']}</div>
      <div class="confidence">Model score: {best['confidence']:.2f}%</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("#### Alternative predictions")
    for item in st.session_state["last_candidates"]:
        a, b = st.columns([1, 4])
        a.write(f"**{item['word']}**")
        b.progress(min(max(item["confidence"] / 100, 0), 1), text=f"{item['confidence']:.2f}%")

st.markdown('<div class="footer">Built with Python · TensorFlow / Keras · Streamlit</div>', unsafe_allow_html=True)
