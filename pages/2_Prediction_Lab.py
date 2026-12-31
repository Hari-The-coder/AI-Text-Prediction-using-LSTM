import streamlit as st
from utils import inject_css, load_resources, predict_next_word
st.set_page_config(page_title="Prediction Lab | LSTM Studio", page_icon="🧪", layout="wide")
inject_css()
st.title("🧪 Prediction Lab")
st.caption("Test multiple prompts and compare the model's top-word candidates.")
model, tokenizer, max_len = load_resources()
examples = ["machine learning is", "the future of artificial", "deep learning models can"]
prompt = st.selectbox("Try an example", ["Write my own"] + examples)
if prompt == "Write my own":
    prompt = st.text_area("Input text", height=130, placeholder="Type a phrase...")
if st.button("Run prediction", type="primary"):
    if not prompt.strip():
        st.warning("Please enter some text.")
    else:
        best, results = predict_next_word(prompt, model, tokenizer, max_len, top_k=5)
        if not results:
            st.warning("No known tokens found for this input.")
        else:
            st.subheader(f"Best next word: {best['word']}")
            st.caption(f"Model score: {best['confidence']:.2f}%")
            st.markdown("#### Top 5 candidates")
            for rank, item in enumerate(results, 1):
                st.write(f"**{rank}. {item['word']}**")
                st.progress(min(max(item["confidence"] / 100, 0), 1), text=f"{item['confidence']:.2f}%")
