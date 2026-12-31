import streamlit as st
from utils import inject_css
st.set_page_config(page_title="Project Notes | LSTM Studio", page_icon="📘", layout="wide")
inject_css()
st.title("📘 Project Notes")
st.caption("A concise technical overview of the application.")
st.markdown("### Objective")
st.write("Predict a likely next word from a user-provided text sequence using a trained LSTM language model.")
st.markdown("### Inference workflow")
st.code("""1. Receive text from the Streamlit interface
2. Convert words into integer tokens with the saved tokenizer
3. Pad the sequence to the model's expected input length
4. Run model inference
5. Rank output scores and display the top candidates""", language="text")
st.markdown("### Model artifacts")
st.write("- `lstm_model.h5` — trained Keras model")
st.write("- `tokenizer.pkl` — fitted tokenizer used during training")
st.write("- `maxlen.pkl` — sequence length configuration")
st.warning("Keep the tokenizer and maxlen from the same training run as the model. Mixing artifacts can produce incorrect predictions.")
