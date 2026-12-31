# LSTM Studio — AI Text Prediction

A multipage Streamlit interface for next-word prediction using a trained TensorFlow/Keras LSTM model.

## Project structure

```text
lstm_studio/
├── app.py
├── utils.py
├── lstm_model.h5       # add your trained model
├── tokenizer.pkl       # add the matching fitted tokenizer
├── maxlen.pkl          # add the matching sequence length
├── requirements.txt
└── pages/
    ├── 1_About_Model.py
    ├── 2_Prediction_Lab.py
    └── 3_Project_Notes.py
```

## Setup

1. Copy `lstm_model.h5`, `tokenizer.pkl`, and `maxlen.pkl` from the same training run into this folder.
2. Create and activate a virtual environment.
3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the application:

```bash
streamlit run app.py
```

## Pages

- **Dashboard:** model metrics and main next-word prediction experience.
- **About Model:** LSTM overview, pipeline, and available artifact metadata.
- **Prediction Lab:** try example prompts and inspect top-five candidates.
- **Project Notes:** inference workflow and artifact checklist.

The displayed scores are model output scores normalized to percentages; they should not be interpreted as calibrated confidence unless calibration has been evaluated separately.
