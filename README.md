# Zynxis Internship FAQ Assistant — Week 8 Capstone

An end-to-end ML project: a FAQ chatbot for the Zynxis AI/ML internship program,
built as an intent classification problem (TF-IDF + Linear SVM) and deployed
as a Streamlit chat app.

## Project structure
```
zynxis_capstone/
├── data/
│   ├── generate_dataset.py      # builds the synthetic FAQ dataset
│   ├── zynxis_faq_dataset.csv   # 352 questions across 18 intents
│   └── intent_answers.json      # canonical answer per intent
├── model/
│   ├── train_model.py           # trains + evaluates + saves the pipeline
│   ├── intent_classifier.joblib # trained TF-IDF + Linear SVM pipeline
│   ├── evaluation_report.txt    # accuracy / F1 / classification report
│   └── confusion_matrix.png     # confusion matrix heatmap
├── app/
│   └── streamlit_app.py         # deployed chat interface
├── requirements.txt
└── README.md
```

## How it works
1. **Data**: 18 intents covering common internship questions (deadlines,
   submission process, certificate, stipend, capstone, tools, etc.), each
   with ~19-29 paraphrased questions + one canonical answer.
2. **Model**: TF-IDF (unigrams + bigrams) → `CalibratedClassifierCV` wrapping
   a `LinearSVC` (same model family as the Week 6 sentiment analysis task) so
   the classifier outputs calibrated probabilities.
3. **Confidence threshold**: if the top predicted probability is below 0.35,
   the bot returns a fallback message instead of a wrong answer.
4. **Deployment**: Streamlit chat UI, model loaded once via `st.cache_resource`,
   joblib-serialized pipeline — same pattern as the Week 7 Streamlit app.

## Run locally
```bash
pip install -r requirements.txt
python data/generate_dataset.py      # regenerate dataset (optional, already included)
python model/train_model.py          # retrain model (optional, already included)
streamlit run app/streamlit_app.py
```

## Results
- Test accuracy: **81.7%**
- Macro F1: **0.81**
- See `model/evaluation_report.txt` and `model/confusion_matrix.png` for full detail.
