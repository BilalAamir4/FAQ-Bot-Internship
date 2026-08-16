# Zynxis Internship FAQ Assistant — Week 8 Capstone

**🔴 Live demo:** https://bilalaamir4-faq-bot-internship-appstreamlit-app-p5ix4p.streamlit.app/

An end-to-end ML project: a FAQ chatbot for the Zynxis AI/ML internship program,
built as an intent classification problem (TF-IDF + Linear SVM) and deployed
as a Streamlit chat app.

## Project structure

```
.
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
│   └── streamlit_app.py         # deployed chat interface (Streamlit Cloud entry point)
├── requirements.txt
└── README.md
```

> Note: the entry point for Streamlit Cloud is `app/streamlit_app.py`.

## How it works

1. **Data**: 18 intents covering common internship questions (deadlines,
   submission process, certificate, stipend, capstone, tools, etc.), each
   with 19–29 paraphrased questions + one canonical answer.
2. **Model**: TF-IDF (unigrams + bigrams) → `CalibratedClassifierCV` wrapping
   a `LinearSVC` (same model family as the Week 6 sentiment analysis task) so
   the classifier outputs calibrated probabilities instead of raw SVM margins.
3. **Confidence threshold**: if the top predicted probability is below 0.35,
   the bot returns a fallback message ("could you rephrase?") instead of a
   possibly-wrong answer.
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

| Metric | Score |
|---|---|
| Test Accuracy | 81.7% |
| Macro F1 | 0.81 |

Strongest classes (100% recall): `stipend`, `task_submission`, `tools_required` — distinct vocabulary, easy to separate.
Weakest overlap: `capstone_project` vs `weekly_task_structure` — both mention "project" and "week", a known limitation of a small synthetic dataset.

Full classification report and confusion matrix: `model/evaluation_report.txt`, `model/confusion_matrix.png`.

## Deliverables checklist

- [x] Full source code (this repo)
- [x] Project report (PDF)
- [x] Deployed app link — [live demo](https://bilalaamir4-faq-bot-internship-appstreamlit-app-p5ix4p.streamlit.app/)
- [x] 5-minute presentation slides

## Limitations & future work

- Dataset is synthetic; real intern questions would include more slang, typos, and out-of-scope queries.
- Some intents share vocabulary and would benefit from more contrastive training examples.
- A production version could log low-confidence queries to continuously expand the intent set.
- Swapping the fixed-answer lookup for a retrieval-augmented generation (RAG) layer over full internship documentation would let the bot answer questions outside the fixed intent set — a natural next step once outside the classical-ML scope of this internship.

---
Part of the [Zynxis AI/ML Internship](https://github.com/BilalAamir4/Zynxis-Internship-Bilal_Aamir) — Week 8 Final Capstone.
