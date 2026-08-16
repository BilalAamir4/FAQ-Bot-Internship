"""
Zynxis Internship FAQ Chatbot
TF-IDF + Linear SVM intent classifier, deployed with Streamlit.
"""
import json
import os

import joblib
import numpy as np
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "..", "model", "intent_classifier.joblib")
ANSWERS_PATH = os.path.join(BASE_DIR, "..", "data", "intent_answers.json")

CONFIDENCE_THRESHOLD = 0.35
FALLBACK_MSG = (
    "I'm not fully sure about that one. Could you rephrase your question, "
    "or reach out to your mentor on the official Zynxis channel for help?"
)

st.set_page_config(page_title="Zynxis FAQ Assistant", page_icon="🤖", layout="centered")


@st.cache_resource
def load_model():
    pipeline = joblib.load(MODEL_PATH)
    with open(ANSWERS_PATH) as f:
        answers = json.load(f)
    return pipeline, answers


def get_response(pipeline, answers, user_text):
    proba = pipeline.predict_proba([user_text])[0]
    classes = pipeline.classes_
    best_idx = int(np.argmax(proba))
    best_intent = classes[best_idx]
    confidence = float(proba[best_idx])

    if confidence < CONFIDENCE_THRESHOLD:
        return FALLBACK_MSG, best_intent, confidence
    return answers[best_intent], best_intent, confidence


def main():
    pipeline, answers = load_model()

    st.title("🤖 Zynxis Internship FAQ Assistant")
    st.caption(
        "TF-IDF + Linear SVM intent classifier · trained on 350+ FAQ examples across 18 intents"
    )

    with st.sidebar:
        st.header("About")
        st.write(
            "This assistant classifies your question into one of 18 known "
            "intents about the Zynxis AI/ML internship (deadlines, "
            "submissions, certificate, capstone, etc.) and returns the "
            "matching answer."
        )
        st.divider()
        st.subheader("Try asking about:")
        st.write(
            "- Internship duration\n"
            "- Task submission process\n"
            "- Deadlines & extensions\n"
            "- Certificate & recommendation letters\n"
            "- Stipend\n"
            "- Tools required\n"
            "- The Week 8 capstone project"
        )
        st.divider()
        show_debug = st.checkbox("Show predicted intent & confidence", value=False)

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": answers["greeting"]}
        ]

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    user_input = st.chat_input("Ask a question about the Zynxis internship...")
    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.write(user_input)

        response, intent, confidence = get_response(pipeline, answers, user_input)

        with st.chat_message("assistant"):
            st.write(response)
            if show_debug:
                st.caption(f"Predicted intent: `{intent}` · confidence: {confidence:.2f}")

        st.session_state.messages.append({"role": "assistant", "content": response})


if __name__ == "__main__":
    main()
