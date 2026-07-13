"""
emotion_model.py
-----------------
Wraps a free, pre-trained HuggingFace transformer model for text emotion
classification. Falls back to a lightweight keyword/VADER-based
classifier if transformers/torch aren't available, so the app still runs
in constrained environments.

Primary model: j-hartmann/emotion-english-distilroberta-base
    Labels: anger, disgust, fear, joy, neutral, sadness, surprise
    (Free, open-source, runs on CPU, ~330MB)
"""

import streamlit as st
from utils.data_structures import build_default_emotion_trie

# Normalize model label -> our canonical emotion set used throughout the app
LABEL_MAP = {
    "joy": "Happy",
    "sadness": "Sad",
    "anger": "Angry",
    "fear": "Fear",
    "surprise": "Surprise",
    "disgust": "Disgust",
    "neutral": "Neutral",
}

EMOTION_EMOJI = {
    "Happy": "😄", "Sad": "😢", "Angry": "😠", "Fear": "😨",
    "Surprise": "😲", "Disgust": "🤢", "Neutral": "😐",
}

RECOMMENDATIONS = {
    "Happy": [
        "Keep doing what you're doing — savor this moment!",
        "Share your positive energy with a friend or family member.",
        "Journal about what made you happy today to revisit later.",
    ],
    "Sad": [
        "It's okay to feel this way. Consider talking to someone you trust.",
        "Try a short walk outside or some gentle stretching.",
        "Listen to uplifting music or watch something comforting.",
        "If this feeling persists, consider reaching out to a mental health professional.",
    ],
    "Angry": [
        "Try the 4-7-8 breathing technique: inhale 4s, hold 7s, exhale 8s.",
        "Step away from the situation for a few minutes before responding.",
        "Write down what's bothering you to process it constructively.",
    ],
    "Fear": [
        "Ground yourself with the 5-4-3-2-1 technique (5 things you see, 4 you feel...).",
        "Break the worry down — what's one small, concrete next step?",
        "Practice slow, deep breathing to calm your nervous system.",
    ],
    "Surprise": [
        "Take a moment to process — surprises can be positive or challenging.",
        "Reflect on what this means for you before reacting.",
    ],
    "Disgust": [
        "Remove yourself from the triggering situation if possible.",
        "Refocus attention on something neutral or pleasant.",
    ],
    "Neutral": [
        "A good moment to set an intention for the rest of your day.",
        "Consider checking in with how you're really feeling.",
    ],
}


@st.cache_resource(show_spinner="Loading AI emotion model (first run only)...")
def load_model():
    """
    Load and cache the HuggingFace emotion classification pipeline.
    Cached across the Streamlit session so it only loads once.
    """
    try:
        from transformers import pipeline
        classifier = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=None,  # return scores for all labels
        )
        return classifier
    except Exception as e:
        # Model unavailable (no internet / no torch) -> fallback mode
        return None


def _fallback_classify(text: str):
    """
    Lightweight rule/keyword-based fallback classifier used only if the
    transformer model can't be loaded (e.g., no internet access).
    Uses the Trie for keyword scanning.
    """
    trie = build_default_emotion_trie()
    hits = trie.scan_text(text)

    if not hits:
        scores = {"Neutral": 0.55, "Happy": 0.15, "Sad": 0.1,
                  "Angry": 0.08, "Fear": 0.07, "Surprise": 0.03, "Disgust": 0.02}
        return "Neutral", scores

    counts = {}
    for emo in hits.values():
        counts[emo] = counts.get(emo, 0) + 1
    total = sum(counts.values())

    all_emotions = ["Happy", "Sad", "Angry", "Fear", "Surprise", "Disgust", "Neutral"]
    scores = {e: 0.02 for e in all_emotions}
    for emo, c in counts.items():
        scores[emo] = round(0.5 + 0.4 * (c / total), 3)

    # normalize to sum ~1.0
    s = sum(scores.values())
    scores = {k: round(v / s, 4) for k, v in scores.items()}
    top_emotion = max(scores.items(), key=lambda kv: kv[1])[0]
    return top_emotion, scores


def classify_emotion(text: str):
    """
    Main entry point. Returns:
        top_emotion (str), confidence (float 0-1), all_scores (dict emotion->score)
    """
    classifier = load_model()

    if classifier is None:
        top_emotion, scores = _fallback_classify(text)
        confidence = scores[top_emotion]
        return top_emotion, confidence, scores

    raw_results = classifier(text)
    # pipeline with top_k=None returns [[{label, score}, ...]]
    if isinstance(raw_results[0], list):
        raw_results = raw_results[0]

    scores = {}
    for item in raw_results:
        mapped = LABEL_MAP.get(item["label"].lower(), item["label"].title())
        scores[mapped] = round(float(item["score"]), 4)

    top_emotion = max(scores.items(), key=lambda kv: kv[1])[0]
    confidence = scores[top_emotion]
    return top_emotion, confidence, scores


def get_recommendation(emotion: str) -> list:
    return RECOMMENDATIONS.get(emotion, ["Take care of yourself today."])


def get_emoji(emotion: str) -> str:
    return EMOTION_EMOJI.get(emotion, "🙂")
