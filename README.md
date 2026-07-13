# AI Emotion Detection & Sentiment Intelligence System

A Streamlit web app that detects human emotions from text using a free,
open-source HuggingFace transformer model, with SQLite-backed user
accounts, history tracking, an analytics dashboard, and personalized
recommendations.

## Features
- **User authentication** — register/login, passwords hashed with
  PBKDF2-HMAC-SHA256 (Python stdlib `hashlib`, no external crypto
  dependency).
- **Text emotion detection** — 7-class classification (Happy, Sad,
  Angry, Fear, Surprise, Disgust, Neutral) with per-class confidence
  scores, via `j-hartmann/emotion-english-distilroberta-base`
  (free, runs on CPU).
- **Automatic offline fallback** — if the transformer model can't load
  (no internet / no torch), a keyword-trie-based classifier keeps the
  app fully functional.
- **History tracking** — every prediction stored in SQLite, exportable
  as CSV, with a clear-history option.
- **Dashboard** — total predictions, most-detected emotion, confidence
  averages, distribution pie chart, daily & monthly trend charts.
- **Emotion transition graph** — tracks how your emotions change from
  one entry to the next and predicts your likely next emotion.
- **Smart recommendations** — actionable suggestions tailored to the
  detected emotion.

## DSA concepts implemented (`utils/data_structures.py`)
| Concept | Where it's used |
|---|---|
| Queue | `EmotionQueue` — last 10 predictions shown in the current session |
| Stack | `InteractionStack` — undo the last analyzed entry |
| Trie | `EmotionKeywordTrie` — fast keyword scan for explainable emotion signals |
| Heap | `top_k_emotions()` — top-N most frequent emotions on the dashboard |
| Tree | `EmotionTreeNode` / `build_emotion_hierarchy()` — Positive/Negative/Neutral emotion categories |
| Graph | `EmotionGraph` — directed, weighted emotion-transition graph + next-emotion prediction |
| Array / Hash Map | Confidence-score arrays and emotion→recommendation maps throughout |

## Project structure
```
emotion_app/
├── app.py                     # Main Streamlit application
├── database.py                # SQLite access layer (users, history, graph)
├── requirements.txt
├── utils/
│   ├── data_structures.py     # Queue, Stack, Trie, Heap, Tree, Graph
│   └── emotion_model.py       # HuggingFace pipeline + fallback classifier
└── data/                      # SQLite DB file created here at first run
```

## Setup
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run
```bash
streamlit run app.py
```
Open the URL Streamlit prints (usually `http://localhost:8501`).

The first analysis you run will download the emotion model
(~330 MB, one-time, cached by `@st.cache_resource`). After that it
runs entirely offline/locally — no paid API keys required.

## Database
SQLite file is created automatically at `data/emotion_system.db` on
first run, with two core tables (`Users`, `Emotion_History`) plus a
supporting `Emotion_Graph` table for the transition graph feature.

## Extending to voice / facial emotion detection
The architecture leaves room to add:
- **Voice**: record audio in Streamlit (`streamlit-webrtc` or file
  upload), transcribe with a free ASR model (e.g. `openai/whisper-base`
  via `transformers`), then run the transcript through the existing
  `classify_emotion()` pipeline.
- **Face**: capture webcam frames (`streamlit-webrtc` + OpenCV),
  run a free facial-emotion CNN (e.g. a `fer` or ONNX model), and log
  results into the same `Emotion_History` table with a `source` column
  (`text` / `voice` / `face`).
