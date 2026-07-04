"""
GoEmotions Emotion Classifier — Streamlit GUI
=============================================
Usage:
    pip install streamlit plotly scikit-learn
    streamlit run app.py

Place go_emotions_model.pkl in the same directory, or update the path in the sidebar.
"""

import re
import pickle
import numpy as np
import streamlit as st
import plotly.graph_objects as go

# ── CONFIG ────────────────────────────────────────────────────
MODEL_PATH = "go_emotions_model.pkl"

EMOTION_META = {
    "Positive_All":  {"label": "Positive",       "emoji": "😊", "hex": "#4ADE80", "sub": "admiration · gratitude · love · optimism · relief · pride"},
    "Joy_All":       {"label": "Joy",             "emoji": "😄", "hex": "#FACC15", "sub": "amusement · excitement · joy"},
    "Ambiguous":     {"label": "Ambiguous",       "emoji": "🤔", "hex": "#A78BFA", "sub": "realization · surprise · curiosity · confusion"},
    "Sadness_All":   {"label": "Sadness",         "emoji": "😢", "hex": "#60A5FA", "sub": "disappointment · grief · remorse · sadness"},
    "Anger_Disgust": {"label": "Anger / Disgust", "emoji": "😠", "hex": "#F87171", "sub": "anger · annoyance · disapproval · disgust"},
    "Fear_Nervous":  {"label": "Fear / Nervous",  "emoji": "😨", "hex": "#FB923C", "sub": "fear · nervousness"},
    "neutral":       {"label": "Neutral",          "emoji": "😐", "hex": "#94A3B8", "sub": "no strong emotion"},
}

EXAMPLES = [
    "I can't believe how amazing that concert was, I'm still buzzing!",
    "This is absolutely infuriating. Nobody ever listens.",
    "I'm not sure what to make of this situation — it's all very confusing.",
    "She passed away quietly in her sleep. We'll miss her every day.",
    "The meeting went fine I suppose. Nothing to write home about.",
    "I'm terrified about the results tomorrow. What if it's bad news?",
    "Oh wow, I genuinely did not see that coming at all.",
    "Thanks so much, you've been incredibly kind and helpful!",
]

# ── PAGE SETUP ────────────────────────────────────────────────
st.set_page_config(
    page_title="GoEmotions · Emotion Classifier",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── GLOBAL CSS ────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;500;600;700;800&family=Instrument+Sans:ital,wght@0,400;0,500;1,400&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Instrument Sans', sans-serif !important;
    background-color: #FAFAF8 !important;
    color: #1C1C1A !important;
}

#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2.5rem 3rem 4rem !important; max-width: 1200px; }

h1, h2, h3 { font-family: 'Syne', sans-serif !important; letter-spacing: -0.02em; }

/* Sidebar */
[data-testid="stSidebar"] { background: #1C1C1A !important; border-right: none !important; }
[data-testid="stSidebar"] * { color: #C8C5BC !important; font-family: 'Instrument Sans', sans-serif !important; }
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 { font-family: 'Syne', sans-serif !important; color: #F5F4F0 !important; }
[data-testid="stSidebar"] hr { border-color: #2E2E2C !important; }

/* Text area */
.stTextArea textarea {
    background: #FFFFFF !important;
    border: 1.5px solid #E2E0D8 !important;
    border-radius: 12px !important;
    font-family: 'Instrument Sans', sans-serif !important;
    font-size: 1.05rem !important;
    color: #1C1C1A !important;
    padding: 1rem 1.2rem !important;
    line-height: 1.7 !important;
    transition: border-color 0.2s, box-shadow 0.2s !important;
}
.stTextArea textarea:focus {
    border-color: #1C1C1A !important;
    box-shadow: 0 0 0 3px rgba(28,28,26,0.08) !important;
}
.stTextArea label { display: none !important; }

/* Analyse button */
.stButton > button {
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.95rem !important;
    letter-spacing: 0.04em !important;
    text-transform: uppercase !important;
    background: #1C1C1A !important;
    color: #FAFAF8 !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.75rem 2.5rem !important;
    transition: background 0.18s, transform 0.12s !important;
    width: 100%;
}
.stButton > button:hover { background: #3D3D3A !important; transform: translateY(-1px) !important; }
.stButton > button:active { transform: translateY(0) !important; }

/* Example buttons */
div[data-testid="column"] .stButton > button {
    background: #FFFFFF !important;
    color: #4A4A46 !important;
    border: 1.5px solid #E2E0D8 !important;
    font-family: 'Instrument Sans', sans-serif !important;
    font-weight: 400 !important;
    font-size: 0.8rem !important;
    text-transform: none !important;
    letter-spacing: 0 !important;
    padding: 0.5rem 0.9rem !important;
    border-radius: 8px !important;
    height: auto !important;
    white-space: normal !important;
    line-height: 1.4 !important;
}
div[data-testid="column"] .stButton > button:hover {
    background: #F5F4F0 !important;
    border-color: #1C1C1A !important;
    transform: none !important;
}

/* Section labels */
.section-label {
    font-family: 'Syne', sans-serif;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.13em;
    text-transform: uppercase;
    color: #A8A59C;
    margin: 1.6rem 0 0.5rem;
}

/* Emotion chips */
.chips-row { display: flex; flex-wrap: wrap; gap: 10px; margin: 0.2rem 0 1rem; }
.chip {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 0.48rem 1.1rem;
    border-radius: 50px;
    font-family: 'Instrument Sans', sans-serif;
    font-size: 0.92rem;
    font-weight: 500;
    border: 1.5px solid;
}
.chip-conf { font-size: 0.76rem; font-weight: 400; opacity: 0.65; }

/* No detection notice */
.no-detect {
    padding: 1.1rem 1.4rem;
    background: #F5F4F0;
    border-radius: 10px;
    font-size: 0.9rem;
    color: #7A7870;
    font-style: italic;
    border-left: 3px solid #E2E0D8;
}

/* Info box */
.info-box {
    background: #F0EFE9;
    border-radius: 10px;
    padding: 0.9rem 1.1rem;
    font-size: 0.85rem;
    color: #5A5850;
    line-height: 1.6;
    margin-top: 0.6rem;
}

/* Stats strip */
.stats-strip { display: flex; gap: 10px; margin: 0.8rem 0; }
.stat-box {
    flex: 1;
    background: #2A2A28;
    border-radius: 8px;
    padding: 0.85rem 1rem;
    text-align: center;
}
.stat-val { font-family: 'Syne', sans-serif; font-size: 1.4rem; font-weight: 700; color: #4ADE80; line-height: 1.1; }
.stat-key { font-size: 0.68rem; letter-spacing: 0.08em; text-transform: uppercase; color: #5A5850; margin-top: 2px; }

/* Class legend */
.legend-item { display: flex; align-items: flex-start; gap: 9px; padding: 5px 0; border-bottom: 1px solid #2E2E2C; }
.legend-dot { width: 9px; height: 9px; border-radius: 50%; margin-top: 5px; flex-shrink: 0; }
.legend-name { font-size: 0.83rem; color: #E8E6DF; font-weight: 500; }
.legend-sub  { font-size: 0.7rem; color: #52504A; line-height: 1.4; margin-top: 1px; }

/* Divider */
.thin-divider { border: none; border-top: 1.5px solid #ECEAE2; margin: 1.6rem 0; }

/* Expander */
[data-testid="stExpander"] {
    border: 1.5px solid #E2E0D8 !important;
    border-radius: 10px !important;
    background: #FFFFFF !important;
}
</style>
""", unsafe_allow_html=True)


# ── HELPERS ───────────────────────────────────────────────────
def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s'!?.,]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@st.cache_resource(show_spinner=False)
def load_model(path: str):
    with open(path, "rb") as f:
        data = pickle.load(f)
    return (
        data["pipeline"],
        np.array(data["best_thresholds"]),
        data["major_classes"],
    )


def predict(text, pipeline, thresholds, classes):
    cleaned    = clean_text(text)
    probs      = pipeline.predict_proba([cleaned])[0]
    preds      = (probs >= thresholds).astype(int)
    detected   = [(cls, float(probs[i])) for i, cls in enumerate(classes) if preds[i]]
    all_scores = [(cls, float(probs[i])) for i, cls in enumerate(classes)]
    return detected, all_scores, cleaned


# ── SESSION STATE ─────────────────────────────────────────────
if "input_text" not in st.session_state:
    st.session_state.input_text = ""


# ── SIDEBAR ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎭 GoEmotions")
    st.markdown("*Multi-label emotion detection*")
    st.markdown("---")

    model_path = st.text_input("Model file path", value=MODEL_PATH)

    try:
        pipeline_obj, base_thresholds, major_classes = load_model(model_path)
        model_ok = True
        st.success("Model loaded ✓", icon="✅")
    except FileNotFoundError:
        model_ok = False
        st.error(f"Not found: `{model_path}`")
    except Exception as e:
        model_ok = False
        st.error(f"Load error: {e}")

    st.markdown("---")
    st.markdown("### Display options")
    show_chart    = st.checkbox("Probability chart", value=True)
    show_all_prob = st.checkbox("Show all classes in chart", value=True)
    show_cleaned  = st.checkbox("Show cleaned text", value=False)

    thresh_override = st.slider(
        "Global threshold override (0 = auto)",
        min_value=0.0, max_value=0.85, value=0.0, step=0.01,
    )

    st.markdown("---")
    st.markdown("### Model performance")
    st.markdown("""
<div class="stats-strip">
  <div class="stat-box"><div class="stat-val">0.55</div><div class="stat-key">Micro F1</div></div>
  <div class="stat-box"><div class="stat-val">0.50</div><div class="stat-key">Macro F1</div></div>
</div>
<div class="stats-strip">
  <div class="stat-box"><div class="stat-val">7</div><div class="stat-key">Classes</div></div>
  <div class="stat-box"><div class="stat-val">206k</div><div class="stat-key">Rows</div></div>
</div>
""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Emotion classes")
    legend_html = ""
    for key, meta in EMOTION_META.items():
        legend_html += f"""
<div class="legend-item">
  <div class="legend-dot" style="background:{meta['hex']};"></div>
  <div>
    <div class="legend-name">{meta['emoji']} {meta['label']}</div>
    <div class="legend-sub">{meta['sub']}</div>
  </div>
</div>"""
    st.markdown(legend_html, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(
        '<div style="font-size:0.7rem;color:#3A3830;line-height:1.7;">'
        "TF-IDF 50k features · bigrams<br>"
        "OneVsRest Logistic Regression<br>"
        "Per-class threshold tuning<br>"
        "Trained on GoEmotions (Reddit)"
        "</div>",
        unsafe_allow_html=True,
    )


# ── MAIN ──────────────────────────────────────────────────────

# Hero
st.markdown(
    '<div style="margin-bottom:0.2rem;">'
    '<span style="font-family:\'Syne\',sans-serif;font-size:2.6rem;font-weight:800;'
    'letter-spacing:-0.03em;color:#1C1C1A;">Emotion</span>'
    '<span style="font-family:\'Syne\',sans-serif;font-size:2.6rem;font-weight:800;'
    'letter-spacing:-0.03em;color:#4ADE80;"> Classifier</span>'
    "</div>"
    '<div style="font-size:0.95rem;color:#7A7870;margin-bottom:2rem;font-style:italic;">'
    "Detect nuanced emotions in text — 7 grouped classes, GoEmotions dataset"
    "</div>",
    unsafe_allow_html=True,
)

if not model_ok:
    st.warning("⚠️ Fix the model path in the sidebar to continue.")
    st.stop()

# ── Input ─────────────────────────────────────────────────────
st.markdown('<div class="section-label">Enter text to analyse</div>', unsafe_allow_html=True)

user_input = st.text_area(
    label="hidden",
    value=st.session_state.input_text,
    height=130,
    placeholder="Type or paste any text — a sentence, comment, tweet, review…",
    key="text_area_main",
)

analyse = st.button("→  Analyse emotion")

# ── Quick examples ────────────────────────────────────────────
st.markdown('<div class="section-label">Quick examples</div>', unsafe_allow_html=True)
ex_cols = st.columns(4)
for i, ex in enumerate(EXAMPLES):
    with ex_cols[i % 4]:
        short = ('"' + ex[:48] + '…"') if len(ex) > 50 else ('"' + ex + '"')
        if st.button(short, key=f"ex_{i}"):
            st.session_state.input_text = ex
            st.rerun()

st.markdown('<hr class="thin-divider">', unsafe_allow_html=True)

# ── Prediction output ─────────────────────────────────────────
if analyse:
    raw_text = user_input.strip()
    if not raw_text:
        st.warning("Please enter some text before analysing.")
        st.stop()

    thresholds = base_thresholds.copy()
    if thresh_override > 0.0:
        thresholds = np.full_like(base_thresholds, thresh_override)

    with st.spinner("Running inference…"):
        detected, all_scores, cleaned = predict(
            raw_text, pipeline_obj, thresholds, major_classes
        )

    # Detected emotion chips
    st.markdown('<div class="section-label">Detected emotions</div>', unsafe_allow_html=True)

    if detected:
        chips_html = '<div class="chips-row">'
        for cls, prob in sorted(detected, key=lambda x: -x[1]):
            m = EMOTION_META.get(cls, {"label": cls, "emoji": "•", "hex": "#94A3B8"})
            chips_html += (
                f'<span class="chip" style="color:{m["hex"]};'
                f'border-color:{m["hex"]}55;background:{m["hex"]}12;">'
                f'{m["emoji"]} {m["label"]}'
                f'<span class="chip-conf">{prob:.0%}</span></span>'
            )
        chips_html += "</div>"
        st.markdown(chips_html, unsafe_allow_html=True)
    else:
        st.markdown(
            '<div class="no-detect">No emotion detected above the current threshold. '
            "Try lowering the <em>Global threshold override</em> in the sidebar.</div>",
            unsafe_allow_html=True,
        )

    # Probability chart
    if show_chart:
        plot_scores = all_scores if show_all_prob else [
            (c, p) for c, p in all_scores if c in {x[0] for x in detected}
        ]

        if plot_scores:
            labels      = [EMOTION_META[c]["label"] + " " + EMOTION_META[c]["emoji"] for c, _ in plot_scores]
            bar_probs   = [p for _, p in plot_scores]
            bar_colors  = [EMOTION_META[c]["hex"] for c, _ in plot_scores]
            thresh_vals = [thresholds[major_classes.index(c)] for c, _ in plot_scores]

            fig = go.Figure()

            fig.add_trace(go.Bar(
                x=labels, y=bar_probs,
                marker_color=bar_colors,
                marker_line_width=0,
                marker_opacity=0.82,
                text=[f"{p:.1%}" for p in bar_probs],
                textposition="outside",
                textfont=dict(family="Instrument Sans", size=11, color="#7A7870"),
                hovertemplate="<b>%{x}</b><br>Score: %{y:.3f}<extra></extra>",
                name="Probability",
            ))

            fig.add_trace(go.Scatter(
                x=labels, y=thresh_vals,
                mode="markers",
                marker=dict(
                    symbol="line-ew",
                    size=20,
                    color="#1C1C1A",
                    line=dict(width=2.5, color="#1C1C1A"),
                ),
                name="Threshold",
                hovertemplate="<b>%{x}</b> threshold: %{y:.2f}<extra></extra>",
            ))

            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Instrument Sans", color="#7A7870"),
                margin=dict(t=28, b=8, l=8, r=8),
                legend=dict(
                    orientation="h", yanchor="bottom", y=1.02,
                    xanchor="right", x=1, font=dict(size=11),
                ),
                xaxis=dict(
                    tickfont=dict(size=11, color="#4A4A46"),
                    gridcolor="rgba(0,0,0,0)",
                    showline=False, zeroline=False,
                ),
                yaxis=dict(
                    range=[0, 1.18],
                    tickformat=".0%",
                    tickfont=dict(size=10, color="#A8A59C"),
                    gridcolor="rgba(28,28,26,0.06)",
                    showline=False, zeroline=False,
                ),
                height=320,
                bargap=0.35,
            )
            st.plotly_chart(fig, use_container_width=True,
                            config={"displayModeBar": False})

    # Dominant emotion summary
    if detected:
        dom_cls, dom_prob = max(detected, key=lambda x: x[1])
        dom_meta = EMOTION_META.get(dom_cls, {"label": dom_cls, "emoji": "•", "sub": ""})
        st.markdown(
            f'<div class="info-box">'
            f'<strong>Dominant signal:</strong> {dom_meta["emoji"]} {dom_meta["label"]} '
            f"({dom_prob:.1%} confidence)"
            f'{"  —  " + dom_meta["sub"] if dom_meta["sub"] else ""}'
            f"</div>",
            unsafe_allow_html=True,
        )

    # Cleaned text
    if show_cleaned:
        with st.expander("🔍 Cleaned text sent to model"):
            st.code(cleaned, language=None)

# ── Footer ────────────────────────────────────────────────────
st.markdown(
    '<div style="margin-top:3rem;text-align:center;font-size:0.74rem;color:#C0BDB4;">'
    "GoEmotions · TF-IDF 50k + OneVsRest Logistic Regression · 7 grouped emotion classes"
    "</div>",
    unsafe_allow_html=True,
)
