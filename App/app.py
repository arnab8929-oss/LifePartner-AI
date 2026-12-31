import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import requests
import streamlit as st
from catboost import CatBoostRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

GEMINI_MODEL = "gemini-3.5-flash-lite"

# ---------------------------------------------------------------------------
# App Configuration & Clean Consumer Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="LifePartner AI",
    page_icon="💞",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_CSS = """
<style>
    .stApp {
        background: radial-gradient(circle at top left, #1c2238 0%, #0f1322 55%, #161124 100%);
        color: #f8fafc;
    }
    .app-header {
        background: linear-gradient(120deg, rgba(244, 63, 94, 0.16), rgba(99, 102, 241, 0.16));
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 20px;
        padding: 1.75rem 2rem;
        margin-bottom: 1.5rem;
    }
    .app-header h1 {
        margin: 0 0 0.35rem 0;
        font-size: 2.1rem;
        letter-spacing: -0.02em;
    }
    .app-header p {
        margin: 0;
        color: #cbd5e1;
        font-size: 1rem;
    }
    .glass-card {
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 16px;
        padding: 1.25rem 1.35rem;
        margin-bottom: 1rem;
    }
    .ai-box {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.14), rgba(16, 185, 129, 0.10));
        border: 1px solid rgba(129, 140, 248, 0.35);
        border-radius: 16px;
        padding: 1.25rem 1.45rem;
        margin-top: 1rem;
    }
    .pill {
        display: inline-block;
        padding: 0.22rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-top: 0.35rem;
    }
    .pill-high {
        background: rgba(16, 185, 129, 0.18);
        color: #6ee7b7;
        border: 1px solid rgba(16, 185, 129, 0.4);
    }
    .pill-mid {
        background: rgba(245, 158, 11, 0.18);
        color: #fcd34d;
        border: 1px solid rgba(245, 158, 11, 0.4);
    }
    .pill-low {
        background: rgba(244, 63, 94, 0.18);
        color: #fda4af;
        border: 1px solid rgba(244, 63, 94, 0.4);
    }
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 14px;
        padding: 0.9rem 1rem;
    }
    .stButton > button[kind="primary"] {
        border-radius: 12px;
        padding: 0.65rem 1.35rem;
        font-weight: 600;
    }
</style>
"""
st.markdown(APP_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Dataset Paths & Schemas
# ---------------------------------------------------------------------------
DEFAULT_PATHS = {
    "individual": r"D:\LifePartnerAI\datasets\lifepartner_individual_assessment.csv",
    "partner": r"D:\LifePartnerAI\datasets\lifepartner_partner_assessment.csv",
    "boys": r"D:\LifePartnerAI\datasets\lifepartner_boy_categorical_answers.csv",
    "girls": r"D:\LifePartnerAI\datasets\lifepartner_girl_categorical_answers.csv",
}

FALLBACK_PATHS = {
    "individual": os.path.join("datasets", "lifepartner_individual_assessment.csv"),
    "partner": os.path.join("datasets", "lifepartner_partner_assessment.csv"),
    "boys": os.path.join("datasets", "lifepartner_boy_categorical_answers.csv"),
    "girls": os.path.join("datasets", "lifepartner_girl_categorical_answers.csv"),
}

INDIVIDUAL_CAT_COLS = [
    "relationship_goal",
    "commitment_timing",
    "time_for_partner",
    "handling_disagreement",
    "anger_response",
    "apology_habit",
    "smoking_habit",
    "alcohol_habit",
    "sleep_routine",
    "exercise_routine",
    "monthly_budget",
    "saving_habit",
    "large_purchase",
    "friendship_boundaries",
    "partner_social_time",
    "personal_time",
    "truth_when_difficult",
    "keeping_promises",
    "mistake_response",
    "listening_style",
    "sharing_feelings",
    "family_decisions",
    "family_boundaries",
]

INDIVIDUAL_TARGETS = [
    ("relationship_seriousness_score", "Relationship Seriousness"),
    ("emotional_self_management_score", "Emotional Self-Management"),
    ("lifestyle_habits_score", "Lifestyle Habits"),
    ("financial_responsibility_score", "Financial Responsibility"),
    ("social_boundaries_score", "Social Boundaries"),
    ("honesty_and_accountability_score", "Honesty and Accountability"),
    ("communication_style_score", "Communication Style"),
    ("family_expectations_score", "Family Expectations"),
]

PARTNER_CAT_COLS = [
    "most_important_quality",
    "emotional_support_expectation",
    "conflict_handling_expectation",
    "anger_management_expectation",
    "apology_expectation",
    "communication_frequency",
    "sharing_feelings_expectation",
    "honesty_expectation",
    "promise_keeping_expectation",
    "smoking_acceptance",
    "alcohol_acceptance",
    "sleep_routine_preference",
    "exercise_lifestyle_preference",
    "financial_stability_importance",
    "financial_management_preference",
    "spending_saving_preference",
    "large_purchase_decision",
    "friendship_boundaries_preference",
    "partner_social_time_preference",
    "personal_space_preference",
    "family_involvement_preference",
    "family_boundaries_preference",
    "commitment_timeline_expectation",
]

PARTNER_TARGETS = [
    ("emotional_expectations_score", "Emotional Expectations"),
    ("lifestyle_expectations_score", "Lifestyle Expectations"),
    ("financial_expectations_score", "Financial Expectations"),
    ("social_expectations_score", "Social Expectations"),
    ("communication_expectations_score", "Communication Expectations"),
    ("trust_expectations_score", "Trust Expectations"),
    ("family_expectations_score", "Family Expectations"),
    ("commitment_expectations_score", "Commitment Expectations"),
]

EMOTIONAL_COMM_COLS = [
    "conflict_handling",
    "anger_response",
    "apology_style",
    "sharing_feelings",
]
LIFESTYLE_FIN_COLS = [
    "smoking_habit",
    "alcohol_habit",
    "spending_saving_style",
    "sleep_routine",
]
TRUST_SOCIAL_FAMILY_COLS = [
    "friendship_boundaries",
    "honesty_when_difficult",
    "personal_space_preference",
    "family_involvement",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get_api_key() -> str:
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", "").strip()


def resolve_path(key: str) -> str | None:
    if os.path.exists(DEFAULT_PATHS[key]):
        return DEFAULT_PATHS[key]
    if os.path.exists(FALLBACK_PATHS[key]):
        return FALLBACK_PATHS[key]
    return None


def individual_label(score: float) -> str:
    if score >= 75:
        return "Strong Indicator"
    if score >= 50:
        return "Mixed / Developing"
    return "Needs Reflection"


def partner_label(score: float) -> str:
    if score >= 75:
        return "High Priority"
    if score >= 50:
        return "Moderate Priority"
    return "Flexible / Low Priority"


def pill_html(label: str) -> str:
    if label in ("Strong Indicator", "High Priority"):
        cls = "pill-high"
    elif label in ("Mixed / Developing", "Moderate Priority"):
        cls = "pill-mid"
    else:
        cls = "pill-low"
    return f'<span class="pill {cls}">{label}</span>'


def fit_encoders(df: pd.DataFrame, cat_cols: List[str]):
    encoded = df.copy()
    encoders: Dict[str, LabelEncoder] = {}
    options: Dict[str, List[str]] = {}
    for col in cat_cols:
        series = encoded[col].astype(str).fillna("Unknown")
        options[col] = sorted(series.unique().tolist())
        le = LabelEncoder()
        encoded[col] = le.fit_transform(series)
        encoders[col] = le
    return encoded, encoders, options


def encode_input_row(
    inputs: Dict[str, str],
    feature_cols: List[str],
    encoders: Dict[str, LabelEncoder],
) -> pd.DataFrame:
    row = {}
    for col in feature_cols:
        val = str(inputs[col])
        le = encoders[col]
        row[col] = int(le.transform([val])[0]) if val in le.classes_ else 0
    return pd.DataFrame([row], columns=feature_cols)


def jaccard_pct(set_a: set, set_b: set) -> float:
    union = set_a.union(set_b)
    if not union:
        return 0.0
    return round((len(set_a.intersection(set_b)) / len(union)) * 100.0, 2)


def compatibility_from_dicts(a_map: Dict[str, str], b_map: Dict[str, str]):
    s1 = jaccard_pct(
        {f"{c}:{a_map[c]}" for c in EMOTIONAL_COMM_COLS},
        {f"{c}:{b_map[c]}" for c in EMOTIONAL_COMM_COLS},
    )
    s2 = jaccard_pct(
        {f"{c}:{a_map[c]}" for c in LIFESTYLE_FIN_COLS},
        {f"{c}:{b_map[c]}" for c in LIFESTYLE_FIN_COLS},
    )
    s3 = jaccard_pct(
        {f"{c}:{a_map[c]}" for c in TRUST_SOCIAL_FAMILY_COLS},
        {f"{c}:{b_map[c]}" for c in TRUST_SOCIAL_FAMILY_COLS},
    )
    return s1, s2, s3, round((s1 + s2 + s3) / 3.0, 2)


# ---------------------------------------------------------------------------
# AI Suggestions Helper (Uses Streamlit Secrets / Env)
# ---------------------------------------------------------------------------
def generate_ai_suggestions(context_title: str, summary_lines: List[str]) -> str:
    api_key = get_api_key()
    if not api_key:
        return "Add `GEMINI_API_KEY` to Streamlit Secrets to enable AI suggestions."

    prompt = (
        "You are a warm, grounded relationship reflection coach for LifePartner AI.\n"
        f"Section: {context_title}\n"
        "Results:\n" + "\n".join(f"- {line}" for line in summary_lines) + "\n\n"
        "Provide concise, practical, empathetic suggestions:\n"
        "1. Key strengths or alignment noticed\n"
        "2. 1-2 areas to reflect on or discuss\n"
        "3. One concrete next step\n"
        "Keep it supportive, non-judgmental, and clear that scores are self-reflection tools, not guarantees."
    )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.6, "maxOutputTokens": 450},
    }

    try:
        resp = requests.post(url, params={"key": api_key}, json=payload, timeout=25)
        resp.raise_for_status()
        data = resp.json()
        candidates = data.get("candidates", [])
        if not candidates:
            return "No AI suggestions were returned for this result."
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "\n".join(p.get("text", "") for p in parts if p.get("text")).strip()
        return text or "No AI suggestions were returned for this result."
    except requests.exceptions.RequestException as exc:
        return f"Could not fetch AI suggestions right now ({exc})."


def render_ai_suggestions_block(title: str, lines: List[str]):
    st.markdown('<div class="ai-box">', unsafe_allow_html=True)
    st.markdown("### ✨ AI Suggestions")
    if not get_api_key():
        st.caption("Add `GEMINI_API_KEY` in Streamlit Secrets to show suggestions.")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    with st.spinner("Generating personalized AI suggestions..."):
        suggestion_text = generate_ai_suggestions(title, lines)
    st.markdown(suggestion_text)
    st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# In-App Model Training (No saved .pkl loading)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Preparing your assessment engine...")
def build_individual_engine(csv_path: str):
    df = pd.read_csv(csv_path).drop(columns=["respondent_id"], errors="ignore")
    target_cols = [t[0] for t in INDIVIDUAL_TARGETS]
    cat_cols = [c for c in INDIVIDUAL_CAT_COLS if c in df.columns]
    encoded, encoders, options = fit_encoders(df, cat_cols)
    feature_cols = [c for c in encoded.columns if c not in target_cols]
    X = encoded[feature_cols]

    models = {}
    for target_col, _ in INDIVIDUAL_TARGETS:
        y = encoded[target_col]
        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.20, random_state=42)
        model = ExtraTreesRegressor(
            n_estimators=500,
            max_depth=None,
            min_samples_split=4,
            min_samples_leaf=2,
            max_features=0.8,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)
        models[target_col] = model

    return {"models": models, "encoders": encoders, "options": options, "features": feature_cols}


@st.cache_resource(show_spinner="Preparing your partner insights engine...")
def build_partner_engine(csv_path: str):
    df = pd.read_csv(csv_path).drop(columns=["respondent_id"], errors="ignore")
    score_cols = [t[0] for t in PARTNER_TARGETS]
    cat_score_cols = [
        c.replace("score", "category")
        for c in score_cols
        if c.replace("score", "category") in df.columns
    ]
    cat_cols = [c for c in PARTNER_CAT_COLS if c in df.columns]
    encoded, encoders, options = fit_encoders(df, cat_cols)
    feature_cols = [c for c in encoded.columns if c not in (score_cols + cat_score_cols)]
    X = encoded[feature_cols]

    models = {}
    for target_col, _ in PARTNER_TARGETS:
        y = encoded[target_col]
        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.20, random_state=42)
        model = CatBoostRegressor(
            iterations=500,
            learning_rate=0.03,
            depth=6,
            loss_function="RMSE",
            random_seed=42,
            verbose=False,
        )
        model.fit(X_train, y_train)
        models[target_col] = model

    return {"models": models, "encoders": encoders, "options": options, "features": feature_cols}


def render_scores(items: List[Tuple[str, float, str]]):
    for i in range(0, len(items), 4):
        cols = st.columns(4)
        for col, (title, score, tag) in zip(cols, items[i : i + 4]):
            val = float(np.clip(score, 0.0, 100.0))
            with col:
                st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                st.metric(title, f"{val:.1f} / 100")
                st.progress(val / 100.0)
                st.markdown(pill_html(tag), unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)


def render_compatibility_results(s1: float, s2: float, s3: float, overall: float):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Emotional & Communication", f"{s1:.1f}%")
    c2.metric("Lifestyle & Financial", f"{s2:.1f}%")
    c3.metric("Trust, Social & Family", f"{s3:.1f}%")
    c4.metric("Overall Match", f"{overall:.1f}%")
    st.progress(float(np.clip(overall / 100.0, 0.0, 1.0)))


# ---------------------------------------------------------------------------
# Sidebar Navigation (Three Sections + Overview)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 💞 LifePartner AI")
    section = st.radio(
        "Sections",
        [
            "Overview",
            "Individual Assessment",
            "Partner Assessment",
            "Couple Compatibility",
        ],
        label_visibility="collapsed",
    )

# ---------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------
if section == "Overview":
    st.markdown(
        """
        <div class="app-header">
            <h1>💞 LifePartner AI</h1>
            <p>Explore your relationship habits, clarify what you value in a partner, and compare compatibility side by side.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("Individual Assessment")
        st.write("Answer 23 everyday questions to get personalized scores across 8 relationship dimensions.")
        st.markdown("</div>", unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("Partner Assessment")
        st.write("Share your expectations across 23 preferences to see your top relationship priorities.")
        st.markdown("</div>", unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("Couple Compatibility")
        st.write("Compare two sets of responses to view emotional, lifestyle, trust, and overall alignment.")
        st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Section 1: Individual Assessment
# ---------------------------------------------------------------------------
elif section == "Individual Assessment":
    st.markdown(
        """
        <div class="app-header">
            <h1>Individual Assessment</h1>
            <p>Reflect on your routines, communication, boundaries, and long-term outlook.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    csv_path = resolve_path("individual")
    if not csv_path:
        st.error("Assessment data is currently unavailable at the expected local path.")
        st.stop()

    engine = build_individual_engine(csv_path)

    answers: Dict[str, str] = {}
    cols = st.columns(3)
    for idx, col_name in enumerate(INDIVIDUAL_CAT_COLS):
        opts = engine["options"].get(col_name, ["Default"])
        with cols[idx % 3]:
            answers[col_name] = st.selectbox(
                col_name.replace("_", " ").title(),
                opts,
                key=f"ind_{col_name}",
            )

    if st.button("View My Assessment", type="primary"):
        X_row = encode_input_row(answers, engine["features"], engine["encoders"])
        results = []
        summary_lines = []
        for target_col, title in INDIVIDUAL_TARGETS:
            score = float(engine["models"][target_col].predict(X_row)[0])
            tag = individual_label(score)
            results.append((title, score, tag))
            summary_lines.append(f"{title}: {score:.1f}/100 ({tag})")

        st.markdown("### Your Results")
        render_scores(results)
        render_ai_suggestions_block("Individual Assessment", summary_lines)

# ---------------------------------------------------------------------------
# Section 2: Partner Assessment
# ---------------------------------------------------------------------------
elif section == "Partner Assessment":
    st.markdown(
        """
        <div class="app-header">
            <h1>Partner Assessment</h1>
            <p>Identify which qualities, habits, and boundaries matter most to you in a partner.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    csv_path = resolve_path("partner")
    if not csv_path:
        st.error("Partner preference data is currently unavailable at the expected local path.")
        st.stop()

    engine = build_partner_engine(csv_path)

    answers: Dict[str, str] = {}
    cols = st.columns(3)
    for idx, col_name in enumerate(PARTNER_CAT_COLS):
        opts = engine["options"].get(col_name, ["Default"])
        with cols[idx % 3]:
            answers[col_name] = st.selectbox(
                col_name.replace("_", " ").title(),
                opts,
                key=f"par_{col_name}",
            )

    if st.button("View Partner Priorities", type="primary"):
        X_row = encode_input_row(answers, engine["features"], engine["encoders"])
        results = []
        summary_lines = []
        for target_col, title in PARTNER_TARGETS:
            score = float(engine["models"][target_col].predict(X_row)[0])
            tag = partner_label(score)
            results.append((title, score, tag))
            summary_lines.append(f"{title}: {score:.1f}/100 ({tag})")

        st.markdown("### Your Expectation Priorities")
        render_scores(results)
        render_ai_suggestions_block("Partner Assessment", summary_lines)

# ---------------------------------------------------------------------------
# Section 3: Couple Compatibility
# ---------------------------------------------------------------------------
elif section == "Couple Compatibility":
    st.markdown(
        """
        <div class="app-header">
            <h1>Couple Compatibility</h1>
            <p>Compare two sets of responses to discover where you naturally align and where to talk.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    boy_path = resolve_path("boys")
    girl_path = resolve_path("girls")
    all_cols = EMOTIONAL_COMM_COLS + LIFESTYLE_FIN_COLS + TRUST_SOCIAL_FAMILY_COLS

    boys_df = pd.read_csv(boy_path) if boy_path else None
    girls_df = pd.read_csv(girl_path) if girl_path else None
    fallback_opts = [
        "Balanced",
        "Structured",
        "Flexible",
        "Reflective",
        "Occasional",
        "Rarely",
    ]

    a_inputs: Dict[str, str] = {}
    b_inputs: Dict[str, str] = {}

    left, right = st.columns(2)
    with left:
        st.markdown("### Person A")
        for col in all_cols:
            opts = (
                sorted(boys_df[col].dropna().astype(str).unique().tolist())
                if boys_df is not None and col in boys_df.columns
                else fallback_opts
            )
            a_inputs[col] = st.selectbox(col.replace("_", " ").title(), opts, key=f"a_{col}")

    with right:
        st.markdown("### Person B")
        for col in all_cols:
            opts = (
                sorted(girls_df[col].dropna().astype(str).unique().tolist())
                if girls_df is not None and col in girls_df.columns
                else fallback_opts
            )
            b_inputs[col] = st.selectbox(col.replace("_", " ").title(), opts, key=f"b_{col}")

    if st.button("Check Compatibility", type="primary"):
        s1, s2, s3, overall = compatibility_from_dicts(a_inputs, b_inputs)
        st.markdown("### Compatibility Breakdown")
        render_compatibility_results(s1, s2, s3, overall)

        summary_lines = [
            f"Emotional & Communication Similarity: {s1:.1f}%",
            f"Lifestyle & Financial Similarity: {s2:.1f}%",
            f"Trust, Social & Family Similarity: {s3:.1f}%",
            f"Overall Match: {overall:.1f}%",
        ]
        render_ai_suggestions_block("Couple Compatibility", summary_lines)
