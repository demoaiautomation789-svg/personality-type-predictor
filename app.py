import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

# ------------------------------------------------------------
# Load saved model files (same folder as this app.py)
# ------------------------------------------------------------
model = joblib.load('personality_model.pkl')
scaler = joblib.load('scaler.pkl')
le = joblib.load('label_encoder.pkl')
feature_names = joblib.load('feature_names.pkl')

# ------------------------------------------------------------
# Each trait has 3 natural-language options mapped to a
# numeric score (Low=2, Moderate=5, High=8) that the model
# was trained on.
# ------------------------------------------------------------
TRAIT_OPTIONS = {
    "social_energy": ["Low energy around people", "Balanced", "Energized by people"],
    "alone_time_preference": ["Rarely needs alone time", "Sometimes", "Loves alone time"],
    "talkativeness": ["Quiet", "Balanced", "Very talkative"],
    "deep_reflection": ["Rarely overthinks", "Sometimes reflects", "Deep thinker"],
    "group_comfort": ["Uncomfortable in groups", "Neutral", "Comfortable in groups"],
    "party_liking": ["Dislikes parties", "Neutral", "Loves parties"],
    "listening_skill": ["Poor listener", "Average listener", "Excellent listener"],
    "empathy": ["Low empathy", "Moderate empathy", "High empathy"],
    "creativity": ["Low creativity", "Moderate creativity", "Highly creative"],
    "organization": ["Messy / disorganized", "Balanced", "Very organized"],
    "leadership": ["Prefers to follow", "Balanced", "Natural leader"],
    "risk_taking": ["Cautious", "Balanced", "Risk taker"],
    "public_speaking_comfort": ["Nervous speaking publicly", "Okay with it", "Confident speaker"],
    "curiosity": ["Low curiosity", "Moderate curiosity", "Very curious"],
    "routine_preference": ["Prefers spontaneity", "Balanced", "Prefers routine"],
    "excitement_seeking": ["Prefers calm", "Balanced", "Thrill seeker"],
    "friendliness": ["Reserved", "Balanced", "Very friendly"],
    "emotional_stability": ["Easily stressed", "Balanced", "Emotionally stable"],
    "planning": ["Spontaneous, rarely plans", "Balanced", "Plans ahead"],
    "spontaneity": ["Rarely spontaneous", "Sometimes spontaneous", "Very spontaneous"],
    "adventurousness": ["Prefers familiar things", "Balanced", "Adventurous"],
    "reading_habit": ["Rarely reads", "Reads sometimes", "Avid reader"],
    "sports_interest": ["Not interested in sports", "Somewhat interested", "Very interested"],
    "online_social_usage": ["Low usage", "Moderate usage", "High usage"],
    "travel_desire": ["Low desire to travel", "Moderate desire", "Loves traveling"],
    "gadget_usage": ["Low gadget usage", "Moderate usage", "Heavy gadget usage"],
    "work_style_collaborative": ["Prefers working solo", "Balanced", "Prefers teamwork"],
    "decision_speed": ["Slow, deliberate decisions", "Balanced", "Quick decisions"],
    "stress_handling": ["Struggles under stress", "Handles it okay", "Handles stress well"],
}

# Short description shown on hover (the "?" icon next to each field)
TRAIT_HELP = {
    "social_energy": "How energized or drained you feel after being around people",
    "alone_time_preference": "How much you enjoy spending time by yourself",
    "talkativeness": "How much you naturally talk in conversations",
    "deep_reflection": "How often you think deeply about things before acting",
    "group_comfort": "How comfortable you feel in group settings",
    "party_liking": "How much you enjoy parties and social gatherings",
    "listening_skill": "How well you listen when others are speaking",
    "empathy": "How easily you understand and share others' feelings",
    "creativity": "How often you come up with new or original ideas",
    "organization": "How structured and tidy you keep your life and plans",
    "leadership": "How comfortable you are taking charge of a group",
    "risk_taking": "How willing you are to take chances",
    "public_speaking_comfort": "How comfortable you are speaking in front of others",
    "curiosity": "How interested you are in learning new things",
    "routine_preference": "How much you prefer a fixed routine over spontaneity",
    "excitement_seeking": "How much you seek out new, thrilling experiences",
    "friendliness": "How warm and approachable you are with others",
    "emotional_stability": "How calm you stay under stress or pressure",
    "planning": "How much you plan ahead before doing things",
    "spontaneity": "How often you act on impulse without planning",
    "adventurousness": "How much you enjoy travel and new experiences",
    "reading_habit": "How often you read books or articles",
    "sports_interest": "How interested you are in sports or physical activity",
    "online_social_usage": "How much time you spend on social media",
    "travel_desire": "How much you want to travel and explore new places",
    "gadget_usage": "How often you use phones, laptops, or other devices",
    "work_style_collaborative": "Whether you prefer teamwork or working solo",
    "decision_speed": "How quickly you make decisions",
    "stress_handling": "How well you manage and recover from stress",
}

# Real-world conventional colors associated with each personality type:
# Blue = calm/introspective (Introvert), Orange = energetic/social (Extrovert),
# Green = balanced/adaptable (Ambivert)
RESULT_COLORS = {
    "Introvert": "#3F72AF",
    "Extrovert": "#F2994A",
    "Ambivert":  "#27AE60",
}

SCORE_MAP = {0: 2.0, 1: 5.0, 2: 8.0}  # option index -> numeric value model expects

# ------------------------------------------------------------
# Traits grouped into logical sections (shown as expanders).
# This keeps the page short and works well on mobile, since
# each section collapses until the user opens it.
# ------------------------------------------------------------
SECTIONS = {
    "🗣️ Social & Communication": [
        "social_energy", "alone_time_preference", "talkativeness",
        "group_comfort", "party_liking", "listening_skill", "friendliness"
    ],
    "🧠 Mind & Emotions": [
        "deep_reflection", "empathy", "creativity", "curiosity", "emotional_stability"
    ],
    "💼 Work & Planning": [
        "organization", "leadership", "planning", "decision_speed",
        "work_style_collaborative", "stress_handling"
    ],
    "🌍 Lifestyle & Adventure": [
        "risk_taking", "public_speaking_comfort", "routine_preference",
        "excitement_seeking", "spontaneity", "adventurousness", "reading_habit",
        "sports_interest", "online_social_usage", "travel_desire", "gadget_usage"
    ],
}

# ------------------------------------------------------------
# Page setup
# ------------------------------------------------------------
st.set_page_config(page_title="Personality Predictor", page_icon="🧠", layout="wide")

st.markdown(
    """
    <div style="background:#FFD343;
                padding: 30px 20px; border-radius: 12px; text-align: center; margin-bottom: 20px;">
        <div style="font-size: 40px; font-weight: 800; color: Black;">
            🧠 Personality Type Predictor
        </div>
        <div style="font-size: 16px; color: white; margin-top: 6px;">
            Open each section below and choose the option that best describes you.
            Hover over the ⓘ icon next to a trait for a quick explanation.
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# ------------------------------------------------------------
# Sections as expanders, 2 columns inside each (stacks on mobile)
# ------------------------------------------------------------
user_input = {}

for i, (section_title, features_in_section) in enumerate(SECTIONS.items()):
    with st.expander(section_title, expanded=(i == 0)):
        col1, col2 = st.columns(2)
        columns = [col1, col2]

        for j, feature in enumerate(features_in_section):
            label = feature.replace('_', ' ').title()
            options = TRAIT_OPTIONS[feature]
            help_text = TRAIT_HELP[feature]

            target_col = columns[j % 2]
            choice = target_col.selectbox(label, options, help=help_text, key=feature)
            choice_index = options.index(choice)
            user_input[feature] = SCORE_MAP[choice_index]

# ------------------------------------------------------------
# Predict button
# ------------------------------------------------------------
if st.button("Predict Personality", type="primary"):
    input_df = pd.DataFrame([user_input])[feature_names]
    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)[0]
    probabilities = model.predict_proba(input_scaled)[0]

    predicted_label = le.inverse_transform([prediction])[0]
    top_confidence = probabilities.max() * 100
    result_color = RESULT_COLORS.get(predicted_label, "#2E7D32")

    # Big result, smaller confidence line underneath, solid conventional color background
    st.markdown(
        f"""
        <div style="background: {result_color};
                    padding: 25px 20px; border-radius: 14px; text-align:center; margin: 10px 0;">
            <div style="font-size: 44px; font-weight: 800; color: white;">
                {predicted_label}
            </div>
            <div style="font-size: 18px; color: rgba(255,255,255,0.9);">
                Confidence: {top_confidence:.1f}%
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.subheader("Confidence Breakdown")

    prob_df = pd.DataFrame({
        'Personality Type': le.classes_,
        'Probability': probabilities * 100
    }).sort_values('Probability', ascending=True)  # ascending so highest bar ends up on top

    colors = [RESULT_COLORS.get(t, "#90A4AE") for t in prob_df['Personality Type']]

    fig = go.Figure(go.Bar(
        x=prob_df['Probability'],
        y=prob_df['Personality Type'],
        orientation='h',
        marker_color=colors,
        text=[f"{v:.1f}%" for v in prob_df['Probability']],
        textposition='outside',
    ))
    fig.update_layout(
        xaxis_title="Confidence (%)",
        yaxis_title="",
        xaxis_range=[0, 105],
        height=280,
        margin=dict(l=10, r=30, t=10, b=10),
        plot_bgcolor='white',
    )
    st.plotly_chart(fig, use_container_width=True)

st.divider()
st.caption("Built with SVM • Scikit-learn • Streamlit")