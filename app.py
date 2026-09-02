"""
Streamlit Web User Interface with telemetry and confidence scoring metrics.
"""
import streamlit as st
from src.predictor import MotoBotInference

st.set_page_config(
    page_title="MotoBot AI | Two-Wheeler Expert",
    page_icon="🏍️",
    layout="wide"
)

@st.cache_resource
def get_engine():
    return MotoBotInference()

engine = get_engine()

# Sidebar: System Telemetry & Documentation
with st.sidebar:
    st.header("⚙️ Architecture Telemetry")
    st.markdown("""
    - **Vectorization:** Sublinear TF-IDF (1,2 n-grams)
    - **Classification:** Multinomial Logistic Regression
    - **Inference Latency:** < 5ms
    - **Confidence Boundary:** 0.28 cutoff
    """)
    st.divider()
    st.caption("Undergraduate Data Science & AI Portfolio Project")

st.title("🏍️ MotoBot: Two-Wheeler Diagnostics & Customization Agent")
st.caption("Natural Language Processing Pipeline with Confidence-Calibrated Intent Inference")

if "history" not in st.session_state:
    st.session_state.history = [
        {"role": "assistant", "content": "MotoBot core active. Submit telemetry, mechanical symptoms, or build parameters."}
    ]

for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("E.g., 'Starter motor clicking but won't crank', 'Chain slack free play'..."):
    st.session_state.history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    tag, confidence, reply = engine.predict(prompt)
    formatted_reply = f"{reply}\n\n*`[Inferred Intent: {tag} | Confidence: {confidence*100:.1f}%]`*"
    
    st.session_state.history.append({"role": "assistant", "content": formatted_reply})
    with st.chat_message("assistant"):
        st.markdown(formatted_reply)