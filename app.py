import streamlit as st

from ui_pages.ui_helpers import inject_global_styles

st.set_page_config(
    page_title="MediPredict | Diabetes Intelligence",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_global_styles()

st.sidebar.markdown("## 🩺 MediPredict")
st.sidebar.caption("Diabetes prediction intelligence")
st.sidebar.markdown("---")
st.sidebar.info("Use the pages below to enter patient data, review the prediction, inspect model performance, and learn about the project.")

st.markdown(
    """
    <section class="hero">
      <div class="eyebrow">Clinical ML • Educational use</div>
      <h1>Make every prediction<br>clearer and more responsible.</h1>
      <p>MediPredict turns eight patient indicators into an interpretable probability estimate—supported by transparent model metrics and a carefully designed workflow.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

st.markdown("### Start here")
cols = st.columns(3)
with cols[0]:
    st.markdown('<div class="card"><h3>1. Patient profile</h3><p class="small-muted">Enter the eight required health indicators with helpful ranges and validation.</p></div>', unsafe_allow_html=True)
with cols[1]:
    st.markdown('<div class="card"><h3>2. AI prediction</h3><p class="small-muted">Review the probability, risk band, and the exact threshold used by the model.</p></div>', unsafe_allow_html=True)
with cols[2]:
    st.markdown('<div class="card"><h3>3. Model transparency</h3><p class="small-muted">Explore test metrics, confusion matrix, ROC curve, and dataset notes.</p></div>', unsafe_allow_html=True)

st.markdown("\n### Quick facts")
facts = st.columns(4)
for col, label, value in zip(facts, ["Records", "Input features", "Model", "Framework"], ["768", "8", "ANN", "PyTorch"]):
    with col:
        st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>', unsafe_allow_html=True)

st.warning("Educational project only — this result is not a medical diagnosis and should never replace professional medical advice.")
