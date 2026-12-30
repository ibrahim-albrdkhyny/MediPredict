import streamlit as st

from ui_pages.ui_helpers import FEATURES, LABELS, THRESHOLD, inject_global_styles, load_dataset

inject_global_styles()

st.title("About MediPredict")
st.caption("A compact, transparent view of the data, method, and responsible-use boundaries.")

df = load_dataset()

st.markdown("### What this project does")
st.write("MediPredict is an educational diabetes prediction system built with Python, PyTorch, scikit-learn, and Streamlit. It uses an artificial neural network to learn patterns from the Pima Indians Diabetes dataset and return a probability estimate for a new profile.")

cols = st.columns(4)
for col, label, value in zip(cols, ["Dataset rows", "Features", "Target", "Missing-value strategy"], [f"{len(df):,}", "8", "y", "Median"]):
    with col:
        st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>', unsafe_allow_html=True)

left, right = st.columns(2)
with left:
    st.markdown("### Features used")
    st.dataframe([{"Feature": LABELS[name], "Column": name} for name in FEATURES], width="stretch", hide_index=True)
with right:
    st.markdown("### Processing pipeline")
    st.markdown(f"1. Replace physiologically invalid zero sentinels with missing values.\n2. Fit median imputation on the training split.\n3. Standardize all eight features with `StandardScaler`.\n4. Pass the transformed row through an 8 → 16 → 8 → 1 ANN (with `Dropout(0.2)`).\n5. Apply a sigmoid function and a {THRESHOLD:.2f} decision threshold.")

st.markdown("### Responsible use")
st.error("This application is for education and demonstration only. It is not a medical device, does not provide diagnosis or treatment, and should not be used to make healthcare decisions.")
st.write("Model performance depends on the original dataset, preprocessing choices, threshold, and population. A model score can be wrong in either direction. Seek a qualified healthcare professional for symptoms, screening, diagnosis, or treatment.")

with st.expander("Dataset profile"):
    st.dataframe(df.describe().T.round(2), width="stretch")
