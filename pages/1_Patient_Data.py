import streamlit as st

from ui_pages.ui_helpers import FEATURES, LABELS, RANGES, inject_global_styles, validate_inputs

inject_global_styles()

st.title("Patient data")
st.caption("Enter the profile used by MediPredict. The values are processed with the same saved imputer and scaler used during model development.")

if "patient_values" not in st.session_state:
    st.session_state.patient_values = {
        "Pregnancies": 2.0, "Glucose": 120.0, "BloodPressure": 70.0,
        "SkinThickness": 25.0, "Insulin": 80.0, "BMI": 32.0,
        "DiabetesPedigreeFunction": 0.47, "Age": 33.0,
    }

with st.form("patient_form"):
    st.markdown("### Clinical indicators")
    st.info("Tip: zero values for Glucose, blood pressure, skin thickness, insulin, and BMI are treated as missing during preprocessing.")
    values = {}
    c1, c2 = st.columns(2)
    for index, name in enumerate(FEATURES):
        column = c1 if index % 2 == 0 else c2
        with column:
            low, high = RANGES[name]
            step = 0.01 if name == "DiabetesPedigreeFunction" else 1.0
            values[name] = st.number_input(LABELS[name], min_value=float(low), max_value=float(high), value=float(st.session_state.patient_values[name]), step=step, key=f"input_{name}")
    submitted = st.form_submit_button("Save patient profile", width="stretch")

if submitted:
    errors = validate_inputs(values)
    if errors:
        for error in errors:
            st.error(error)
    else:
        st.session_state.patient_values = values
        st.session_state.patient_ready = True
        st.session_state.pop("prediction", None)
        st.success("Patient profile saved. Open **AI Prediction** from the sidebar to calculate the estimate.")

left, right = st.columns(2)
with left:
    if st.button("Load a realistic example", width="stretch"):
        example = {"Pregnancies": 6.0, "Glucose": 148.0, "BloodPressure": 72.0, "SkinThickness": 35.0, "Insulin": 0.0, "BMI": 33.6, "DiabetesPedigreeFunction": 0.627, "Age": 50.0}
        st.session_state.patient_values = example
        for name, val in example.items():
            st.session_state[f"input_{name}"] = float(val)
        st.session_state.pop("prediction", None)
        st.rerun()
with right:
    if st.button("Reset form", width="stretch"):
        defaults = {"Pregnancies": 2.0, "Glucose": 120.0, "BloodPressure": 70.0, "SkinThickness": 25.0, "Insulin": 80.0, "BMI": 32.0, "DiabetesPedigreeFunction": 0.47, "Age": 33.0}
        st.session_state.patient_values = defaults
        for name, val in defaults.items():
            st.session_state[f"input_{name}"] = float(val)
        st.session_state.pop("patient_ready", None)
        st.session_state.pop("prediction", None)
        st.rerun()

st.markdown("### Input guide")
st.dataframe(
    [{"Indicator": LABELS[name], "Expected range": f"{RANGES[name][0]:g} – {RANGES[name][1]:g}"} for name in FEATURES],
    width="stretch",
    hide_index=True,
)
