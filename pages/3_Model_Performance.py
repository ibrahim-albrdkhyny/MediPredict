import streamlit as st

from ui_pages.ui_helpers import confusion_figure, format_pct, get_metrics, inject_global_styles, metric_card, model_outputs, roc_figure

inject_global_styles()

st.title("Model performance")
st.caption("Evaluation on the held-out test set. These metrics describe this model and dataset—not an individual patient.")

try:
    frame, y_true, y_pred = model_outputs()
    metrics = get_metrics((frame, y_true, y_pred))
except Exception as exc:
    st.error(f"Could not load evaluation artifacts: {exc}")
    st.stop()

cols = st.columns(5)
for col, (label, value) in zip(cols, metrics.items()):
    with col:
        metric_card(label, format_pct(value))

st.markdown("### Evaluation visuals")
left, right = st.columns(2)
with left:
    st.markdown("#### Confusion matrix")
    st.plotly_chart(confusion_figure(y_true, y_pred), width="stretch")
with right:
    st.markdown("#### ROC curve")
    st.plotly_chart(roc_figure(frame), width="stretch")

st.markdown("### Test-set snapshot")
summary = frame.assign(actual=frame.actual.map({0: "No diabetes", 1: "Diabetes"}), predicted=frame.predicted.map({0: "No diabetes", 1: "Diabetes"}))
st.dataframe(summary.head(20), width="stretch", hide_index=True)
st.caption(f"Showing the first 20 of {len(summary)} test records. The displayed probability is the model's sigmoid output.")
