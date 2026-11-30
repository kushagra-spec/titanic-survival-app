import joblib
import pandas as pd
import streamlit as st

# Keep this order identical to the order used when training the model.
FEATURES = ["pclass", "sex", "age", "fare"]

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢", layout="centered")


@st.cache_resource
def load_model():
    """Load the trained decision tree once and reuse it for every prediction."""
    return joblib.load("model.joblib")


st.title("Would this passenger have survived?")
st.write("An educational model trained on the public Titanic passenger list.")

pclass = st.selectbox(
    "Ticket class",
    options=[1, 2, 3],
    format_func=lambda value: {1: "1st class", 2: "2nd class", 3: "3rd class"}[value],
)
sex_label = st.radio("Sex", ["female", "male"], horizontal=True)
age = st.slider("Age", min_value=1, max_value=80, value=30)
fare = st.slider("Fare paid", min_value=0, max_value=500, value=30)

if st.button("Predict", type="primary"):
    if not 1 <= age <= 80:
        st.error("Age must be between 1 and 80. Please adjust the slider.")
        st.stop()
    if not 0 <= fare <= 500:
        st.error("Fare must be between 0 and 500. Please adjust the slider.")
        st.stop()

    row = pd.DataFrame(
        [[pclass, 1 if sex_label == "female" else 0, age, float(fare)]],
        columns=FEATURES,
    )

    try:
        model = load_model()
    except FileNotFoundError:
        st.error("The model file is missing. Train and save `model.joblib` first.")
        st.stop()
    except Exception:
        st.error("The model could not be loaded. Check that `model.joblib` is valid.")
        st.stop()

    try:
        chance = float(model.predict_proba(row)[0][1])
    except Exception:
        st.error("Prediction failed because the input could not be processed. Please try again.")
        st.stop()

    st.metric("Estimated chance of survival", f"{chance:.0%}")
    if chance >= 0.5:
        st.success("Model reading: more likely to have survived")
    else:
        st.info("Model reading: more likely not to have survived")

    st.caption(
        "This is a learning exercise. The model is a decision tree trained on the public "
        "Titanic dataset (714 passengers after dropping missing ages). It describes a "
        "historical dataset and is not advice, a rescue assessment, or a prediction about "
        "any real person."
    )

st.markdown("---")
st.caption(
    "Inputs are ticket class, sex, age and fare, in the same order used during training. "
    "The model is cached so it is not reloaded on every click."
)
