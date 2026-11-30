# Titanic Survival Predictor — InternCircle Project 05

Interactive Streamlit app that wraps the Project 04 decision-tree classifier. Choose ticket class, sex, age and fare; the app returns a live survival probability from a saved `model.joblib`.

**Live app:** pending Streamlit Community Cloud deployment. Deploy with this prefilled link after signing in: https://share.streamlit.io/deploy?repository=kushagra-spec/titanic-survival-app&branch=main&mainModule=app.py

**GitHub repo:** https://github.com/kushagra-spec/titanic-survival-app

**Data:** public Titanic dataset from `sns.load_dataset('titanic')`, using 714 passengers after dropping missing ages. This is an educational example, not advice or a prediction about a real person.

## Files

- `app.py` — Streamlit interface with cached model loading, input validation, prediction and captions.
- `model.joblib` — trained `DecisionTreeClassifier(max_depth=4, random_state=42)`.
- `train_model.ipynb` — notebook that trains, saves and verifies the model.
- `requirements.txt` — pinned packages for Streamlit Community Cloud.
- `prediction_screenshot.jpg` — screenshot of a live prediction (1st class, female, age 30, fare 30 → 96%).

![Prediction screenshot](prediction_screenshot.jpg)

## Model details

Feature order is fixed as `["pclass", "sex", "age", "fare"]`, with `sex` encoded as 1 for female and 0 for male. The tree was trained on 571 passengers and scored 79.7% accuracy on 143 held-out passengers.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
