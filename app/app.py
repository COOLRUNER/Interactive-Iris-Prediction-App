import json
from pathlib import Path

import streamlit as st

from predict import predict

st.title("Iris Species Predict")
st.write("Enter the measurements of an iris flower in centimeters, then click Predict.")

sepal_length = st.number_input("Sepal length (cm)", min_value=0.1, max_value=10.0, value=5.1, step=0.1)
sepal_width = st.number_input("Sepal width (cm)", min_value=0.1, max_value=10.0, value=3.5, step=0.1)
petal_length = st.number_input("Petal length (cm)", min_value=0.1, max_value=10.0, value=1.4, step=0.1)
petal_width = st.number_input("Petal width (cm)", min_value=0.1, max_value=10.0, value=0.2, step=0.1)

if st.button("Predict"):
    features = [sepal_length, sepal_width, petal_length, petal_width]
    species = predict(features)
    st.success(f"Predicted species: {species}")

meta = json.loads((Path(__file__).resolve().parent / "model_meta.json").read_text())

st.divider()
st.write(f"Version: {meta['version']}")
st.write(f"Best model: {meta['best_model']}")
st.write(f"MLflow run: {meta['mlflow_run_id']}")
st.write(f"Accuracy: {meta['metrics']['accuracy']:.3f}")
st.markdown("[Open MLflow UI](http://localhost:5000)")
