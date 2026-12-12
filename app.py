from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from zenml import Model
from zenml.client import Client


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_NAME = "prices_predictor"
FEATURE_COLUMNS = [
    "Order", "PID", "MS SubClass", "Lot Frontage", "Lot Area",
    "Overall Qual", "Overall Cond", "Year Built", "Year Remod/Add",
    "Mas Vnr Area", "BsmtFin SF 1", "BsmtFin SF 2", "Bsmt Unf SF",
    "Total Bsmt SF", "1st Flr SF", "2nd Flr SF", "Low Qual Fin SF",
    "Gr Liv Area", "Bsmt Full Bath", "Bsmt Half Bath", "Full Bath",
    "Half Bath", "Bedroom AbvGr", "Kitchen AbvGr", "TotRms AbvGrd",
    "Fireplaces", "Garage Yr Blt", "Garage Cars", "Garage Area",
    "Wood Deck SF", "Open Porch SF", "Enclosed Porch", "3Ssn Porch",
    "Screen Porch", "Pool Area", "Misc Val", "Mo Sold", "Yr Sold",
]


@st.cache_data
def load_defaults() -> dict:
    archive_path = PROJECT_ROOT / "data" / "archive.zip"
    data = pd.read_csv(archive_path)
    return {
        column: float(data[column].median())
        for column in FEATURE_COLUMNS
    }


@st.cache_resource
def load_model():
    client = Client()
    versions = client.list_model_versions(
        model_name_or_id=MODEL_NAME,
        size=100,
    )

    for version in sorted(
        (item for item in versions.items),
        key=lambda item: item.number,
        reverse=True,
    ):
        try:
            model = Model(name=MODEL_NAME, version=str(version.number))
            pipeline = model.load_artifact("sklearn_pipeline")
            return pipeline, version.number
        except (ValueError, RuntimeError, FileNotFoundError):
            continue

    raise RuntimeError(
        "No trained sklearn_pipeline artifact was found. Run run_pipeline.py first."
    )


st.set_page_config(page_title="House Price Predictor", page_icon="🏠")
st.title("🏠 House Price Predictor")
st.write("Enter house details to estimate the sale price.")

try:
    pipeline, model_version = load_model()
except Exception as exc:
    st.error(str(exc))
    st.stop()

defaults = load_defaults()

with st.form("prediction_form"):
    st.subheader("Main features")
    col1, col2, col3 = st.columns(3)

    with col1:
        lot_area = st.number_input(
            "Lot area (sq ft)", min_value=0.0, value=defaults["Lot Area"]
        )
        overall_qual = st.slider(
            "Overall quality", 1, 10, int(defaults["Overall Qual"])
        )
        year_built = st.number_input(
            "Year built", min_value=1800, max_value=2026,
            value=int(defaults["Year Built"]),
        )

    with col2:
        gr_liv_area = st.number_input(
            "Above-ground living area (sq ft)",
            min_value=0.0,
            value=defaults["Gr Liv Area"],
        )
        garage_cars = st.slider(
            "Garage capacity", 0, 5, int(defaults["Garage Cars"])
        )
        garage_area = st.number_input(
            "Garage area (sq ft)", min_value=0.0,
            value=defaults["Garage Area"],
        )

    with col3:
        total_bsmt = st.number_input(
            "Total basement area (sq ft)", min_value=0.0,
            value=defaults["Total Bsmt SF"],
        )
        first_floor = st.number_input(
            "First-floor area (sq ft)", min_value=0.0,
            value=defaults["1st Flr SF"],
        )
        bedrooms = st.slider(
            "Bedrooms", 0, 10, int(defaults["Bedroom AbvGr"])
        )

    with st.expander("Advanced numeric features"):
        advanced_values = {}
        advanced_columns = [
            column for column in FEATURE_COLUMNS
            if column not in {
                "Lot Area", "Overall Qual", "Year Built", "Gr Liv Area",
                "Garage Cars", "Garage Area", "Total Bsmt SF",
                "1st Flr SF", "Bedroom AbvGr",
            }
        ]
        columns = st.columns(3)
        for index, column in enumerate(advanced_columns):
            with columns[index % 3]:
                advanced_values[column] = st.number_input(
                    column,
                    value=float(defaults[column]),
                    step=1.0,
                )

    submitted = st.form_submit_button("Predict price", type="primary")

if submitted:
    values = defaults.copy()
    values.update(advanced_values)
    values.update({
        "Lot Area": lot_area,
        "Overall Qual": overall_qual,
        "Year Built": year_built,
        "Gr Liv Area": gr_liv_area,
        "Garage Cars": garage_cars,
        "Garage Area": garage_area,
        "Total Bsmt SF": total_bsmt,
        "1st Flr SF": first_floor,
        "Bedroom AbvGr": bedrooms,
    })

    input_frame = pd.DataFrame([[values[column] for column in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
    input_frame["Gr Liv Area"] = np.log1p(input_frame["Gr Liv Area"])

    prediction = pipeline.predict(input_frame)
    estimated_price = float(prediction[0])

    st.success(f"Estimated sale price: **${estimated_price:,.2f}**")
    st.caption(f"Prediction generated by model version {model_version}.")
