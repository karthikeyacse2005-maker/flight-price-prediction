import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="✈️ Flight Price Predictor",
    page_icon="✈️",
    layout="wide",
)

st.title("✈️ Flight Price Prediction App")
st.markdown("**Compare predictions across 5 ML models trained on Indian domestic flight data.**")
st.markdown("---")

# ─────────────────────────────────────────────
# Data Preprocessing (mirrors the notebook exactly)
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner="🔄 Loading & training models on dataset...")
def load_and_train():
    DATA_PATH = "Data_Train.xlsx"
    if not os.path.exists(DATA_PATH):
        return None, None, None, None, None

    df = pd.read_excel(DATA_PATH)
    df.dropna(inplace=True)

    # Date features
    df["Date_of_Journey"] = pd.to_datetime(df["Date_of_Journey"], format="%d/%m/%Y")
    df["day"]   = df["Date_of_Journey"].dt.day
    df["month"] = df["Date_of_Journey"].dt.month
    df["year"]  = df["Date_of_Journey"].dt.year
    df.drop("Date_of_Journey", axis=1, inplace=True)

    # Departure time
    df["Dep_Time"] = pd.to_datetime(df["Dep_Time"], format="%H:%M")
    df["Dep_hour"] = df["Dep_Time"].dt.hour
    df["Dep_min"]  = df["Dep_Time"].dt.minute
    df.drop("Dep_Time", axis=1, inplace=True)

    # Arrival time
    df["Arrival_Time"] = df["Arrival_Time"].str.split(" ").str[0]
    df["Arrival_hour"] = df["Arrival_Time"].str.split(":").str[0].astype(int)
    df["Arrival_min"]  = df["Arrival_Time"].str.split(":").str[1].astype(int)
    df.drop("Arrival_Time", axis=1, inplace=True)

    # Duration
    df["Duration_hour"] = df["Duration"].str.split(" ").str[0].str.split("h").str[0]
    df["Duration_min"]  = df["Duration"].str.split(" ").str[1].str.split("m").str[0]
    df.drop("Duration", axis=1, inplace=True)

    # Total Stops
    stops_map = {"non-stop": 0, "1 stop": 1, "2 stops": 2, "3 stops": 3, "4 stops": 4}
    df["Total_Stops"] = df["Total_Stops"].replace(stops_map)

    # Route columns
    for i, col in enumerate(["route1", "route2", "route3", "route4", "route5"]):
        df[col] = df["Route"].str.split("→").str[i].str.strip()
        df[col] = df[col].fillna("None")
    df.drop("Route", axis=1, inplace=True)

    # One-hot encode Airline
    df = pd.get_dummies(df, columns=["Airline"])

    # Label encode remaining object columns
    le = LabelEncoder()
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = le.fit_transform(df[col].astype(str))

    # Fill any remaining NaN
    df = df.fillna(0)
    df["Duration_hour"] = pd.to_numeric(df["Duration_hour"], errors="coerce").fillna(0)
    df["Duration_min"]  = pd.to_numeric(df["Duration_min"],  errors="coerce").fillna(0)

    x = df.drop("Price", axis=1)
    y = df["Price"]

    feature_cols = x.columns.tolist()

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    # Scale for SVR & KNN
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled  = scaler.transform(x_test)

    models = {
        "Linear Regression":      LinearRegression(),
        "Decision Tree":          DecisionTreeRegressor(random_state=42),
        "SVR":                    SVR(kernel="rbf", C=100, gamma=0.1, epsilon=0.1),
        "KNN Regressor":          KNeighborsRegressor(n_neighbors=5),
        "Random Forest":          RandomForestRegressor(n_estimators=100, random_state=42),
    }

    results = {}
    trained = {}
    needs_scaling = {"SVR", "KNN Regressor"}

    for name, model in models.items():
        if name in needs_scaling:
            model.fit(x_train_scaled, y_train)
            preds = model.predict(x_test_scaled)
        else:
            model.fit(x_train, y_train)
            preds = model.predict(x_test)

        r2  = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        results[name] = {"R² Score": round(r2, 4), "MAE (₹)": round(mae, 2)}
        trained[name] = model

    return trained, scaler, feature_cols, results, x.iloc[0:1] * 0  # dummy row template


# ─────────────────────────────────────────────
# Load
# ─────────────────────────────────────────────
loaded = load_and_train()

if loaded[0] is None:
    st.error(
        "⚠️ **`Data_Train.xlsx` not found.**\n\n"
        "Please place `Data_Train.xlsx` in the same folder as `app.py` and restart."
    )
    st.stop()

trained_models, scaler, feature_cols, model_results, dummy_row = loaded

# ─────────────────────────────────────────────
# Sidebar – Model Performance
# ─────────────────────────────────────────────
st.sidebar.title("📊 Model Performance")
st.sidebar.markdown("*Evaluated on 20% hold-out test set*")
perf_df = pd.DataFrame(model_results).T
st.sidebar.dataframe(perf_df.style.highlight_max(subset=["R² Score"], color="#c6efce")
                                   .highlight_min(subset=["MAE (₹)"], color="#c6efce"),
                     use_container_width=True)

# ─────────────────────────────────────────────
# Sidebar – Model Selector
# ─────────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.title("🤖 Choose Model")
model_choice = st.sidebar.radio(
    "Select a model for prediction:",
    list(trained_models.keys()),
    index=4,  # default: Random Forest
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    f"**Selected:** `{model_choice}`\n\n"
    f"R² = **{model_results[model_choice]['R² Score']}**  |  "
    f"MAE = **₹{model_results[model_choice]['MAE (₹)']}**"
)

# ─────────────────────────────────────────────
# Main – Input Form
# ─────────────────────────────────────────────
st.subheader("📋 Enter Flight Details")

col1, col2, col3 = st.columns(3)

with col1:
    airline = st.selectbox("Airline", [
        "IndiGo", "Air India", "Jet Airways", "SpiceJet",
        "Multiple carriers", "GoAir", "Vistara",
        "Air Asia", "Trujet", "Jet Airways Business",
        "Multiple carriers Premium economy", "Vistara Premium economy"
    ])
    source = st.selectbox("Source", ["Banglore", "Delhi", "Kolkata", "Mumbai", "Chennai"])
    destination = st.selectbox("Destination", [
        "Banglore", "Cochin", "Delhi", "New Delhi", "Hyderabad", "Kolkata"
    ])

with col2:
    stops = st.selectbox("Total Stops", [0, 1, 2, 3, 4],
                         format_func=lambda x: {0:"Non-stop",1:"1 Stop",2:"2 Stops",3:"3 Stops",4:"4 Stops"}[x])
    dep_hour = st.slider("Departure Hour", 0, 23, 10)
    dep_min  = st.slider("Departure Minute", 0, 59, 30, step=5)

with col3:
    journey_day   = st.slider("Journey Day", 1, 31, 15)
    journey_month = st.slider("Journey Month", 1, 12, 5)
    dur_hour = st.slider("Flight Duration (hours)", 0, 24, 2)
    dur_min  = st.slider("Flight Duration (minutes)", 0, 55, 30, step=5)

# Derived arrival time (approximate)
arrival_hour = (dep_hour + dur_hour + (dep_min + dur_min) // 60) % 24
arrival_min  = (dep_min + dur_min) % 60

# ─────────────────────────────────────────────
# Build Input Row Matching Training Features
# ─────────────────────────────────────────────
def build_input(feature_cols):
    row = {col: 0 for col in feature_cols}

    # Numeric fields
    row["Total_Stops"]    = stops
    row["day"]            = journey_day
    row["month"]          = journey_month
    row["year"]           = 2019
    row["Dep_hour"]       = dep_hour
    row["Dep_min"]        = dep_min
    row["Arrival_hour"]   = arrival_hour
    row["Arrival_min"]    = arrival_min
    row["Duration_hour"]  = dur_hour
    row["Duration_min"]   = dur_min

    # Airline one-hot
    airline_col = f"Airline_{airline}"
    if airline_col in row:
        row[airline_col] = 1

    # Label-encoded categoricals: Source, Destination, route1–5, Additional_Info
    # Use simple ordinal mapping (same categories seen during training)
    source_map = {"Banglore": 0, "Chennai": 1, "Delhi": 2, "Kolkata": 3, "Mumbai": 4}
    dest_map   = {"Banglore": 0, "Cochin": 1, "Delhi": 2, "Hyderabad": 3, "Kolkata": 4, "New Delhi": 5}

    if "Source"      in row: row["Source"]      = source_map.get(source, 0)
    if "Destination" in row: row["Destination"] = dest_map.get(destination, 0)

    # route1 = source airport code (approximation)
    src_code_map  = {"Banglore":"BLR","Delhi":"DEL","Kolkata":"CCU","Mumbai":"BOM","Chennai":"MAA"}
    dest_code_map = {"Banglore":"BLR","Cochin":"COK","Delhi":"DEL","New Delhi":"DEL",
                     "Hyderabad":"HYD","Kolkata":"CCU"}

    airport_le_map = {
        "BLR":0,"BOM":1,"CCU":2,"COK":3,"DEL":4,"HYD":5,
        "MAA":6,"NAG":7,"IXR":8,"BBI":9,"LKO":10,"None":11
    }
    if "route1" in row:
        row["route1"] = airport_le_map.get(src_code_map.get(source, "None"), 11)
    if "route2" in row:
        row["route2"] = airport_le_map.get(dest_code_map.get(destination, "None"), 11)
    if "route3" in row: row["route3"] = 11
    if "route4" in row: row["route4"] = 11
    if "route5" in row: row["route5"] = 11
    if "Additional_Info" in row: row["Additional_Info"] = 0

    return pd.DataFrame([row])[feature_cols]

# ─────────────────────────────────────────────
# Predict Button
# ─────────────────────────────────────────────
st.markdown("---")
predict_col, compare_col = st.columns([1, 2])

with predict_col:
    if st.button("🔮 Predict Price", use_container_width=True):
        input_df = build_input(feature_cols)
        needs_scaling = {"SVR", "KNN Regressor"}

        if model_choice in needs_scaling:
            input_scaled = scaler.transform(input_df)
            pred = trained_models[model_choice].predict(input_scaled)[0]
        else:
            pred = trained_models[model_choice].predict(input_df)[0]

        st.success(f"### 💰 Estimated Price: ₹ {int(pred):,}")
        st.caption(f"Model: **{model_choice}** | R²: {model_results[model_choice]['R² Score']}")

with compare_col:
    if st.button("📊 Compare All Models", use_container_width=True):
        input_df = build_input(feature_cols)
        input_scaled = scaler.transform(input_df)
        needs_scaling = {"SVR", "KNN Regressor"}

        st.markdown("#### Predictions from All Models")
        comparison = {}
        for name, model in trained_models.items():
            if name in needs_scaling:
                p = model.predict(input_scaled)[0]
            else:
                p = model.predict(input_df)[0]
            comparison[name] = {
                "Predicted Price (₹)": f"₹ {int(p):,}",
                "R² Score": model_results[name]["R² Score"],
                "MAE (₹)": f"₹ {model_results[name]['MAE (₹)']:,}",
            }

        comp_df = pd.DataFrame(comparison).T
        st.dataframe(comp_df, use_container_width=True)

# ─────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────
st.markdown("---")
st.caption(
    "Models trained on `Data_Train.xlsx` | "
    "Preprocessing: date/time extraction, one-hot encoding (Airline), label encoding (Source/Destination/Route)"
)
