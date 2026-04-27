"""
Deep Learning Project — Interactive Dashboard (Streamlit)
Run: streamlit run app/dashboard.py
"""
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib, os

import tensorflow as tf
from tensorflow import keras

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
MODELS = os.path.join(BASE, "models")

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Deep Learning Dashboard", layout="wide")
st.title("Deep Learning Project — Dashboard")

# ---------------------------------------------------------------------------
# Sidebar — model selector
# ---------------------------------------------------------------------------
model_choice = st.sidebar.selectbox(
    "Select a model",
    [
        "DNN — Heart Disease Classification",
        "DNN — Wine Quality Regression",
        "CNN — Fashion-MNIST Classification",
        "RNN — Temperature Forecasting",
        "Autoencoder — Anomaly Detection",
    ],
)

# ---------------------------------------------------------------------------
# Helper: load model with caching
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model(name):
    return keras.models.load_model(os.path.join(MODELS, name))

@st.cache_resource
def load_artifact(name):
    return joblib.load(os.path.join(MODELS, name))


# ===================================================================
# 1. DNN — Heart Disease Classification
# ===================================================================
if model_choice == "DNN — Heart Disease Classification":
    st.header("Heart Disease Prediction (DNN)")
    st.write("Enter patient clinical features to predict heart disease risk.")

    model = load_model("dnn_classification.keras")
    scaler = load_artifact("scaler_heart.pkl")

    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.slider("Age", 20, 90, 50)
        sex = st.selectbox("Sex", [0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
        cp = st.selectbox("Chest Pain Type", [0, 1, 2, 3])
        rbp = st.slider("Resting Blood Pressure", 80, 200, 120)
    with col2:
        chol = st.slider("Cholesterol", 100, 600, 200)
        fbs = st.selectbox("Fasting Blood Sugar > 120", [0, 1])
        ecg = st.selectbox("Resting ECG", [0, 1, 2])
        hr = st.slider("Max Heart Rate", 60, 220, 150)
    with col3:
        angina = st.selectbox("Exercise Angina", [0, 1])
        oldpeak = st.slider("Oldpeak", 0.0, 6.0, 1.0, 0.1)
        slope = st.selectbox("ST Slope", [0, 1, 2])

    if st.button("Predict", key="heart"):
        features = np.array([[age, sex, cp, rbp, chol, fbs, ecg, hr, angina, oldpeak, slope]])
        features_scaled = scaler.transform(features)
        prob = model.predict(features_scaled, verbose=0)[0][0]
        label = "Heart Disease" if prob > 0.5 else "No Heart Disease"

        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Prediction", label)
            st.metric("Probability", f"{prob:.2%}")
        with col_b:
            fig, ax = plt.subplots(figsize=(4, 3))
            ax.barh(["No Disease", "Disease"], [1 - prob, prob], color=["#2ecc71", "#e74c3c"])
            ax.set_xlim(0, 1)
            ax.set_title("Prediction Probabilities")
            st.pyplot(fig)


# ===================================================================
# 2. DNN — Wine Quality Regression
# ===================================================================
elif model_choice == "DNN — Wine Quality Regression":
    st.header("Wine Quality Prediction (DNN Regression)")
    st.write("Adjust wine properties to predict quality score (3-9).")

    model = load_model("dnn_regression.keras")
    scaler = load_artifact("scaler_wine.pkl")
    columns = load_artifact("wine_columns.pkl")

    col1, col2, col3 = st.columns(3)
    with col1:
        fixed_acid = st.slider("Fixed Acidity", 3.0, 16.0, 7.0, 0.1)
        volatile_acid = st.slider("Volatile Acidity", 0.0, 2.0, 0.3, 0.01)
        citric = st.slider("Citric Acid", 0.0, 1.5, 0.3, 0.01)
        sugar = st.slider("Residual Sugar", 0.0, 70.0, 5.0, 0.5)
    with col2:
        chlorides = st.slider("Chlorides", 0.0, 0.7, 0.05, 0.001)
        free_so2 = st.slider("Free SO2", 0.0, 300.0, 30.0, 1.0)
        total_so2 = st.slider("Total SO2", 0.0, 450.0, 100.0, 1.0)
        density = st.slider("Density", 0.98, 1.05, 0.995, 0.0001)
    with col3:
        ph = st.slider("pH", 2.5, 4.5, 3.2, 0.01)
        sulphates = st.slider("Sulphates", 0.2, 2.0, 0.5, 0.01)
        alcohol = st.slider("Alcohol", 8.0, 15.0, 10.5, 0.1)
        wine_type = st.selectbox("Wine Type", [0, 1], format_func=lambda x: "Red" if x == 0 else "White")

    if st.button("Predict Quality", key="wine"):
        features = np.array([[fixed_acid, volatile_acid, citric, sugar, chlorides,
                              free_so2, total_so2, density, ph, sulphates, alcohol, wine_type]])
        features_scaled = scaler.transform(features)
        pred = model.predict(features_scaled, verbose=0)[0][0]
        pred_clipped = np.clip(pred, 3, 9)

        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Predicted Quality", f"{pred_clipped:.2f}")
        with col_b:
            fig, ax = plt.subplots(figsize=(5, 3))
            ax.barh(["Quality"], [pred_clipped], color="#3498db")
            ax.set_xlim(0, 10)
            ax.axvline(x=pred_clipped, color="red", linestyle="--")
            ax.set_title(f"Predicted: {pred_clipped:.2f} / 10")
            st.pyplot(fig)


# ===================================================================
# 3. CNN — Fashion-MNIST
# ===================================================================
elif model_choice == "CNN — Fashion-MNIST Classification":
    st.header("Fashion-MNIST Image Classification (CNN)")

    class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                   'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

    model = load_model("cnn_fashion.keras")

    tab1, tab2 = st.tabs(["Test Samples", "Draw / Upload"])

    with tab1:
        st.write("Classify random samples from the test set.")
        samples_path = os.path.join(DATA, "fashion_mnist_samples.npz")
        if os.path.exists(samples_path):
            data = np.load(samples_path)
            images, labels = data["images"], data["labels"]

            n = st.slider("Number of samples", 1, 20, 8)
            if st.button("Classify Random Samples", key="cnn_samples"):
                idxs = np.random.choice(len(images), n, replace=False)
                cols = st.columns(min(n, 4))
                for i, idx in enumerate(idxs):
                    img = images[idx]
                    img_input = img.astype("float32") / 255.0
                    img_input = img_input.reshape(1, 28, 28, 1)
                    pred = model.predict(img_input, verbose=0)
                    pred_class = class_names[pred.argmax()]
                    true_class = class_names[labels[idx]]
                    confidence = pred.max() * 100

                    with cols[i % len(cols)]:
                        fig, ax = plt.subplots(figsize=(2, 2))
                        ax.imshow(img, cmap="gray")
                        color = "green" if pred_class == true_class else "red"
                        ax.set_title(f"P: {pred_class}\nT: {true_class}", color=color, fontsize=8)
                        ax.axis("off")
                        st.pyplot(fig)
                        st.caption(f"Confidence: {confidence:.1f}%")
        else:
            st.warning("Run the notebook first to generate test samples.")

    with tab2:
        st.write("Upload a 28x28 grayscale image (PNG/JPG).")
        uploaded = st.file_uploader("Upload image", type=["png", "jpg", "jpeg"])
        if uploaded is not None:
            from PIL import Image
            img = Image.open(uploaded).convert("L").resize((28, 28))
            img_array = np.array(img).astype("float32") / 255.0
            img_input = img_array.reshape(1, 28, 28, 1)
            pred = model.predict(img_input, verbose=0)

            col_a, col_b = st.columns(2)
            with col_a:
                st.image(img, caption="Uploaded Image", width=150)
            with col_b:
                pred_class = class_names[pred.argmax()]
                st.metric("Prediction", pred_class)
                st.metric("Confidence", f"{pred.max() * 100:.1f}%")

                fig, ax = plt.subplots(figsize=(5, 3))
                ax.barh(class_names, pred[0])
                ax.set_xlabel("Probability")
                ax.set_title("Class Probabilities")
                st.pyplot(fig)


# ===================================================================
# 4. RNN — Temperature Forecasting
# ===================================================================
elif model_choice == "RNN — Temperature Forecasting":
    st.header("Temperature Forecasting (LSTM)")

    model = load_model("rnn_forecast.keras")
    scaler = load_artifact("scaler_temp.pkl")
    SEQ_LEN = load_artifact("seq_len.pkl")

    df_weather = pd.read_csv(os.path.join(DATA, "weather.csv"))
    df_weather["Formatted Date"] = pd.to_datetime(df_weather["Formatted Date"], utc=True)
    df_weather = df_weather.sort_values("Formatted Date").reset_index(drop=True)
    df_sub = df_weather.iloc[::6].reset_index(drop=True)
    temp = df_sub["Temperature (C)"].values

    temp_scaled = scaler.transform(temp.reshape(-1, 1)).flatten()

    st.write(f"Using the last **{SEQ_LEN}** temperature readings (6h intervals) to forecast the next value.")

    start_idx = st.slider(
        "Select starting point in the dataset",
        SEQ_LEN, len(temp) - 50, len(temp) - 100
    )

    n_steps = st.slider("Forecast horizon (steps ahead)", 1, 50, 20)

    if st.button("Generate Forecast", key="rnn"):
        input_seq = temp_scaled[start_idx - SEQ_LEN: start_idx].copy()
        predictions = []

        for _ in range(n_steps):
            x_input = input_seq[-SEQ_LEN:].reshape(1, SEQ_LEN, 1)
            pred = model.predict(x_input, verbose=0)[0, 0]
            predictions.append(pred)
            input_seq = np.append(input_seq, pred)

        pred_real = scaler.inverse_transform(np.array(predictions).reshape(-1, 1)).flatten()
        actual_real = temp[start_idx: start_idx + n_steps]

        fig, ax = plt.subplots(figsize=(12, 5))

        context = temp[start_idx - SEQ_LEN: start_idx]
        ax.plot(range(SEQ_LEN), context, label="Context (input)", color="gray", alpha=0.6)
        if len(actual_real) > 0:
            ax.plot(range(SEQ_LEN, SEQ_LEN + len(actual_real)), actual_real,
                    label="Actual", color="blue", linewidth=2)
        ax.plot(range(SEQ_LEN, SEQ_LEN + len(pred_real)), pred_real,
                label="Forecast", color="red", linewidth=2, linestyle="--")
        ax.axvline(x=SEQ_LEN, color="black", linestyle=":", alpha=0.5)
        ax.set_xlabel("Time Step (6h intervals)")
        ax.set_ylabel("Temperature (°C)")
        ax.set_title("LSTM Temperature Forecast")
        ax.legend()
        st.pyplot(fig)

        if len(actual_real) >= len(pred_real):
            from sklearn.metrics import mean_absolute_error, mean_squared_error
            mae = mean_absolute_error(actual_real[:len(pred_real)], pred_real)
            rmse = np.sqrt(mean_squared_error(actual_real[:len(pred_real)], pred_real))
            st.metric("MAE", f"{mae:.2f} °C")
            st.metric("RMSE", f"{rmse:.2f} °C")


# ===================================================================
# 5. Autoencoder — Anomaly Detection
# ===================================================================
elif model_choice == "Autoencoder — Anomaly Detection":
    st.header("Anomaly Detection — COVID Blood Tests (Autoencoder)")

    model = load_model("autoencoder.keras")
    scaler = load_artifact("scaler_covid.pkl")
    threshold = load_artifact("ae_threshold.pkl")
    columns = load_artifact("covid_columns.pkl")

    st.write(f"Detection threshold (95th percentile): **{threshold:.4f}**")
    st.write("The autoencoder was trained on normal (negative) blood test samples. "
             "High reconstruction error indicates a potential anomaly.")

    tab1, tab2 = st.tabs(["Test from Dataset", "Manual Input"])

    with tab1:
        df_covid = pd.read_csv(os.path.join(DATA, "covid_tests.csv"))
        n_samples = st.slider("Number of random samples", 5, 50, 15)

        if st.button("Analyze Samples", key="ae_samples"):
            sample_df = df_covid.sample(n_samples, random_state=np.random.randint(10000))
            labels = sample_df["SARSCov"].values
            features = sample_df.drop("SARSCov", axis=1)
            features = features.select_dtypes(include=[np.number])
            features = features.fillna(features.median())
            features_scaled = scaler.transform(features.values)

            recon = model.predict(features_scaled, verbose=0)
            mse = np.mean((features_scaled - recon) ** 2, axis=1)
            preds = (mse > threshold).astype(int)

            fig, ax = plt.subplots(figsize=(10, 5))
            colors = ["#e74c3c" if m > threshold else "#2ecc71" for m in mse]
            bars = ax.bar(range(len(mse)), mse, color=colors)
            ax.axhline(y=threshold, color="black", linestyle="--", label=f"Threshold = {threshold:.3f}")
            ax.set_xlabel("Sample")
            ax.set_ylabel("Reconstruction Error (MSE)")
            ax.set_title("Anomaly Detection Results")
            ax.legend()
            st.pyplot(fig)

            results_df = pd.DataFrame({
                "Sample": range(len(mse)),
                "Actual": ["Positive" if l == 1 else "Negative" for l in labels],
                "Predicted": ["Anomaly" if p == 1 else "Normal" for p in preds],
                "Recon Error": mse.round(4),
            })
            st.dataframe(results_df, use_container_width=True)

    with tab2:
        st.write("Enter blood test values (simplified — first 6 features):")
        display_cols = columns[:6]
        vals = []
        cols_ui = st.columns(3)
        for i, col in enumerate(display_cols):
            with cols_ui[i % 3]:
                v = st.number_input(col, value=0.0, key=f"ae_{col}")
                vals.append(v)

        if st.button("Detect Anomaly", key="ae_manual"):
            full_input = np.zeros((1, len(columns)))
            for i, v in enumerate(vals):
                full_input[0, i] = v
            full_scaled = scaler.transform(full_input)
            recon = model.predict(full_scaled, verbose=0)
            mse_val = np.mean((full_scaled - recon) ** 2)

            is_anomaly = mse_val > threshold
            st.metric("Reconstruction Error", f"{mse_val:.4f}")
            st.metric("Threshold", f"{threshold:.4f}")
            if is_anomaly:
                st.error("ANOMALY DETECTED — Reconstruction error exceeds threshold.")
            else:
                st.success("NORMAL — Reconstruction error is within expected range.")


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.markdown("**Deep Learning Project**")
st.sidebar.markdown("Models: DNN · CNN · RNN · Autoencoder")
st.sidebar.caption("Run the notebook first to train and save models.")
