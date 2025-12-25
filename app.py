import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Conv1D, MaxPooling1D
from tensorflow.keras.callbacks import EarlyStopping

# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="Weather Forecast AI",
    page_icon="🌤️",
    layout="wide"
)

# =====================================================
# CUSTOM CSS (WEB3 / HERO STYLE)
# =====================================================
st.markdown("""
<style>
@keyframes fadeIn {
    from {opacity: 0; transform: translateY(20px);}
    to {opacity: 1; transform: translateY(0);}
}

.hero {
    padding: 3rem;
    border-radius: 25px;
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
    color: white;
    animation: fadeIn 1.2s ease-out;
    box-shadow: 0px 0px 40px rgba(0,255,255,0.2);
}

.hero h1 {
    font-size: 3rem;
    font-weight: 800;
}

.hero p {
    font-size: 1.1rem;
    opacity: 0.9;
}

.card {
    background: #111827;
    padding: 1.5rem;
    border-radius: 18px;
    box-shadow: 0px 0px 20px rgba(0,255,255,0.1);
    animation: fadeIn 0.8s ease-out;
}

.metric-card {
    background: linear-gradient(135deg, #1f2933, #020617);
    padding: 1.5rem;
    border-radius: 18px;
    text-align: center;
    color: #22d3ee;
    font-size: 1.6rem;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# HERO SECTION
# =====================================================
st.markdown("""
<div class="hero">
    <h1>🌤️ Weather Forecast AI</h1>
    <p>
        Deep Learning-based weather forecasting using 
        <b>LSTM</b> and <b>CNN-LSTM</b> models.
        <br>
        Predict the next <b>7 & 14 days</b> temperature trends with AI.
    </p>
</div>
""", unsafe_allow_html=True)

st.write("")
st.write("")

# =====================================================
# FUNCTIONS
# =====================================================
def create_sequence(data, time_step=30):
    X, y = [], []
    for i in range(len(data) - time_step):
        X.append(data[i:i+time_step])
        y.append(data[i+time_step, 0])
    return np.array(X), np.array(y)

def inverse_tavg(pred, scaler, n_features):
    dummy = np.zeros((len(pred), n_features))
    dummy[:, 0] = pred
    return scaler.inverse_transform(dummy)[:, 0]

def predict_future(model, last_seq, n_days):
    future = []
    seq = last_seq.copy()

    for _ in range(n_days):
        pred = model.predict(seq.reshape(1, *seq.shape), verbose=0)
        future.append(pred[0, 0])

        # geser window
        seq = np.roll(seq, -1, axis=0)
        seq[-1, 0] = pred[0, 0]  # ✅ FIX UTAMA

    return np.array(future)

# =====================================================
# STEP 1: UPLOAD DATA
# =====================================================
st.markdown("## 📂 Step 1: Upload Weather Dataset")

uploaded_file = st.file_uploader(
    "Upload a CSV file containing weather data",
    type=["csv"]
)

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("🔍 Dataset Preview")
    st.dataframe(df.head())
    st.markdown("</div>", unsafe_allow_html=True)

    # =====================================================
    # PREPROCESSING
    # =====================================================
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')

    df = df[['date', 'tavg', 'tmin', 'tmax', 'wspd', 'pres']]
    df = df.dropna()

    df['month'] = df['date'].dt.month
    df['dayofyear'] = df['date'].dt.dayofyear

    df[['tavg', 'tmin', 'tmax']] = df[['tavg', 'tmin', 'tmax']].rolling(7).mean()
    df = df.dropna()

    features = ['tavg', 'tmin', 'tmax', 'wspd', 'pres', 'month', 'dayofyear']

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df[features])

    time_step = 30
    X, y = create_sequence(scaled, time_step)

    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # =====================================================
    # STEP 2: TRAIN MODEL
    # =====================================================
    st.markdown("## 🚀 Step 2: Train Deep Learning Models")

    if st.button("🔥 Start Training"):
        with st.spinner("Training LSTM and CNN-LSTM models..."):

            # -------------------------------
            # LSTM
            # -------------------------------
            lstm = Sequential([
                LSTM(128, return_sequences=True, input_shape=(time_step, X.shape[2])),
                LSTM(64),
                Dense(1)
            ])
            lstm.compile(optimizer='adam', loss='mse')

            lstm.fit(
                X_train, y_train,
                epochs=100,
                batch_size=32,
                validation_data=(X_test, y_test),
                callbacks=[EarlyStopping(patience=15, restore_best_weights=True)],
                verbose=0
            )

            # -------------------------------
            # CNN-LSTM
            # -------------------------------
            cnn_lstm = Sequential([
                Conv1D(64, 3, activation='relu', input_shape=(time_step, X.shape[2])),
                MaxPooling1D(2),
                LSTM(64),
                Dense(1)
            ])
            cnn_lstm.compile(optimizer='adam', loss='mse')

            cnn_lstm.fit(
                X_train, y_train,
                epochs=100,
                batch_size=32,
                validation_data=(X_test, y_test),
                callbacks=[EarlyStopping(patience=15, restore_best_weights=True)],
                verbose=0
            )

        st.success("✅ Training completed successfully!")

        # =====================================================
        # EVALUATION
        # =====================================================
        y_pred_lstm = lstm.predict(X_test, verbose=0)
        y_pred_cnn = cnn_lstm.predict(X_test, verbose=0)

        y_test_real = inverse_tavg(y_test, scaler, len(features))
        y_pred_lstm_real = inverse_tavg(y_pred_lstm.flatten(), scaler, len(features))
        y_pred_cnn_real = inverse_tavg(y_pred_cnn.flatten(), scaler, len(features))

        rmse_lstm = np.sqrt(mean_squared_error(y_test_real, y_pred_lstm_real))
        rmse_cnn = np.sqrt(mean_squared_error(y_test_real, y_pred_cnn_real))

        st.markdown("## 📊 Model Performance")

        c1, c2 = st.columns(2)
        c1.markdown(f"<div class='metric-card'>LSTM RMSE<br>{rmse_lstm:.3f}</div>", unsafe_allow_html=True)
        c2.markdown(f"<div class='metric-card'>CNN-LSTM RMSE<br>{rmse_cnn:.3f}</div>", unsafe_allow_html=True)

        # =====================================================
        # TEST PLOT
        # =====================================================
        st.markdown("## 📈 Prediction vs Actual (Test Set)")
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(y_test_real, label="Actual")
        ax.plot(y_pred_lstm_real, label="LSTM")
        ax.plot(y_pred_cnn_real, label="CNN-LSTM")
        ax.legend()
        st.pyplot(fig)

        # =====================================================
        # FUTURE FORECAST
        # =====================================================
        last_seq = X[-1]

        pred7 = inverse_tavg(predict_future(lstm, last_seq, 7), scaler, len(features))
        pred14 = inverse_tavg(predict_future(lstm, last_seq, 14), scaler, len(features))

        st.markdown("## 🔮 Future Forecast")

        st.subheader("Next 7 Days Forecast (LSTM)")
        st.line_chart(pred7)

        st.subheader("Next 14 Days Forecast (LSTM)")
        st.line_chart(pred14)
