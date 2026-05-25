import streamlit as st
import pandas as pd
import joblib


# ---------------- PAGE CONFIG ---------------- #

st.set_page_config(
    page_title="SmartRide Bike Demand Prediction",
    page_icon="🚲",
    layout="centered"
)


# ---------------- SIDEBAR THEME ---------------- #

theme = st.sidebar.selectbox(
    "Choose Theme",
    ["Light", "Dark"]
)


# ---------------- DARK MODE ---------------- #

if theme == "Dark":

    st.markdown("""
    <style>

    .stApp {
        background-color: #0E1117;
        color: white;
    }

    /* SIDEBAR */

    section[data-testid="stSidebar"] {
        background-color: #161B22;
        border-right: 1px solid #30363D;
    }

    section[data-testid="stSidebar"] * {
        color: white !important;
    }

    /* SELECTBOX */

    div[data-baseweb="select"] > div {
        background-color: #1E2530 !important;
        color: white !important;
        border-radius: 10px;
        border: 1px solid #30363D;
    }

    div[data-baseweb="select"] span {
        color: white !important;
    }

    div[data-baseweb="select"] svg {
        fill: white !important;
    }

    /* BUTTON */

    .stButton > button {
        background: linear-gradient(
            90deg,
            #00C896,
            #00E6AA
        );

        color: white;
        font-size: 22px;
        font-weight: bold;

        border-radius: 12px;
        width: 100%;
        height: 3.2em;

        border: none;

        transition: 0.3s;
    }

    .stButton > button:hover {
        transform: scale(1.02);
        color: black;
    }

    /* SLIDER */

    .stSlider label {
        color: white !important;
    }

    /* PREDICTION BOX */

    .prediction-box {
        background-color: #161B22;
        padding: 30px;
        border-radius: 15px;
        text-align: center;
        margin-top: 25px;
        border: 1px solid #30363D;
    }

    .prediction-title {
        font-size: 26px;
        color: white;
    }

    .prediction-number {
        font-size: 60px;
        font-weight: bold;
        color: #00FFAA;
    }

    /* TITLE */

    .main-title {
        text-align: center;
        font-size: 55px;
        font-weight: bold;
        color: white;
    }

    /* SUBTITLE */

    .subtitle {
        text-align: center;
        font-size: 22px;
        color: #C9D1D9;
        margin-bottom: 30px;
    }

    </style>
    """, unsafe_allow_html=True)

else:

    # ---------------- LIGHT MODE ---------------- #

    st.markdown("""
    <style>

    .stApp {
        background-color: #FFFFFF;
        color: black;
    }

    /* SIDEBAR */

    section[data-testid="stSidebar"] {
        background-color: #F5F7FA;
        border-right: 1px solid #D0D7DE;
    }

    /* BUTTON */

    .stButton > button {

        background: linear-gradient(
            90deg,
            #0066CC,
            #0099FF
        );

        color: white;
        font-size: 22px;
        font-weight: bold;

        border-radius: 12px;
        width: 100%;
        height: 3.2em;

        border: none;

        transition: 0.3s;
    }

    .stButton > button:hover {
        transform: scale(1.02);
    }

    /* PREDICTION BOX */

    .prediction-box {
        background-color: #F5F7FA;
        padding: 30px;
        border-radius: 15px;
        text-align: center;
        margin-top: 25px;
        border: 1px solid #D0D7DE;
    }

    .prediction-title {
        font-size: 26px;
        color: black;
    }

    .prediction-number {
        font-size: 60px;
        font-weight: bold;
        color: #0066CC;
    }

    /* TITLE */

    .main-title {
        text-align: center;
        font-size: 55px;
        font-weight: bold;
        color: black;
    }

    /* SUBTITLE */

    .subtitle {
        text-align: center;
        font-size: 22px;
        color: #555;
        margin-bottom: 30px;
    }

    </style>
    """, unsafe_allow_html=True)


# ---------------- LOAD MODEL ---------------- #

model = joblib.load('models/random_forest_model.pkl')


# ---------------- TITLE ---------------- #

st.markdown(
    """
    <div class='main-title'>
        🚲 SmartRide Bike Demand Prediction
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class='subtitle'>
        Predict urban bike rental demand using Machine Learning
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()


# ---------------- SIDEBAR ---------------- #

st.sidebar.header("Input Features")


# HOUR

hour = st.sidebar.slider(
    "Hour of the Day",
    0,
    23,
    8
)


# TEMPERATURE

temperature_c = st.sidebar.slider(
    "Temperature (°C)",
    0,
    45,
    25
)

temperature = temperature_c / 45


# HUMIDITY

humidity_percent = st.sidebar.slider(
    "Humidity (%)",
    0,
    100,
    50
)

humidity = humidity_percent / 100


# WORKING DAY

workingday_option = st.sidebar.selectbox(
    "Working Day",
    ["No", "Yes"]
)

workingday = 1 if workingday_option == "Yes" else 0


# WEATHER

weather_option = st.sidebar.selectbox(
    "Weather Situation",
    [
        "Clear",
        "Mist",
        "Light Rain/Snow",
        "Heavy Rain/Snow"
    ]
)

weather_map = {
    "Clear": 1,
    "Mist": 2,
    "Light Rain/Snow": 3,
    "Heavy Rain/Snow": 4
}

weather = weather_map[weather_option]


# ---------------- INPUT DATA ---------------- #

input_data = pd.DataFrame({

    'season': [1],
    'yr': [1],
    'mnth': [1],
    'hr': [hour],
    'holiday': [0],
    'weekday': [1],
    'workingday': [workingday],
    'weathersit': [weather],
    'temp': [temperature],
    'atemp': [temperature],
    'hum': [humidity],
    'windspeed': [0.2],

    'is_rush_hour': [
        1 if hour in [7, 8, 9, 17, 18, 19]
        else 0
    ],

    'is_weekend': [
        0 if workingday == 1 else 1
    ],

    'time_of_day_Evening': [
        1 if 17 <= hour < 21 else 0
    ],

    'time_of_day_Morning': [
        1 if 5 <= hour < 12 else 0
    ],

    'time_of_day_Night': [
        1 if hour < 5 or hour >= 21 else 0
    ]
})




# ---------------- PREDICTION ---------------- #

if st.button("Predict Bike Demand 🚴"):

    prediction = int(model.predict(input_data)[0])

    st.markdown("## Predicted Bike Rentals")

    if theme == "Dark":

        st.markdown(
            f"""
            <h1 style='
                text-align:center;
                color:#00FFAA;
                font-size:70px;
            '>
                {prediction}
            </h1>
            """,
            unsafe_allow_html=True
        )

    else:

        st.markdown(
            f"""
            <h1 style='
                text-align:center;
                color:#0066CC;
                font-size:70px;
            '>
                {prediction}
            </h1>
            """,
            unsafe_allow_html=True
        )