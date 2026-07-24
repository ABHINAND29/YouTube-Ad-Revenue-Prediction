from datetime import date

import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ----------------------------------------
# Load Model Files
# ----------------------------------------


def load_model():
    return joblib.load("revenue_model.pkl")

model = load_model()

encoders = joblib.load("encoders.pkl")
print(encoders["country"].classes_)
print(encoders["device"].classes_)
print(encoders["category"].classes_)        

scaler = joblib.load("scaler.pkl")

model_columns = joblib.load("model_columns (1).pkl")

st.set_page_config(
    page_title="YouTube Ad Revenue Prediction",
    page_icon="📈",
    layout="wide"
)

st.title("📈 YouTube Ad Revenue Prediction")

st.write(
    "Predict the estimated YouTube Ad Revenue based on video performance."
)

# ----------------------------------------
# Sidebar Inputs
# ----------------------------------------

st.sidebar.header("Video Metrics")

country = st.sidebar.selectbox(
    "Country",
    [
        "CA",
        "DE",
        "IN",
        "AS",
        "UK",
        "US"
    ]
)

# country_map = {
#     "AS": 0,
#     "CA": 1,
#     "DE": 2,
#     "IN": 3,
#     "UK": 4,
#     "US": 5
# }

# country = country_map[country]

device = st.sidebar.selectbox(
    "Device",
    [
        "TV",
        "Mobile",
        "Desktop",
        "Tablet"
    ]
)
# device_map = {
#     "TV": 0,
#     "Mobile": 1,
#     "Desktop": 2,
#     "Tablet": 3
# }

# device = device_map[device]

category = st.sidebar.selectbox(
    "Video Category",
    [
        "Education",
        "Music",
        "Tech",
        "Entertainment",
        "Gaming",
        "Lifestyle"
    ]
)


# category_map = {
#     "Education": 0,
#     "Music": 1,
#     "Tech": 2,
#     "Entertainment": 3,
#     "Gaming": 4,
#     "Lifestyle": 5
# }   

# category = category_map[category]

video_date = st.sidebar.date_input(
    "Video Upload Date",
    value=date.today()
)
views = st.sidebar.number_input(
    "Views",
    min_value=0,
    value=10000,
    step=100
)

likes = st.sidebar.number_input(
    "Likes",
    min_value=0,
    value=1000,
    step=10
)

comments = st.sidebar.number_input(
    "Comments",
    min_value=0,
    value=100,
    step=1
)

watch_time_minutes = st.sidebar.number_input(
    "Watch Time (Minutes)",
    min_value=0.0,
    value=25000.0,
    step=100.0
)

video_length_minutes = st.sidebar.number_input(
    "Video Length (Minutes)",
    min_value=0.1,
    value=10.0,
    step=0.5
)

subscribers = st.sidebar.number_input(
    "Subscribers",
    min_value=1,
    value=100000,
    step=1000
)

engagement_rate = st.sidebar.number_input(
    "Engagement Rate",
    min_value=0.0,
    max_value=1.0,
    value=0.15,
    step=0.01,
    format="%.4f"
)


# Save the text values before encoding
display_category = category
display_device = device
display_country = country


country = encoders["country"].transform([country])[0]
device = encoders["device"].transform([device])[0]
category = encoders["category"].transform([category])[0]


# ----------------------------------------
# Automatically Generate Engineered Features
# ----------------------------------------

likes_per_view = likes / (views + 1)

comments_per_view = comments / (views + 1)

watch_time_per_view = watch_time_minutes / (views + 1)

views_per_subscriber = views / (subscribers + 1)

watch_time_per_minute = watch_time_minutes / (video_length_minutes + 1)


day = video_date.day
month = video_date.month
year = video_date.year

# ----------------------------------------
# Create Input DataFrame
# ----------------------------------------

display_df = pd.DataFrame({
    "category": [category],
    "device": [device],
    "country": [country],
})

display_df["country"] = encoders["country"].inverse_transform(display_df["country"])
display_df["device"] = encoders["device"].inverse_transform(display_df["device"])
display_df["category"] = encoders["category"].inverse_transform(display_df["category"])



input_df = pd.DataFrame({


    "country": [country],

    "device": [device],

    "category": [category],


    "views": [views],

    "likes": [likes],

    "comments":[comments],

    "year":[year],

    "month":[month],

    "day":[day],


    "watch_time_minutes":[watch_time_minutes],

    "video_length_minutes":[video_length_minutes],

    "subscribers":[subscribers],

    "engagement_rate":[engagement_rate],

    "likes_per_view":[likes_per_view],

    "comments_per_view":[comments_per_view],

    "watch_time_per_view":[watch_time_per_view],

    "views_per_subscriber":[views_per_subscriber],

    "watch_time_per_minute":[watch_time_per_minute]



})


# ----------------------------------------
# Match Training Columns
# ----------------------------------------

input_df = input_df.reindex(columns=model_columns, fill_value=0)

# ----------------------------------------
# Scale Input
# ----------------------------------------

input_scaled = scaler.transform(input_df)

# ----------------------------------------
# Prediction
# ----------------------------------------

if st.button("Predict Revenue"):

    prediction = model.predict(input_scaled)[0]

    st.success(f"Estimated Revenue : ${prediction:.2f}")
    st.balloons()

    st.metric(
        label="Predicted Revenue (USD)",
        value=f"${prediction:.2f}"
    )

    st.metric(
        label="Predicted Revenue (INR)",
        value=f"₹{prediction*86:.2f}"
    )

    st.subheader("Input Summary")

    st.dataframe(input_df)

    st.subheader("Video Category Summary")

    st.dataframe(display_df)

    st.header("📂 Predict Revenue from CSV")

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Data")
    st.dataframe(df.head())

    # ==========================
    # Feature Engineering
    # ==========================

    df["likes_per_view"] = df["likes"] / (df["views"] + 1)

    df["comments_per_view"] = df["comments"] / (df["views"] + 1)

    df["watch_time_per_view"] = (
        df["watch_time_minutes"] /
        (df["views"] + 1)
    )

    df["views_per_subscriber"] = (
        df["views"] /
        (df["subscribers"] + 1)
    )

    df["watch_time_per_minute"] = (
        df["watch_time_minutes"] /
        (df["video_length_minutes"] + 1)
    )

    
    # ==========================
    # Select Training Columns
    # ==========================

    X = df.reindex(columns=model_columns, fill_value=0)

    # ==========================
    # Scale
    # ==========================

    X_scaled = scaler.transform(X)

    # ==========================
    # Predict
    # ==========================

    prediction = model.predict(X_scaled)

    df["Predicted_Revenue_USD"] = prediction

    st.success("Prediction Completed!")

    st.subheader("Prediction Results")

    st.dataframe(df)

    # ==========================
    # Download Results
    # ==========================

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇ Download Predictions",
        data=csv,
        file_name="predicted_revenue.csv",
        mime="text/csv"
    )