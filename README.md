# YouTube-Ad-Revenue-Prediction
 This project builds a Machine Learning Regression model to estimate YouTube ad revenue based on video performance and contextual features. It also includes an interactive Streamlit web application for real-time predictions and visualization.

## 🚀 Project Overview

As video creators and media companies increasingly rely on platforms like YouTube for income, predicting potential ad revenue is crucial for content strategy and business planning.

This project builds a **Machine Learning Regression model** to estimate YouTube ad revenue based on video performance and contextual features. It also includes an **interactive Streamlit web application** for real-time predictions and visualization.

---

## 🎯 Objectives

* Predict ad revenue using video performance metrics
* Identify key factors influencing revenue
* Build an interactive dashboard for user input and insights

---

## 🧠 Features Used

* Views
* Likes
* Comments
* Engagement Rate (engineered feature)
* Category
* Device Type
* Country
* 'year'
* 'month'
* 'day'
* 'engagement_rate'
* 'likes_per_view'
* 'comments_per_view'
* 'watch_time_per_view'
* 'views_per_subscriber'
* 'watch_time_per_minute

---

## 🧹 Data Preprocessing

* Handled missing values
* Removed irrelevant columns
* Feature engineering (engagement rate)
* Label encoding for categorical variables
* Data normalization and cleaning

---

## 🤖 Model Building

* Algorithm: **Linear Regression**
* Train-Test Split: 80/20
* Model trained using Scikit-learn

---

## 📊 Model Evaluation

* **R² Score**
  Measures how well the model explains variance in revenue

* **Root Mean Squared Error (RMSE)**
  Measures prediction error magnitude

* **Mean Absolute Error (MAE)**
  Measures average absolute prediction error

---

## 📈 Key Insights

* Higher **views** significantly increase revenue
* Strong **engagement rate** boosts ad performance
* Certain **categories** perform better than others
* Audience interaction plays a critical role in monetization

---

## 🌐 Streamlit App

An interactive dashboard that allows users to:

* Input video features
* Get real-time revenue predictions
* View engagement metrics and visualizations
* Receive insights and recommendations

---

## 🛠️ Tech Stack

* Python
* Pandas, NumPy
* Scikit-learn
* Matplotlib
* Streamlit
* Joblib

---

## ▶️ How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit app

```bash
streamlit run new2.py
```

---

## 📁 Project Structure

```
├── new2.py
├── model/
│   ├── ad_revenue_model.pkl
│   └── model_columns(1).pkl
├── data/
│   └── youtube_ad_revenue_dataset.csv
├── notebooks/
│   └── content_moniterizing.ipynb
├── $PROFILE.txt
└── README.md
└── encoders.pkl
└── scaler.pkl
```

---

## 📌 Future Improvements

* Use advanced models (Random Forest, XGBoost)
* Add SHAP for model explainability
* Deploy app online (Streamlit Cloud)
* Add batch prediction via file upload

---

## 🧾 Evaluation Criteria

* **R² Score**
* **Root Mean Squared Error (RMSE)**
* **Mean Absolute Error (MAE)**
* **Code Quality & Documentation**
* **Insightfulness of Analysis and EDA**
* **Streamlit App Functionality and Usability**

---

## 🙌 Conclusion

This project demonstrates an end-to-end Machine Learning workflow—from data preprocessing and model building to deployment using an interactive dashboard—providing valuable insights into factors driving YouTube ad revenue.

---
