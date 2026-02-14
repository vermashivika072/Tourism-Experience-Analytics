import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings("ignore")

# ==============================
# PAGE CONFIG
# ==============================
st.set_page_config(
    page_title="Tourism Experience Analytics",
    page_icon="🌍",
    layout="wide"
)

# ==============================
# STATIC DATA (HOTELS & PLACES)
# ==============================
HOTELS_DATA = {
    "Mumbai": ["Taj Mahal Palace", "The Oberoi", "ITC Grand Central"],
    "Delhi": ["Leela Palace", "Taj Palace", "Radisson Blu"],
    "Jaipur": ["Rambagh Palace", "ITC Rajputana", "Fairmont Jaipur"],
    "Bangalore": ["The Leela", "Taj West End", "ITC Gardenia"],
    "Chennai": ["ITC Grand Chola", "Taj Coromandel", "Leela Palace"],
    "Bhopal": ["Jehan Numa Palace", "Noor-Us-Sabah Palace"]
}

PLACES_DATA = {
    "Mumbai": ["Gateway of India", "Marine Drive", "Elephanta Caves"],
    "Delhi": ["India Gate", "Qutub Minar", "Red Fort"],
    "Jaipur": ["Hawa Mahal", "Amber Fort", "City Palace"],
    "Bangalore": ["Lalbagh", "Cubbon Park", "Bangalore Palace"],
    "Chennai": ["Marina Beach", "Kapaleeshwarar Temple"],
    "Bhopal": ["Upper Lake", "Van Vihar", "Taj-ul-Masajid"]
}

REAL_CITIES = list(HOTELS_DATA.keys())

# ==============================
# DATA GENERATION
# ==============================
@st.cache_data
def generate_data():
    np.random.seed(42)

    transactions = pd.DataFrame({
        "TransactionId": range(1, 12001),
        "UserId": np.random.randint(1, 501, 12000),
        "VisitYear": np.random.choice([2023, 2024, 2025], 12000),
        "VisitMonth": np.random.randint(1, 13, 12000),
        "VisitMode": np.random.choice(
            ["Family", "Friends", "Couples", "Business"], 12000
        ),
        "CityName": np.random.choice(REAL_CITIES, 12000),
        "Rating": np.clip(np.random.normal(4.1, 0.7, 12000), 1, 5)
    })

    return transactions

df = generate_data()

# ==============================
# ENCODING & SCALING
# ==============================
le_city = LabelEncoder()
le_mode = LabelEncoder()

df["City_enc"] = le_city.fit_transform(df["CityName"])
df["Mode_enc"] = le_mode.fit_transform(df["VisitMode"])

scaler = StandardScaler()
df[["VisitYear", "VisitMonth"]] = scaler.fit_transform(
    df[["VisitYear", "VisitMonth"]]
)

# ==============================
# MODEL TRAINING
# ==============================
X_reg = df[["UserId", "VisitYear", "VisitMonth", "City_enc", "Mode_enc"]]
y_reg = df["Rating"]

rf_reg = RandomForestRegressor(n_estimators=120, random_state=42)
rf_reg.fit(X_reg, y_reg)

X_clf = df[["UserId", "VisitYear", "VisitMonth", "City_enc", "Rating"]]
y_clf = df["Mode_enc"]

rf_clf = RandomForestClassifier(n_estimators=120, random_state=42)
rf_clf.fit(X_clf, y_clf)

# ==============================
# HEADER
# ==============================
st.markdown("""
# 🌍 **Tourism Experience Analytics**
### *Prediction • Classification • Recommendation System*
""")

# ==============================
# USER INPUT
# ==============================
st.markdown("## 🎯 Travel Planner")

c1, c2, c3, c4 = st.columns(4)

user_id = c1.number_input("User ID", 1, 500, 101)
city = c2.selectbox("City", REAL_CITIES)
year = c3.number_input("Year", 2023, 2026, 2024)
month = c4.number_input("Month", 1, 12, 6)

# ==============================
# PREDICTION
# ==============================
if st.button("🚀 Generate Travel Plan", use_container_width=True):
    city_enc = le_city.transform([city])[0]

    year_s = (year - df["VisitYear"].mean()) / df["VisitYear"].std()
    month_s = (month - df["VisitMonth"].mean()) / df["VisitMonth"].std()

    pred_rating = rf_reg.predict([[user_id, year_s, month_s, city_enc, 1]])[0]

    pred_mode_id = rf_clf.predict(
        [[user_id, year_s, month_s, city_enc, pred_rating]]
    )[0]
    pred_mode = le_mode.inverse_transform([pred_mode_id])[0]

    st.markdown("## ✅ Your Travel Insights")

    a, b = st.columns(2)
    a.metric("⭐ Expected Rating", f"{pred_rating:.2f}/5")
    b.metric("👥 Recommended Visit Mode", pred_mode)

    # ==============================
    # HOTELS
    # ==============================
    st.markdown("## 🏨 Recommended Hotels")
    for h in HOTELS_DATA.get(city, []):
        st.success(f"🏨 {h}")

    # ==============================
    # PLACES
    # ==============================
    st.markdown("## 📍 Places To Visit")
    for p in PLACES_DATA.get(city, []):
        st.info(f"📍 {p}")

# ==============================
# DASHBOARD (GRAPHS)
# ==============================
st.markdown("---")
st.markdown("## 📊 Analytics Dashboard")

c1, c2, c3 = st.columns(3)

with c1:
    st.subheader("Visit Mode Distribution")
    fig, ax = plt.subplots()
    df["VisitMode"].value_counts().plot(kind="bar", ax=ax)
    st.pyplot(fig)

with c2:
    st.subheader("Rating Distribution")
    fig, ax = plt.subplots()
    df["Rating"].hist(bins=20, ax=ax)
    st.pyplot(fig)

with c3:
    st.subheader("Avg Rating by City")
    fig, ax = plt.subplots()
    df.groupby("CityName")["Rating"].mean().plot(kind="barh", ax=ax)
    st.pyplot(fig)

# ==============================
# FOOTER
# ==============================
st.markdown("""
---
### ✅ Project Complete  
**Tech Stack:** Python • Pandas • ML • Streamlit  
**Modules:** Prediction • Classification • Recommendation
""")





