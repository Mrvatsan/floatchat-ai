# floatchat_prototype.py
import streamlit as st
import pandas as pd
import sqlite3
import plotly.express as px
from sklearn.ensemble import RandomForestClassifier
import numpy as np

# --------------------------
# 1. Page Setup & Styling
# --------------------------
st.set_page_config(page_title="FloatChat Prototype", layout="wide")
st.markdown("""
<style>
.stApp { background: linear-gradient(120deg, #001f3f, #003366); color: white; }
.big-title { font-size: 36px !important; font-weight: bold; color: #00cfff; text-align: center; }
.subtitle { font-size: 18px !important; text-align: center; color: #cccccc; }
</style>""", unsafe_allow_html=True)

# --------------------------
# 2. Hero Section
# --------------------------
st.markdown('<p class="big-title">🌊 FloatChat - ARGO Data Conversational Demo</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Ask me about ocean profiles: temperature, salinity, or full profiles 📊</p>', unsafe_allow_html=True)

# --------------------------
# 3. Sidebar Information
# --------------------------
st.sidebar.title("ℹ About FloatChat")
st.sidebar.write("""
FloatChat is a *chatbot* that lets you explore ARGO float datasets.

*Available Data:*
- 🌡 Temperature
- 🌊 Salinity
- 📍 Coordinates (Lat, Lon)
- 📅 Date & Depth

*How to use:*
Type queries like:
- "Show me salinity data"
- "What about temperature?"
- "List all profiles"
""")

# --------------------------
# 4. Mock Database
# --------------------------
conn = sqlite3.connect(":memory:")
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE argo_profiles (
    id INTEGER PRIMARY KEY,
    latitude REAL,
    longitude REAL,
    date TEXT,
    depth REAL,
    temperature REAL,
    salinity REAL
)
""")

sample_data = [
    (1, -5.0, 150.0, "2023-03-15", 100, 26.5, 35.1),
    (2, 0.0, 160.0, "2023-03-20", 200, 25.0, 34.8),
    (3, 10.0, 65.0, "2023-09-10", 150, 27.1, 35.4),
]
cursor.executemany("INSERT INTO argo_profiles VALUES (?, ?, ?, ?, ?, ?, ?)", sample_data)
conn.commit()

# --------------------------
# 5. Chatbot Section
# --------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display conversation
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User input
if prompt := st.chat_input("Ask about ARGO data..."):
    st.session_state.messages.append({"role": "user", "content": prompt})

    query = None
    if "salinity" in prompt.lower():
        query = "SELECT latitude, longitude, salinity FROM argo_profiles"
    elif "temperature" in prompt.lower():
        query = "SELECT latitude, longitude, temperature FROM argo_profiles"
    elif "profiles" in prompt.lower():
        query = "SELECT * FROM argo_profiles"

    if query:
        df = pd.read_sql(query, conn)
        response = f"Here are the ARGO results:\n\n{df.head()}"
        st.session_state.messages.append({"role": "assistant", "content": response})

        with st.chat_message("assistant"):
            st.markdown(response)

        # Visualization
        if "salinity" in prompt.lower():
            fig = px.scatter(df, x="longitude", y="latitude", size="salinity",
                             color="salinity", title="🌊 Salinity Profiles")
            st.plotly_chart(fig, use_container_width=True)
        elif "temperature" in prompt.lower():
            fig = px.scatter(df, x="longitude", y="latitude", size="temperature",
                             color="temperature", title="🌡 Temperature Profiles")
            st.plotly_chart(fig, use_container_width=True)
    else:
        response = "❌ Sorry, I couldn’t map your query. Try asking about *salinity, temperature, or profiles.*"
        st.session_state.messages.append({"role": "assistant", "content": response})
        with st.chat_message("assistant"):
            st.markdown(response)

# --------------------------
# 6. Cyclone Prediction Module
# --------------------------
# Prepare mock dataset for ML
data = pd.read_sql("SELECT temperature, salinity, depth FROM argo_profiles", conn)
data['cyclone_occurred'] = np.random.choice([0,1], size=len(data))  # Mock target

X = data[['temperature','salinity','depth']]
y = data['cyclone_occurred']

# Train Random Forest model
model = RandomForestClassifier(n_estimators=50, random_state=42)
model.fit(X, y)

# Predict cyclone probability on latest profile
latest_profile = X.iloc[-1:].values
prob = model.predict_proba(latest_profile)[0][1]  # Probability of cyclone

# Display probability
st.markdown(f"### 🌪 Cyclone Probability: {prob*100:.2f}%")
if prob > 0.7:
    st.warning("⚠ High probability of cyclone! Take precautions!")

# Chart: historical predicted probabilities
data['predicted_prob'] = model.predict_proba(X)[:,1]
fig = px.line(data, y='predicted_prob', title="Predicted Cyclone Probability Over Profiles")
st.plotly_chart(fig, use_container_width=True)

# --------------------------
# 7. Footer
# --------------------------
st.markdown("---")
st.markdown("💡 Prototype built for ARGO Data Demo (SIH Project)")
