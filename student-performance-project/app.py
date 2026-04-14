import streamlit as st
import pickle
import pandas as pd
import matplotlib.pyplot as plt

# Load model
model = pickle.load(open("model.pkl", "rb"))

# Load data (for graphs)
df = pd.read_csv("data.csv")

# Page config
st.set_page_config(page_title="Student Predictor", layout="wide")

# Title
st.markdown("<h1 style='text-align: center; color: #4CAF50;'>🎓 Student Performance Predictor</h1>", unsafe_allow_html=True)

st.write("### Enter student details 👇")

# Layout (columns)
col1, col2, col3 = st.columns(3)

with col1:
    study_hours = st.slider("📚 Study Hours", 0, 10, 5)

with col2:
    attendance = st.slider("🏫 Attendance (%)", 0, 100, 75)

with col3:
    previous_score = st.slider("📊 Previous Score", 0, 100, 60)

# Predict button
if st.button("🚀 Predict Performance"):
    result = model.predict([[study_hours, attendance, previous_score]])
    
    st.success(f"🎯 Predicted Score: {result[0]:.2f}")

    # Progress bar
    st.progress(int(result[0]))

# ---------------- GRAPH SECTION ----------------

st.write("---")
st.write("## 📊 Data Insights")

col4, col5 = st.columns(2)

# Graph 1: Study hours vs score
with col4:
    st.write("### Study Hours vs Score")
    fig1 = plt.figure()
    plt.scatter(df['study_hours'], df['final_score'])
    plt.xlabel("Study Hours")
    plt.ylabel("Score")
    plt.title("Study vs Score")
    st.pyplot(fig1)

# Graph 2: Attendance vs score
with col5:
    st.write("### Attendance vs Score")
    fig2 = plt.figure()
    plt.scatter(df['attendance'], df['final_score'])
    plt.xlabel("Attendance")
    plt.ylabel("Score")
    plt.title("Attendance vs Score")
    st.pyplot(fig2)

# ---------------- EXTRA ----------------

st.write("---")
st.info("💡 Tip: Higher study hours and attendance usually lead to better performance.")