import streamlit as st
import pandas as pd
import joblib

# ==========================
# LOAD MODEL
# ==========================
model = joblib.load("model.pkl")

# ==========================
# PAGE CONFIG
# ==========================
st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Student Performance Prediction System")
st.write("Enter the student details and click **Predict**.")

# ==========================
# INPUT FORM
# ==========================

col1, col2 = st.columns(2)

with col1:

    age = st.number_input("Age", 15, 30, 18)

    gender = st.selectbox(
        "Gender",
        [
            "Male",
            "Female",
            "Other"
        ]
    )

    grade_level = st.selectbox(
        "Grade Level",
        [
            "10th",
            "11th",
            "12th",
            "1st Year",
            "2nd Year",
            "3rd Year"
        ]
    )

    study_hours_per_day = st.slider(
        "Study Hours Per Day",
        0.0,
        12.0,
        3.0
    )

    uses_ai = st.selectbox(
        "Uses AI",
        [1, 0]
    )

    ai_usage_time_minutes = st.slider(
        "AI Usage Time (Minutes)",
        0,
        300,
        60
    )

    ai_tools_used = st.selectbox(
        "AI Tool Used",
        [
            "",
            "ChatGPT",
            "Gemini",
            "Claude",
            "Copilot",
            "ChatGPT+Gemini"
        ]
    )

    ai_usage_purpose = st.selectbox(
        "AI Usage Purpose",
        [
            "",
            "Homework",
            "Coding",
            "Notes",
            "Exam Prep",
            "Doubt Solving"
        ]
    )

    ai_dependency_score = st.slider(
        "AI Dependency Score",
        0,
        10,
        5
    )

    ai_generated_content_percentage = st.slider(
        "AI Generated Content (%)",
        0,
        100,
        20
    )

with col2:

    ai_prompts_per_week = st.slider(
        "AI Prompts Per Week",
        0,
        200,
        20
    )

    ai_ethics_score = st.slider(
        "AI Ethics Score",
        0,
        100,
        70
    )

    last_exam_score = st.slider(
        "Last Exam Score",
        0,
        100,
        70
    )

    assignment_scores_avg = st.slider(
        "Assignment Average",
        0,
        100,
        70
    )

    attendance_percentage = st.slider(
        "Attendance Percentage",
        0,
        100,
        90
    )

    concept_understanding_score = st.slider(
        "Concept Understanding",
        0,
        100,
        70
    )

    study_consistency_index = st.slider(
        "Study Consistency",
        0,
        100,
        70
    )

    improvement_rate = st.slider(
        "Improvement Rate",
        -20,
        20,
        5
    )

    sleep_hours = st.slider(
        "Sleep Hours",
        0.0,
        12.0,
        7.0
    )

    social_media_hours = st.slider(
        "Social Media Hours",
        0.0,
        12.0,
        2.0
    )

    tutoring_hours = st.slider(
        "Tutoring Hours",
        0.0,
        10.0,
        1.0
    )

    class_participation_score = st.slider(
        "Class Participation",
        0,
        100,
        70
    )

# ==========================
# PREDICTION
# ==========================

if st.button("🚀 Predict Performance"):

    input_df = pd.DataFrame({
        "age": [age],
        "gender": [gender],
        "grade_level": [grade_level],
        "study_hours_per_day": [study_hours_per_day],
        "uses_ai": [uses_ai],
        "ai_usage_time_minutes": [ai_usage_time_minutes],
        "ai_tools_used": [ai_tools_used],
        "ai_usage_purpose": [ai_usage_purpose],
        "ai_dependency_score": [ai_dependency_score],
        "ai_generated_content_percentage": [ai_generated_content_percentage],
        "ai_prompts_per_week": [ai_prompts_per_week],
        "ai_ethics_score": [ai_ethics_score],
        "last_exam_score": [last_exam_score],
        "assignment_scores_avg": [assignment_scores_avg],
        "attendance_percentage": [attendance_percentage],
        "concept_understanding_score": [concept_understanding_score],
        "study_consistency_index": [study_consistency_index],
        "improvement_rate": [improvement_rate],
        "sleep_hours": [sleep_hours],
        "social_media_hours": [social_media_hours],
        "tutoring_hours": [tutoring_hours],
        "class_participation_score": [class_participation_score]
    })

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0]

    st.divider()

    if prediction == 1:
        st.success("🎉 Prediction: PASS")
        st.metric("Confidence", f"{probability[1]*100:.2f}%")
        st.progress(float(probability[1]))
        st.balloons()
    else:
        st.error("❌ Prediction: FAIL")
        st.metric("Confidence", f"{probability[0]*100:.2f}%")
        st.progress(float(probability[0]))

    st.subheader("Input Summary")
    st.dataframe(input_df)

st.divider()
st.caption("Developed using Random Forest & Streamlit")