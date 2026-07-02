# 🎓 Student Performance Prediction System

A Machine Learning project that predicts whether a student will **Pass** or **Fail** based on academic performance, study habits, attendance, and AI usage.

Built using **Python, Scikit-learn, Random Forest, Streamlit, and Pandas**.

---

## 📌 Project Overview

This project uses a Machine Learning model to predict student performance from various academic and behavioral features.

The application provides an interactive web interface where users can enter student information and instantly receive a prediction.

---

## 🚀 Features

- Data Cleaning & Preprocessing
- Exploratory Data Analysis (EDA)
- Machine Learning Model Comparison
- Random Forest Classifier
- Streamlit Web Application
- Pass/Fail Prediction
- Prediction Confidence Score
- User-Friendly Interface

---

## 📂 Dataset Features

The model uses the following features:

- Age
- Gender
- Grade Level
- Study Hours Per Day
- Uses AI
- AI Usage Time
- AI Tools Used
- AI Usage Purpose
- AI Dependency Score
- AI Generated Content Percentage
- AI Prompts Per Week
- AI Ethics Score
- Last Exam Score
- Assignment Average
- Attendance Percentage
- Concept Understanding Score
- Study Consistency Index
- Improvement Rate
- Sleep Hours
- Social Media Hours
- Tutoring Hours
- Class Participation Score

Target Variable:

- Passed (0 = Fail, 1 = Pass)

---

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib

---

## 🤖 Machine Learning Models Compared

| Model | Accuracy |
|--------|----------|
| Logistic Regression | 87.75% |
| Decision Tree | 89.50% |
| K-Nearest Neighbors | 89.00% |
| **Random Forest** | **92.81%** ✅ |

Random Forest was selected as the final model because it achieved the highest accuracy.

---

Student_Performance_Prediction
│
├── 📄 README.md
├── 📄 requirements.txt
├── 📄 app.py
├── 📄 train_model.py
├── 📄 model.pkl
├── 📄 cleaned_student_data.csv
├── 📄 ai_impact_student_performance_dataset.csv
│
├── 📁 python_files
│   ├── preprocessing.py
│   ├── eda.py
│   ├── compare_model.py
│   ├── random_forest.py
│   ├── decision_tree.py
│   ├── knn.py
│   └── analysis.py
│
└── 📁 screenshots
    ├── home.png
    ├── pass_prediction.png
    └── fail_prediction.png
```

---

## ▶️ Installation

Clone the repository

```bash
git clone https://github.com/yourusername/Student_Performance_Prediction.git
```

Go to project folder

```bash
cd Student_Performance_Prediction
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Train the Model

```bash
python train_model.py
```

This generates:

- model.pkl

---

## ▶️ Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

---

## 📊 Model Performance

Accuracy:

**92.81%**

Classification Report:

- High precision for PASS prediction
- Good overall accuracy
- Random Forest selected as the best performing model

---

## 💻 Screenshots

### Home Page

(Add Screenshot Here)

### Prediction Result

(Add Screenshot Here)

---

## 🔮 Future Improvements

- Feature Importance Visualization
- SHAP Explainability
- Model Hyperparameter Tuning
- Dark Theme UI
- Deployment on Streamlit Cloud
- Student Performance Dashboard
- PDF Report Generation

---

## 📚 Learning Outcomes

Through this project I learned:

- Data Cleaning
- Feature Engineering
- Machine Learning
- Model Evaluation
- Pipeline Creation
- Streamlit Development
- Model Deployment
- GitHub Project Management

---

## 👨‍💻 Author

**Yuvraj Singh**

Machine Learning & Data Analytics Enthusiast

---

## ⭐ If you like this project

Please consider giving it a ⭐ on GitHub.
