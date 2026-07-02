import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset
df = pd.read_csv("cleaned_student_data.csv")

# Remove unnecessary columns
df = df.drop(columns=[
    "student_id",
    "final_score",
    "performance_category"
])

# Features and Target
X = df.drop("passed", axis=1)
y = df["passed"]

# Encoding
X = pd.get_dummies(
    X,
    columns=[
        "gender",
        "grade_level",
        "uses_ai",
        "ai_tools_used",
        "ai_usage_purpose"
    ],
    drop_first=True
)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Decision Tree Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Confusion Matrix
print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))

# Classification Report
print("\nClassification Report")
print(classification_report(y_test, y_pred))