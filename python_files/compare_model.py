import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

# 1. LOAD DATA
df = pd.read_csv("cleaned_student_data.csv")


# 2. DROP UNNECESSARY COLUMNS

df = df.drop(columns=[
    "student_id",
    "final_score",
    "performance_category"
])


# 3. FEATURES & TARGET

X = df.drop("passed", axis=1)
y = df["passed"]


# 4. ONE HOT ENCODING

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


# 5. TRAIN-TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# 6. FEATURE SCALING (FIX FOR WARNING)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# 7. MODELS

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000,class_weight='balanced'),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5)
}


# 8. TRAIN + EVALUATE

results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    results.append([name, accuracy])


# 9. RESULTS TABLE

results_df = pd.DataFrame(results, columns=["Model", "Accuracy"])

print("\nModel Comparison:")
print(results_df)


# 10. BEST MODEL

best = results_df.loc[results_df["Accuracy"].idxmax()]

print("\nBest Model:")
print(best)

from sklearn.metrics import classification_report, confusion_matrix

best_model_name = best["Model"]
best_model = models[best_model_name]
y_pred = best_model.predict(X_test)

print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

import joblib

joblib.dump(best_model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(X.columns.tolist(), "columns.pkl")