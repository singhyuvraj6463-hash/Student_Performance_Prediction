import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# LOAD DATA


df = pd.read_csv("cleaned_student_data.csv")

# Drop unnecessary columns
df = df.drop(columns=[
    "student_id",
    "final_score",
    "performance_category"
])

# FEATURES & TARGET

X = df.drop("passed", axis=1)
y = df["passed"]


# COLUMN TYPES


categorical_features = [
    "gender",
    "grade_level",
    "uses_ai",
    "ai_tools_used",
    "ai_usage_purpose"
]

numeric_features = [
    col for col in X.columns
    if col not in categorical_features
]


# PREPROCESSING


numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])


# MODEL


model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ))
])


# TRAIN TEST SPLIT


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# TRAIN


model.fit(X_train, y_train)


# PREDICT


y_pred = model.predict(X_test)


# RESULTS


print("=" * 50)
print("Random Forest Results")
print("=" * 50)

print(f"\nAccuracy : {accuracy_score(y_test, y_pred):.4f}")

print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report")
print(classification_report(y_test, y_pred))


# SAVE MODEL


joblib.dump(model, "model.pkl")

print("\n✅ Model saved successfully as model.pkl")