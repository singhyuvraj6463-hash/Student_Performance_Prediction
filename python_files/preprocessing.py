import pandas as pd

# Load the cleaned dataset
df = pd.read_csv("cleaned_student_data.csv")

# Remove unnecessary columns
df = df.drop(columns=[
    "student_id",
    "final_score",
    "performance_category"
])

# Separate Features and Target
X = df.drop("passed", axis=1)
y = df["passed"]

# Convert categorical columns into numbers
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

print(X.head())
print(X.shape)

from sklearn.model_selection import train_test_split

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Features:", X_train.shape)
print("Testing Features:", X_test.shape)
print("Training Target:", y_train.shape)
print("Testing Target:", y_test.shape)