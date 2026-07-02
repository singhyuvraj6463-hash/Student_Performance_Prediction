
# STUDENT PERFORMANCE DATASET - (Exploratory Data Analysis)

# Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset

df = pd.read_csv("cleaned_student_data.csv")

# Basic Information

print("="*50)
print("First 5 Rows")
print("="*50)
print(df.head())

print("\n")

print("="*50)
print("Last 5 Rows")
print("="*50)
print(df.tail())

print("\n")

print("="*50)
print("Dataset Shape")
print("="*50)
print(df.shape)

print("\n")

print("="*50)
print("Dataset Information")
print("="*50)
print(df.info())

print("\n")

print("="*50)
print("Data Types")
print("="*50)
print(df.dtypes)

print("\n")

print("="*50)
print("Statistical Summary")
print("="*50)
print(df.describe())

# Missing Values

print("\n")
print("="*50)
print("Missing Values")
print("="*50)
print(df.isnull().sum())

# Duplicate Rows

print("\n")
print("="*50)
print("Duplicate Rows")
print("="*50)
print(df.duplicated().sum())

# Unique Values

print("\n")
print("="*50)
print("Unique Values")
print("="*50)

for column in df.columns:
    print(column, ":", df[column].nunique())

# Correlation Matrix

plt.figure(figsize=(15,10))

corr = df.corr(numeric_only=True)

sns.heatmap(corr,
            annot=True,
            cmap="coolwarm")

plt.title("Correlation Matrix")
plt.show()

# Distribution of Final Score

plt.figure(figsize=(8,5))

plt.hist(df["final_score"], bins=20)

plt.title("Distribution of Final Score")
plt.xlabel("Final Score")
plt.ylabel("Number of Students")

plt.show()

# Passed Students

plt.figure(figsize=(6,5))

sns.countplot(x="passed", data=df)

plt.title("Pass / Fail Count")

plt.show()

# Performance Category

plt.figure(figsize=(7,5))

sns.countplot(x="performance_category", data=df)

plt.title("Performance Category")

plt.show()

# Attendance vs Final Score

plt.figure(figsize=(8,5))

sns.scatterplot(
    x="attendance_percentage",
    y="final_score",
    data=df
)

plt.title("Attendance vs Final Score")

plt.show()

# Sleep Hours vs Final Score
plt.figure(figsize=(8,5))

sns.scatterplot(
    x="sleep_hours",
    y="final_score",
    data=df
)

plt.title("Sleep Hours vs Final Score")

plt.show()

# AI Usage Time vs Final Score

plt.figure(figsize=(8,5))

sns.scatterplot(
    x="ai_usage_time_minutes",
    y="final_score",
    data=df
)

plt.title("AI Usage Time vs Final Score")

plt.show()


# Boxplot


plt.figure(figsize=(8,5))

sns.boxplot(
    y=df["final_score"]
)

plt.title("Final Score Boxplot")

plt.show()


# Gender Distribution


plt.figure(figsize=(6,5))

sns.countplot(x="gender", data=df)

plt.title("Gender Distribution")

plt.show()


# Grade Level Distribution


plt.figure(figsize=(7,5))

sns.countplot(x="grade_level", data=df)

plt.title("Grade Level")

plt.show()


# Average Final Score by Gender


plt.figure(figsize=(7,5))

sns.barplot(
    x="gender",
    y="final_score",
    data=df
)

plt.title("Average Final Score by Gender")

plt.show()


# Average Final Score by Grade


plt.figure(figsize=(8,5))

sns.barplot(
    x="grade_level",
    y="final_score",
    data=df
)

plt.title("Average Final Score by Grade Level")

plt.show()

print("\nEDA Completed Successfully")