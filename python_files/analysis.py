import pandas as pd
import pandas as pd

df = pd.read_csv("ai_impact_student_performance_dataset.csv")

# View data
df.head()

# Dataset information
df.info()

# Statistical summary
df.describe()

# Missing values
df.isnull().sum()

# Duplicate rows
df.duplicated().sum()

# Remove duplicates
df.drop_duplicates(inplace=True)

# Check data types
df.dtypes

# Check unique values
df.nunique()

# Save cleaned data
df.to_csv("cleaned_student_data.csv", index=False)