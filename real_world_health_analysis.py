
import os
import warnings
import urllib.request

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# --------------------------------------------------
# 1. PROJECT SETTINGS
# --------------------------------------------------

DATA_URL = "https://raw.githubusercontent.com/dhurivaishnavi39-pixel/Real-World-Health-Data-Analysis/main/nutrition_health_survey_62.csv"

OUTPUT_DIR = "health_project_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")

# --------------------------------------------------
# 2. LOAD REAL-WORLD HEALTH DATA
# --------------------------------------------------

print("REAL-WORLD HEALTH DATA ANALYSIS")
print("--------------------------------")

df = pd.read_csv(DATA_URL)

print("\nDataset loaded successfully.")
print("Original dataset shape:", df.shape)

# Rename columns using the known dataset structure
column_names = [
    "age",
    "height_m",
    "weight_kg",
    "meals_per_day",
    "fruit_servings",
    "vegetable_servings",
    "water_intake",
    "fast_food_per_week",
    "exercise_days_per_week",
    "sleep_hours",
    "smoking_alcohol_status",
    "spicy_food",
    "diet_type",
    "physical_activity"
]

if len(df.columns) == len(column_names):
    df.columns = column_names
else:
    raise ValueError("Unexpected number of columns in the dataset.")

# --------------------------------------------------
# 3. DATA PREPARATION
# --------------------------------------------------

numeric_columns = [
    "age", "height_m", "weight_kg",
    "meals_per_day", "fruit_servings",
    "vegetable_servings", "water_intake",
    "fast_food_per_week",
    "exercise_days_per_week", "sleep_hours"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Calculate BMI only when height and weight are valid
valid_height = df["height_m"] > 0
valid_weight = df["weight_kg"] > 0

df["BMI"] = np.nan
valid_bmi = valid_height & valid_weight

df.loc[valid_bmi, "BMI"] = (
    df.loc[valid_bmi, "weight_kg"] /
    (df.loc[valid_bmi, "height_m"] ** 2)
)

# Save prepared dataset
df.to_csv(
    os.path.join(OUTPUT_DIR, "prepared_health_data.csv"),
    index=False
)

# --------------------------------------------------
# 4. INITIAL DATA EXPLORATION
# --------------------------------------------------

print("\nDATASET INFORMATION")
print("-------------------")
print("Number of respondents:", len(df))
print("Number of variables:", len(df.columns))

print("\nFirst five records:")
print(df.head())

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate records:", df.duplicated().sum())

print("\nStatistical summary:")
summary = df.describe().round(2)
print(summary)

summary.to_csv(
    os.path.join(OUTPUT_DIR, "statistical_summary.csv")
)

missing = df.isnull().sum().reset_index()
missing.columns = ["Variable", "Missing_Values"]
missing.to_csv(
    os.path.join(OUTPUT_DIR, "missing_values.csv"),
    index=False
)

# --------------------------------------------------
# 5. CORRELATION ANALYSIS
# --------------------------------------------------

numeric_data = df.select_dtypes(include=np.number)
correlation = numeric_data.corr()

correlation.to_csv(
    os.path.join(OUTPUT_DIR, "correlation_matrix.csv")
)

plt.figure(figsize=(12, 9))
sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)
plt.title("Correlation Matrix of Health Variables")
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "correlation_heatmap.png")
)
plt.close()

# --------------------------------------------------
# 6. DATA VISUALIZATION
# --------------------------------------------------

def save_histogram(column, title, filename, xlabel):
    values = df[column].dropna()

    if len(values) > 0:
        plt.figure(figsize=(8, 5))
        sns.histplot(values, kde=True, bins=10)
        plt.title(title)
        plt.xlabel(xlabel)
        plt.ylabel("Number of Respondents")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, filename))
        plt.close()

save_histogram(
    "age", "Age Distribution",
    "age_distribution.png", "Age (Years)"
)

save_histogram(
    "BMI", "BMI Distribution",
    "bmi_distribution.png", "BMI"
)

save_histogram(
    "water_intake", "Daily Water Intake Distribution",
    "water_intake_distribution.png", "Water Intake"
)

save_histogram(
    "exercise_days_per_week", "Weekly Exercise Distribution",
    "exercise_distribution.png", "Exercise Days per Week"
)

save_histogram(
    "sleep_hours", "Nightly Sleep Duration",
    "sleep_distribution.png", "Sleep Hours"
)

# Fruit and vegetable consumption
consumption = df[
    ["fruit_servings", "vegetable_servings"]
].mean()

plt.figure(figsize=(8, 5))
consumption.plot(kind="bar")
plt.title("Average Daily Fruit and Vegetable Consumption")
plt.ylabel("Average Servings")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "fruit_vegetable_comparison.png")
)
plt.close()

# Exercise and water intake relationship
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="exercise_days_per_week",
    y="water_intake"
)
plt.title("Exercise and Water Intake")
plt.xlabel("Exercise Days per Week")
plt.ylabel("Water Intake")
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "exercise_vs_water.png")
)
plt.close()

# BMI and exercise relationship
bmi_data = df.dropna(
    subset=["BMI", "exercise_days_per_week"]
)

if len(bmi_data) > 1:
    plt.figure(figsize=(8, 5))
    sns.scatterplot(
        data=bmi_data,
        x="exercise_days_per_week",
        y="BMI"
    )
    plt.title("BMI and Weekly Exercise")
    plt.xlabel("Exercise Days per Week")
    plt.ylabel("BMI")
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_DIR, "bmi_vs_exercise.png")
    )
    plt.close()

# --------------------------------------------------
# 7. CATEGORICAL DATA ANALYSIS
# --------------------------------------------------

categorical_columns = [
    "smoking_alcohol_status",
    "spicy_food",
    "diet_type",
    "physical_activity"
]

for col in categorical_columns:
    counts = df[col].dropna().astype(str).value_counts()

    if not counts.empty:
        counts.to_csv(
            os.path.join(OUTPUT_DIR, col + "_frequency.csv"),
            header=["Count"]
        )

        plt.figure(figsize=(9, 5))
        counts.head(10).plot(kind="bar")
        plt.title("Distribution of " + col.replace("_", " ").title())
        plt.xlabel(col.replace("_", " ").title())
        plt.ylabel("Number of Respondents")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(
            os.path.join(OUTPUT_DIR, col + "_distribution.png")
        )
        plt.close()

# --------------------------------------------------
# 8. IDENTIFY STRONGEST CORRELATIONS
# --------------------------------------------------

correlation_pairs = correlation.where(
    np.triu(np.ones(correlation.shape), k=1).astype(bool)
).stack().reset_index()

correlation_pairs.columns = [
    "Variable_1", "Variable_2", "Correlation"
]

correlation_pairs["Absolute_Correlation"] = (
    correlation_pairs["Correlation"].abs()
)

correlation_pairs = correlation_pairs.sort_values(
    by="Absolute_Correlation",
    ascending=False
)

correlation_pairs.to_csv(
    os.path.join(OUTPUT_DIR, "strongest_correlations.csv"),
    index=False
)

# --------------------------------------------------
# 9. GENERATE PROJECT REPORT
# --------------------------------------------------

report_path = os.path.join(
    OUTPUT_DIR, "health_analysis_report.txt"
)

with open(report_path, "w", encoding="utf-8") as report:

    report.write("REAL-WORLD DATA ANALYSIS PROJECT\n")
    report.write("Nutrition and Health: A Real-World Data Analysis\n")
    report.write("=" * 55 + "\n\n")

    report.write("DOMAIN: HEALTH AND NUTRITION\n")
    report.write("TOOLS: Python, Pandas, NumPy, Matplotlib, Seaborn\n\n")

    report.write("1. PROJECT OVERVIEW\n")
    report.write(
        "This project analyzes community survey data to explore "
        "nutrition and health-related patterns.\n\n"
    )

    report.write("2. DATASET DETAILS\n")
    report.write(f"Number of respondents: {len(df)}\n")
    report.write(f"Number of variables: {len(df.columns)}\n")
    report.write(
        f"Duplicate records: {df.duplicated().sum()}\n"
    )
    report.write(
        f"Total missing values: {df.isnull().sum().sum()}\n\n"
    )

    report.write("3. DESCRIPTIVE STATISTICS\n")
    report.write(summary.to_string())
    report.write("\n\n")

    report.write("4. BMI ANALYSIS\n")
    report.write(
        f"Valid BMI records: {df['BMI'].notna().sum()}\n"
    )

    if df["BMI"].notna().any():
        report.write(
            f"Average BMI: {df['BMI'].mean():.2f}\n"
        )
        report.write(
            f"Median BMI: {df['BMI'].median():.2f}\n"
        )

    report.write("\n5. CORRELATION ANALYSIS\n")

    if not correlation_pairs.empty:
        for _, row in correlation_pairs.head(10).iterrows():
            report.write(
                f"{row['Variable_1']} and {row['Variable_2']}: "
                f"{row['Correlation']:.3f}\n"
            )

    report.write("\n6. KEY OBSERVATIONS\n")

    for col in numeric_columns:
        if df[col].notna().any():
            report.write(
                f"Average {col.replace('_', ' ')}: "
                f"{df[col].mean():.2f}\n"
            )

    report.write("\n7. CONCLUSION\n")
    report.write(
        "The analysis provides a descriptive overview of nutrition "
        "and health-related characteristics in the surveyed community. "
        "Visualizations and correlation analysis help identify patterns "
        "and relationships among variables. Correlation does not imply "
        "causation. The findings represent this sample and should not "
        "be interpreted as medical conclusions.\n"
    )

print("\nPROJECT ANALYSIS COMPLETED SUCCESSFULLY!")
print("All results are saved in:", OUTPUT_DIR)
print("\nGenerated files:")

for filename in sorted(os.listdir(OUTPUT_DIR)):
    print("-", filename)
