import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset (update filename if needed)
df = pd.read_csv("Titanic/titanic.csv")

# ----- Overall Survival Count -----
plt.figure(figsize=(6, 4))
sns.countplot(x="Survived", data=df)
plt.title("Overall Survival Count")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# ----- Overall Survival Percentage -----
survival_rate = df["Survived"].value_counts(normalize=True) * 100

plt.figure(figsize=(6, 4))
survival_rate.plot(kind="bar")
plt.title("Overall Survival Rate (%)")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Percentage (%)")
plt.tight_layout()
plt.show()


# Drop missing ages
age_data = df['Age'].dropna()

# Plot histogram + KDE
plt.figure(figsize=(8,5))
sns.histplot(age_data, bins=30, kde=True, color='skyblue')
plt.title("Age Distribution of Titanic Passengers")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")
plt.show()

# Drop missing fares if any
fare_data = df['Fare'].dropna()

plt.figure(figsize=(8,5))
sns.histplot(fare_data, bins=50, kde=True, color='lightgreen')
plt.title("Fare Distribution of Titanic Passengers")
plt.xlabel("Fare")
plt.ylabel("Number of Passengers")
plt.xlim(0, 300)  # Focus on most common fares; ignore extreme outliers
plt.show()

# Count plot of Pclass
plt.figure(figsize=(6,4))
sns.countplot(x='Pclass', data=df, palette='pastel')
plt.title("Passenger Count by Class")
plt.xlabel("Passenger Class")
plt.ylabel("Number of Passengers")
plt.show()

plt.figure(figsize=(10,6))
sns.heatmap(df.isnull(), cbar=False, cmap='viridis')
plt.title("Missing Data Heatmap")
plt.show()

# Count plot for Gender vs Survival
plt.figure(figsize=(6,4))
sns.countplot(x='Sex', hue='Survived', data=df, palette='Set2')
plt.title("Survival by Gender")
plt.xlabel("Gender")
plt.ylabel("Number of Passengers")
plt.legend(title="Survived", labels=["No", "Yes"])
plt.show()

plt.figure(figsize=(6,4))
sns.countplot(x='Pclass', hue='Survived', data=df, palette='Set3')
plt.title("Survival by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Number of Passengers")
plt.legend(title="Survived", labels=["No", "Yes"])
plt.show()

plt.figure(figsize=(8,5))
sns.violinplot(x="Survived", y="Age", data=df, palette="Set2")
plt.title("Age Distribution by Survival")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Age")
plt.show()

plt.figure(figsize=(8,5))
sns.countplot(x="Embarked", hue="Survived", data=df, palette="Set1")
plt.title("Survival by Port of Embarkation")
plt.xlabel("Embarked (C = Cherbourg, Q = Queenstown, S = Southampton)")
plt.ylabel("Number of Passengers")
plt.legend(title="Survived", labels=["No", "Yes"])
plt.show()

g = sns.catplot(
    x="Sex",
    hue="Survived",
    col="Pclass",
    data=df,
    kind="count",
    palette="Set2",
    height=4,
    aspect=0.8
)

g.fig.suptitle("Age, Gender & Passenger Class vs Survival", y=1.05)
g.set_axis_labels("Gender", "Passenger Count")
g._legend.set_title("Survived (0 = No, 1 = Yes)")

plt.show()

plt.figure(figsize=(8,5))
sns.boxplot(
    x="Pclass",
    y="Fare",
    hue="Survived",
    data=df,
    palette="Set3"
)

plt.title("Fare vs Class vs Survival")
plt.xlabel("Passenger Class")
plt.ylabel("Fare")
plt.legend(title="Survived (0 = No, 1 = Yes)")
plt.show()


# ---- FAMILY SIZE:
# Feature Engineering ----
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

plt.figure(figsize=(8,5))
sns.barplot(
    x="FamilySize",
    y="Survived",
    data=df,
    palette="viridis"
)

plt.title("Family Size vs Survival")
plt.xlabel("Family Size")
plt.ylabel("Survival Rate")
plt.show()

plt.figure(figsize=(10,7))

# Select numeric columns only
numeric_df = df.select_dtypes(include=["number"])

corr = numeric_df.corr()

sns.heatmap(
    corr,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    linewidths=0.5
)

plt.title("Correlation Matrix (Numeric Features)")
plt.show()
