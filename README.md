---TITANIC KAGGLE HOMEWORK---


1. Overall Survival Rate — Count Plot / Bar Chart
Goal:

Visualize how many passengers survived vs died to understand the imbalance in the target variable (Survived).

0 = Did not survive

1 = Survived

This plot helps show whether the dataset is imbalanced — which it is, since more passengers died than survived.

-----

Most passengers were in 3rd class

Fewer in 1st and 2nd class

Helps understand socioeconomic distribution on the Titanic
--------------------------------
Explanation:

df.isnull() → True where a value is missing

sns.heatmap() → visualizes missing values

Dark areas indicate present data, bright/yellow areas indicate missing

Typical observations in Titanic dataset:

Cabin → lots of missing values

Age → some missing values

Other columns like Fare or Pclass → usually complete---------

-------------------------------------------------
Females survived much more often than males

Confirms the "women and children first" pattern

--------------------
1st class passengers survived at a higher rate than 2nd and 3rd class

Highlights socio-economic privilege impact on survival
-------------------
What this visualization will show:

1st class women → highest survival rate on the ship

3rd class men → worst survival rate

Clear gradient of privilege from 1st → 3rd class

Gender survival differences become much stronger when you separate by class

This is considered the definitive Titanic survival visualization in data science.

----------------

Typical correlations in Titanic:

Survived vs Sex → strongly correlated (because females survived more)

Pclass vs Fare → strong negative correlation (1st class paid more)

Fare vs Survived → moderately positive

Age usually has weaker correlations

Helps decide which features matter for modeling.
------------------
------------------

🚢 Titanic Kaggle Data Visualization — Homework

This project explores the Kaggle Titanic dataset using Python, Pandas, Seaborn, and Matplotlib.
The goal is to understand patterns in passenger demographics and survival outcomes through visual analysis.

📁 Dataset Information

The Titanic dataset contains passenger information such as:

Survived (0 = No, 1 = Yes)

Pclass (Passenger class: 1st, 2nd, 3rd)

Sex

Age

Fare

SibSp (Siblings/Spouses aboard)

Parch (Parents/Children aboard)

Embarked (Port of embarkation: C, Q, S)

📊 Visualizations & Insights

Below is the list of required plots and the insights each visualization reveals.

1. Overall Survival Rate — Count Plot / Bar Chart

Goal: Show how many passengers survived vs died.

Insight:

The dataset is imbalanced.

More people died (0) than survived (1).

2. Passenger Class Breakdown — Count Plot

Goal: Show distribution of passengers by class (Pclass).

Insight:

Most passengers were 3rd class.

1st and 2nd class had significantly fewer passengers.

Establishes context for socioeconomic impact.

3. Missing Data Check — Heatmap

Goal: Visualize which columns have missing values.

Explanation:

df.isnull() marks missing values as True.

sns.heatmap() highlights missing data.

Typical findings:

Cabin → extremely high missing values

Age → some missing entries

Fare, Pclass, Sex, Survived → mostly complete

4. Gender vs Survival — Count Plot

Goal: Confirm the “women and children first” effect.

Insight:

Females survived far more often than males.

Significant gender-based survival difference.

5. Class vs Survival — Grouped Bar Chart

Goal: Understand survival differences across passenger classes.

Insight:

1st class passengers had the highest survival rate.

3rd class had the lowest.

Strong effect of wealth and socioeconomic privilege.

6. Age Distribution by Survival — Violin Plot / Dual Histogram

Goal: Compare age patterns between survivors and non-survivors.

Insight:

Children (Age < 10) had higher survival rates.

Adults had a wide distribution among survivors and victims.

Elderly passengers had lower survival odds.

7. Embarked Port vs Survival — Grouped Bar Chart

Goal: See whether port of embarkation relates to survival.

Insight:

Some differences exist based on port (C, Q, S).

Often influenced by class (certain ports had more 1st class passengers).

8. Gender + Class vs Survival — Faceted Count Plots

Goal: Combine the two strongest predictors: Sex & Pclass.

Insight:

1st class women = highest survival probability on the ship.

3rd class men = worst survival rate.

Reveals the strongest interaction in the entire dataset.

This is considered the most important visualization in Titanic analysis.

9. Fare Distribution — Histogram / Box Plot

Goal: Explore how ticket costs vary.

Insight:

Fare distribution is highly skewed.

Many passengers had cheap tickets.

A few wealthy passengers paid very high prices.

10. Fare vs Class vs Survival — Box Plot

Goal: Examine how fare relates to survival and class.

Insight:

Higher fares generally → better cabins → better survival chances.

Fare is a good proxy for cabin location and privilege.

11. Family Size vs Survival — Bar Plot

Goal: Explore survival based on group size.

Feature engineered:
FamilySize = SibSp + Parch + 1

Insight:

Small families (2–4 people) survived best.

Large families (6+) had low survival rates.

Solo passengers had low survival chances.

12. Correlation Matrix — Heatmap

Goal: Summarize numeric relationships.

Typical correlations:

Survived vs Sex → strong positive (females survive more)

Pclass vs Fare → strong negative (wealthy passengers pay more)

Fare vs Survived → moderate positive

Age → weak correlations overall

Helps identify features useful for machine learning models.

🛠️ Technologies Used

Python

Pandas

Seaborn

Matplotlib

Jupyter Notebook / VS Code

📌 Summary

This project provides a complete exploratory data analysis (EDA) of the Titanic dataset.
Through visualizations, we uncover key survival patterns influenced by:

Gender

Passenger class

Age

Fare

Family size

Port of embarkation

These insights form the foundation for building predictive models for the Titanic Kaggle competition.