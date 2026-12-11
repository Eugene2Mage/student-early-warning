# Student Early Warning

Predicting which university students are at risk of dropping out, using only information available by the end of their first semester.

![What shifts dropout risk](dropout_drivers.png)

## Problem
Which students may need extra help, early enough for staff to act?

## Data
Source:*[Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697) (UCI Machine Learning Repository, CC BY 4.0), also available on Kaggle.
Size:4,424 students from a Portuguese higher education institution, 35 columns
Used:the 3,630 students whose outcome is known (Graduate or Dropout). The 794 still enrolled were removed because their outcome is unknown.
Target: dropout (39.1% of students) vs graduate (60.9%)

## A decision about timing
An early warning is only useful if it runs before the outcome is known, so I removed all six second-semester columns and built the warning for the end of the first semester.

`Tuition fees up to date` and `Debtor` are also risky. Students who have already left stop paying, so if those fields were recorded late they would reveal the outcome. The dataset doesn't say when they were recorded, so I built the headline model **without** them and report the version with them alongside.

## Approach
1. Filtered to known outcomes and dropped second-semester columns.
2. Treated code columns (course, qualifications, occupations, application mode) as categories, not quantities, and one-hot encoded them.
3. Explored dropout rates by fees, scholarship, units approved and age.
4. Split 80/20, stratified to keep the dropout rate equal in both sets.
5. Built a baseline, then logistic regression, a decision tree and a random forest.
6. Compared results with and without the fee and debtor columns.
7. Confirmed the best candidates with 5-fold cross-validation.

## Results

A model that predicts "nobody drops out" scores 60.9% accuracy and catches **0%** of at-risk students. I focused on recall (how many at-risk students we catch) and precision (how many flagged students really leave).

| Model (single test split) | Accuracy | Precision | Recall |
|---|---|---|---|
| Baseline (nobody drops out) | 0.609 | n/a | 0.000 |
| Logistic regression | 0.888 | 0.842 | 0.880 |
| Decision tree (depth 5) | 0.876 | 0.846 | 0.835 |
| Random forest (depth 8) | 0.886 | 0.882 | 0.817 |
| Logistic regression, without fee and debtor | 0.848 | 0.806 | 0.806 |
| Random forest, without fee and debtor | 0.850 | 0.849 | 0.750 |

Cross-validation (5 folds):

| Feature set | Model | Recall | Precision | Accuracy |
|---|---|---|---|---|
| Without fee and debtor (headline) | Logistic regression| 0.767 ± 0.039 | 0.845 ± 0.015 | 0.853 ± 0.007 |
| | Random forest | 0.693 ± 0.033 | 0.885 ± 0.012 | 0.845 ± 0.011 |
| With fee and debtor | Logistic regression | 0.803 ± 0.021 | 0.885 ± 0.028 | 0.881 ± 0.006 |
| | Random forest | 0.749 ± 0.017 | 0.899 ± 0.018 | 0.869 ± 0.008 |

Chosen model: logistic regression without fee and debtor. 
Across five splits it catches about 77% of students who go on to drop out, and about 85% of the students it flags really do. It had the highest recall on both feature sets and its coefficients are easy to explain. The single test split gave a more optimistic recall (0.81), so I report the cross-validated figure.

## Insight

The strongest early signal is how many units a student passes in their first semester. Students who passed 3 or fewer units dropped out about 88% of the time (1,035 students, about 29% of the sample), compared with 37% for those who passed 4-5 units and 11.5% for those who passed 6 or more. Scholarship holders dropped out less often (about 14% vs 48%), and students who enrolled at 23 or older dropped out far more often than those under 20 (about 63% vs 25%).

Because the strongest signal only appears at the end of the semester, a student passing 3 or fewer units has often already disengaged. The most practical use of the model is to flag students for support right away, and a mid-semester warning would need earlier data than this dataset holds.

## Limitations
Portuguese university data. These patterns are not evidence about learners in other countries or institutions, and the model shouldn't be used on them without retraining.
Associations, not causes. The data doesn't say why students leave.
Late dropouts are hidden in the first semester. Some students leave during the semester, so low unit counts may partly reflect students who had already left.
Fee and debtor timing is unknown.I excluded them from the headline model. They improve recall by about 4 points in cross-validation, but are only safe to use if the recording date can be confirmed.
Overlapping features. Units enrolled, credited, evaluated and approved overlap heavily, so I read them as a group and didn't interpret their coefficients one by one. Economy-wide indicators (GDP, inflation, unemployment) are omitted from the chart because they take the same value for students who enrolled together.
Enrolled students were excluded, so the model says nothing about students whose outcome isn't known yet.


## Tools
Python, pandas, scikit-learn, matplotlib