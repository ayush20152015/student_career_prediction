# Project context

## Overview
This project predicts a student's career field using academic, skill, and profile-related features. The workflow compares multiple supervised learning models on the same cleaned dataset and keeps feature preprocessing consistent across experiments.

## Dataset
- Source: Kaggle Student Career Success Prediction dataset
- Storage: `data/`
- Target column: `Career_Field`
- Excluded leakage features: `Student_ID`, `Placement_Status`, `Company_Tier`, `Placement_Mode`, `Starting_Salary_USD`

## Data preparation steps
- strip whitespace from object/string columns
- coerce numeric-looking columns to numeric dtype
- remove duplicate rows
- drop rows with missing target values
- perform a stratified train/test split (80/20)

## Models included
1. Decision Tree classifier
2. Artificial Neural Network (`MLPClassifier`)
3. XGBoost classifier (`XGBClassifier`)

## Notebook
- `career_prediction_decision_tree.ipynb`

## Saved model artifacts
- `career_decision_tree_pipeline.joblib`
- `career_ann_pipeline.joblib`
- `career_xgb_pipeline.joblib`

## Verified results
The final training run completed successfully in the project environment. Verified metrics on the held-out test set were:

- XGBoost: accuracy 0.3792, balanced accuracy 0.3384, macro F1 0.3419
- ANN: accuracy 0.3712, balanced accuracy 0.3216, macro F1 0.2714
- Decision Tree: accuracy 0.3372, balanced accuracy 0.4464, macro F1 0.3068

## Notes
- XGBoost performed best on overall accuracy and macro F1 in this run.
- The decision tree achieved the highest balanced accuracy.
- The project provides a usable benchmark for comparing classic and modern ML approaches on the same dataset.
