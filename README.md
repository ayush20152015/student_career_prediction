# Student Career Prediction

This project builds and compares multiple machine learning models to predict a student's career field using academic, skill, and profile-related features.

## Project purpose

The workflow trains models to classify the target column `Career_Field` while excluding obvious leakage fields that would make the prediction unrealistic, such as placement results and salary information.

## Data source

The dataset is downloaded from the Kaggle Student Career Success Prediction dataset and stored under `data/` as a zip archive.

## Data preparation

The notebook performs the following preprocessing:

- strips whitespace from object/string features
- converts numeric-looking columns to numeric types
- removes duplicate rows
- drops rows without a target label
- removes `Student_ID` and leakage columns such as:
  - `Placement_Status`
  - `Company_Tier`
  - `Placement_Mode`
  - `Starting_Salary_USD`
- uses a stratified 80/20 train-test split

## Models trained

The project currently includes:

1. Decision Tree classifier
2. Artificial Neural Network (`MLPClassifier`)
3. XGBoost classifier (`XGBClassifier`)

The notebook compares them with the same preprocessor pipeline to keep the feature engineering consistent across models.

## Saved model artifacts

The trained pipelines are stored in the workspace root:

- `career_decision_tree_pipeline.joblib`
- `career_ann_pipeline.joblib`
- `career_xgb_pipeline.joblib`

## Verified performance

The training run completed successfully in the project environment. The current verified results on the test set are:

- XGBoost: accuracy = 0.3792, balanced accuracy = 0.3384, macro F1 = 0.3419
- ANN: accuracy = 0.3712, balanced accuracy = 0.3216, macro F1 = 0.2714
- Decision Tree: accuracy = 0.3372, balanced accuracy = 0.4464, macro F1 = 0.3068

In this run, XGBoost produced the strongest overall accuracy and macro F1, while the decision tree had the highest balanced accuracy.

## Notebook

The main analysis notebook is:

- `career_prediction_decision_tree.ipynb`

## Notes

- This project is a classification workflow for career field prediction.
- The modeling setup is useful as a baseline for experimentation and comparison.
- Future work may include better class balancing, hyperparameter tuning, ensemble stacking, and deployment-ready inference scripts.
