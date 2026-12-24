# Spaceship Titanic – Machine Learning Classification

## Project Overview

This project is based on Kaggle's [Spaceship Titanic competition](https://www.kaggle.com/competitions/spaceship-titanic).

The objective is to predict whether passengers aboard the Spaceship Titanic were transported to an alternate dimension based on passenger information, cabin details, and onboard spending.

I built this project as a practical way to strengthen my understanding of supervised machine learning, particularly Decision Trees, Random Forests, and XGBoost.

Rather than focusing only on achieving a high leaderboard score, I used the competition to experiment with different models, understand their behaviour, and improve my model evaluation skills.

## Dataset

The dataset contains passenger information, including:

- Passenger ID
- Home Planet
- CryoSleep status
- Cabin information
- Destination
- Age
- VIP status
- Spending across different onboard services

The target variable is `Transported`.

The original training dataset contains 8,693 records, while the Kaggle test dataset contains 4,277 records.

**Note:** The datasets are not included in this repository. They can be downloaded from the Kaggle competition page.

## Project Workflow

### 1. Data Preprocessing and Feature Engineering

Implemented preprocessing using Pandas and Scikit-learn.

Some of the preprocessing steps included:

- Handling missing numerical and categorical values using imputation.
- Extracting deck and side information from the cabin feature.
- Extracting passenger group information from `PassengerId`.
- Calculating passenger group sizes.
- Creating a total spending feature.
- Creating a feature to identify passengers with no spending.
- Encoding categorical features using One-Hot Encoding.

A preprocessing pipeline was built using `ColumnTransformer` and `SimpleImputer`.

The preprocessor was fitted on the training portion of the local split and then used to transform the validation data.

### 2. Models Explored

I experimented with three classification approaches:

**Decision Tree**
- Explored Gini impurity and splitting.
- Investigated tree depth and leaf nodes.
- Experimented with regularization using `max_depth` and `min_samples_leaf`.

**Random Forest**
- Explored bootstrap sampling and majority voting.
- Experimented with the number of trees, tree depth, and feature selection.
- Investigated feature importance and permutation importance.
- Explored Out-of-Bag (OOB) evaluation.

**XGBoost**
- Explored gradient boosting and sequential tree learning.
- Experimented with learning rate, maximum depth, and number of estimators.
- Investigated regularization, subsampling, and column sampling.
- Used GridSearchCV and early stopping during experimentation.

### 3. Model Evaluation

Models were evaluated using a stratified 80/20 train-validation split.

The evaluation metrics included:

- Accuracy
- Precision
- Recall
- Confusion Matrix

The following results were obtained during experimentation:

| Model / Experiment | Validation Accuracy |
|---|---:|
| Decision Tree (selected configuration) | 78.09% |
| Random Forest (GridSearchCV) | 80.33% |
| XGBoost (initial configuration) | 80.28% |
| XGBoost (tuned with early stopping) | 81.20% |

These are local validation results, not Kaggle leaderboard scores.

**Evaluation note:** The validation set was also used as the early-stopping evaluation set during XGBoost tuning. Therefore, the final validation result should not be treated as a completely independent estimate of generalization performance. The cross-validation results from that experiment are also affected by this setup.

## Kaggle Submission

The final XGBoost model was trained on the full labelled training dataset using 163 boosting rounds, based on the selected best iteration from the local early-stopping experiment.

The model achieved the following public leaderboard score:

**Kaggle Score: 0.80126 (80.126%)**

This is the result from my submitted prediction file, not the local validation accuracy.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Joblib

## Project Structure

```text
Spaceship_Titanic/
│
├── data_preprocessing.py
├── model_training.py
├── .gitignore
└── README.md
```

The dataset, saved models, preprocessors, and submission files are excluded from this repository.

## Key Learnings

Through this project, I gained practical experience with:

- Understanding Decision Trees and Gini impurity.
- Reducing overfitting through regularization.
- Understanding how Random Forests combine multiple decision trees.
- Understanding feature importance and permutation importance.
- Applying gradient boosting with XGBoost.
- Hyperparameter tuning using GridSearchCV.
- Using early stopping to control boosting iterations.
- Evaluating classification models using multiple metrics.
- Building a preprocessing workflow and generating Kaggle predictions.

## Acknowledgements

- [Kaggle – Spaceship Titanic Competition](https://www.kaggle.com/competitions/spaceship-titanic)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [DeepLearning.AI – Machine Learning Specialization](https://www.deeplearning.ai/courses/machine-learning-specialization/)

This was a learning-focused project, and the implementation involved experimentation and guidance alongside independent coding and debugging.
