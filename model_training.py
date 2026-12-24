from data_preprocessing import X_test_processed,X_train_processed,y_train, y_test,preprocessor
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score,recall_score,precision_score
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV
import pandas as pd
import numpy as np
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier
import joblib

"""#using Decision Tree Classifier
model = DecisionTreeClassifier(
    criterion="gini",   
    max_depth=12,        
    min_samples_leaf=10,
    random_state=42,
)

# 3. Fit and predict
model.fit(X_train_processed, y_train)
y_pred = model.predict(X_test_processed)

# 4. Evaluate
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"recall:{recall_score(y_test, y_pred):.4f}")
print(f"precision:{precision_score(y_test, y_pred):.4f}")
print(f"Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")

y_train_pred = model.predict(X_train_processed)
print(f"Training Accuracy: {accuracy_score(y_train, y_train_pred):.4f}")
print(f"Training recall:{recall_score(y_train, y_train_pred):.4f}")
print(f"Training precision:{precision_score(y_train, y_train_pred):.4f}")

print("Tree depth:", model.get_depth())
print("Number of leaves:", model.get_n_leaves())"""

"""rf = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    max_depth=8,
    min_samples_split=10,
    max_features=2,
)

rf.fit(X_train_processed, y_train)
y_pred = rf.predict(X_test_processed)

# 4. Evaluate
y_train_pred = rf.predict(X_train_processed)
print(f"Training Accuracy: {accuracy_score(y_train, y_train_pred):.4f}")
print(f"Training recall:{recall_score(y_train, y_train_pred):.4f}")
print(f"Training precision:{precision_score(y_train, y_train_pred):.4f}")

print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"recall:{recall_score(y_test, y_pred):.4f}")
print(f"precision:{precision_score(y_test, y_pred):.4f}")
print(f"Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")

print("Number of trees:", len(rf.estimators_))

print(
    "First tree depth:",
    rf.estimators_[0].get_depth()
)

print(
    "First tree leaves:",
    rf.estimators_[0].get_n_leaves()
)"""

"""param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [5, 8, 10],
    "min_samples_leaf": [5, 10],
    "max_features": [5, 10]
}
#using random forest
rf = RandomForestClassifier(random_state=42)
grid_search = GridSearchCV(rf, param_grid, cv=5, n_jobs=-1,scoring='accuracy',verbose=2)
grid_search.fit(X_train_processed, y_train)

print("Best parameters:", grid_search.best_params_)
print("Best CV accuracy:", grid_search.best_score_)

best_model = grid_search.best_estimator_

y_pred = best_model.predict(X_test_processed)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

best_feature_importances_ = best_model.feature_importances_
features = preprocessor.get_feature_names_out()

df = pd.DataFrame({
    'Feature': features,
    'Importance': best_feature_importances_
})

df_sorted = df.sort_values(by='Importance', ascending=False)
print(df_sorted)"""

"""features = preprocessor.get_feature_names_out()

vip_indices = np.where(
    np.isin(features, ["VIP_False", "VIP_True"])
)[0]

X_train_no_vip = X_train_processed.copy()
X_test_no_vip = X_test_processed.copy()

X_train_no_vip = np.delete(X_train_processed, vip_indices, axis=1)
X_test_no_vip = np.delete(X_test_processed, vip_indices, axis=1)

model_no_vip = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_leaf=10,
    max_features=10,
    random_state=42
)

model_no_vip.fit(X_train_no_vip, y_train)

y_pred_no_vip = model_no_vip.predict(X_test_no_vip)

print("Accuracy:", accuracy_score(y_test, y_pred_no_vip))
print("Recall:", recall_score(y_test, y_pred_no_vip))
print("Precision:", precision_score(y_test, y_pred_no_vip))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_no_vip))"""

"""result = permutation_importance(
    best_model,
    X_test_processed,
    y_test,
    n_repeats=10,
    random_state=42,
    scoring="accuracy"
)

print(result.importances_mean)

permutation_df = pd.DataFrame({
    "Feature": features,
    "Importance": result.importances_mean
})

permutation_df = permutation_df.sort_values(
    by="Importance",
    ascending=False
)

print(permutation_df)"""
"""features = preprocessor.get_feature_names_out()

total_spending_index = np.where(
    features == "TotalSpending"
)[0]

print(total_spending_index)

X_train_no_spending = np.delete(
    X_train_processed,
    total_spending_index,
    axis=1
)

X_test_no_spending = np.delete(
    X_test_processed,
    total_spending_index,
    axis=1
)

model_no_spending = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_leaf=10,
    max_features=10,
    random_state=42
)

model_no_spending.fit(X_train_no_spending, y_train)

y_pred_no_spending = model_no_spending.predict(X_test_no_spending)
print("Accuracy (without Total Spending):", accuracy_score(y_test, y_pred_no_spending))
print("Recall (without Total Spending):", recall_score(y_test, y_pred_no_spending))
print("Precision (without Total Spending):", precision_score(y_test, y_pred_no_spending))
print("Confusion Matrix (without Total Spending):")
print(confusion_matrix(y_test, y_pred_no_spending))"""

"""model_oob = RandomForestClassifier(
    n_estimators=500,
    max_depth=10,
    min_samples_leaf=10,
    max_features=10,
    random_state=42,
    bootstrap=True,
    oob_score=True
)

model_oob.fit(X_train_processed, y_train)

print("OOB Score:", model_oob.oob_score_)"""

#using gradient boosting XGboost
param_grid = {
    "n_estimators": [100, 200, 300],
    "learning_rate":[0.1,0.01,0.001],
    "max_depth": [3, 5, 8],
}


XG_model = xgb_model = XGBClassifier(
    random_state=42,
    eval_metric="logloss",
    reg_alpha=0,
    reg_lambda=1,
    subsample=0.8,
    colsample_bytree=0.8,
    gamma=1,
    min_child_weight=5,
    early_stopping_rounds=20,
)
grid_search = GridSearchCV(XG_model, param_grid, cv=5, n_jobs=-1,scoring='accuracy',verbose=False)
grid_search.fit(X_train_processed, y_train,eval_set=[(X_test_processed, y_test)],)

print("Best parameters:", grid_search.best_params_)
print("Best CV accuracy:", grid_search.best_score_)


best_XG_model = grid_search.best_estimator_
best_XG_model.save_model("spaceship_xgboost.json")

print("Best iteration:", best_XG_model.best_iteration)
print("Best score:", best_XG_model.best_score)

y_train_pred = best_XG_model.predict(X_train_processed)

print("Training Accuracy:", accuracy_score(y_train, y_train_pred))

XG_y_hat = best_XG_model.predict(X_test_processed)

print("Accuracy:", accuracy_score(y_test,XG_y_hat ))
print("Recall:", recall_score(y_test, XG_y_hat))
print("Precision:", precision_score(y_test, XG_y_hat))
print("Confusion Matrix:")
print(confusion_matrix(y_test, XG_y_hat))
joblib.dump(preprocessor, "spaceship_preprocessor.joblib")









