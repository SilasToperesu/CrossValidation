import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import (
    cross_val_score,
    KFold,
    StratifiedKFold,
    TimeSeriesSplit,
    LeaveOneOut,
    GroupKFold,
    cross_val_predict
)
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import accuracy_score, classification_report, r2_score
import warnings

warnings.filterwarnings('ignore')

print("=" * 80)
print("CROSS-VALIDATION STRATEGIES DEMONSTRATION")
print("=" * 80)

# 1. K-FOLD CROSS-VALIDATION (Standard)
print("\n\n1. K-FOLD CROSS-VALIDATION")
print("-" * 80)

# Generate classification data
X, y = make_classification(n_samples=1000, n_features=20, n_informative=15,
                           n_redundant=5, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)

# Simple K-Fold
kfold = KFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=kfold, scoring='accuracy')

print(f"K-Fold CV (5 folds):")
print(f"Fold Scores: {scores}")
print(f"Mean Accuracy: {scores.mean():.4f} (+/- {scores.std():.4f})")

# 2. STRATIFIED K-FOLD (For Imbalanced Classification)
print("\n\n2. STRATIFIED K-FOLD CROSS-VALIDATION")
print("-" * 80)

# Create imbalanced dataset
X_imb, y_imb = make_classification(n_samples=1000, n_features=20,
                                   n_informative=15, n_redundant=5,
                                   weights=[0.9, 0.1], random_state=42)

print(f"Class distribution: {np.bincount(y_imb)}")

# Regular K-Fold
kfold = KFold(n_splits=5, shuffle=True, random_state=42)
scores_regular = cross_val_score(model, X_imb, y_imb, cv=kfold, scoring='accuracy')

# Stratified K-Fold
skfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores_stratified = cross_val_score(model, X_imb, y_imb, cv=skfold, scoring='accuracy')

print(f"\nRegular K-Fold Mean Accuracy: {scores_regular.mean():.4f}")
print(f"Stratified K-Fold Mean Accuracy: {scores_stratified.mean():.4f}")

# Show class distribution in each fold
print("\nClass distribution per fold (Stratified):")
for fold, (train_idx, val_idx) in enumerate(skfold.split(X_imb, y_imb), 1):
    train_dist = np.bincount(y_imb[train_idx])
    val_dist = np.bincount(y_imb[val_idx])
    print(f"Fold {fold} - Train: {train_dist}, Val: {val_dist}")

# 3. TIME SERIES SPLIT (For Sequential Data)
print("\n\n3. TIME SERIES CROSS-VALIDATION")
print("-" * 80)

# Generate time series data
n_samples = 1000
X_ts = np.random.randn(n_samples, 10)
y_ts = np.cumsum(np.random.randn(n_samples)) + 0.5 * X_ts[:, 0]

ts_model = RandomForestRegressor(n_estimators=100, random_state=42)

# Time Series Split
tscv = TimeSeriesSplit(n_splits=5)
scores_ts = cross_val_score(ts_model, X_ts, y_ts, cv=tscv, scoring='r2')

print("Time Series Split (5 splits):")
print(f"Fold Scores: {scores_ts}")
print(f"Mean R² Score: {scores_ts.mean():.4f} (+/- {scores_ts.std():.4f})")

# Visualize the splits
print("\nTrain/Test split sizes:")
for fold, (train_idx, test_idx) in enumerate(tscv.split(X_ts), 1):
    print(f"Fold {fold} - Train: {len(train_idx):4d}, Test: {len(test_idx):3d}, "
          f"Train range: [0-{train_idx[-1]}], Test range: [{test_idx[0]}-{test_idx[-1]}]")

# 4. LEAVE-ONE-OUT CROSS-VALIDATION (For Small Datasets)
print("\n\n4. LEAVE-ONE-OUT CROSS-VALIDATION")
print("-" * 80)

# Small dataset
X_small, y_small = make_classification(n_samples=50, n_features=10,
                                       n_informative=8, random_state=42)

model_small = LogisticRegression(random_state=42, max_iter=1000)

# Leave-One-Out
loo = LeaveOneOut()
scores_loo = cross_val_score(model_small, X_small, y_small, cv=loo, scoring='accuracy')

print(f"Dataset size: {len(y_small)} samples")
print(f"Number of folds (LOOCV): {loo.get_n_splits(X_small)}")
print(f"Mean Accuracy: {scores_loo.mean():.4f}")
print(f"Number of correct predictions: {scores_loo.sum():.0f}/{len(y_small)}")

# 5. GROUP K-FOLD (For Grouped Data)
print("\n\n5. GROUP K-FOLD CROSS-VALIDATION")
print("-" * 80)

# Generate data with groups (e.g., patients, experiments)
X_group, y_group = make_classification(n_samples=500, n_features=15,
                                       n_informative=10, random_state=42)

# Create groups (e.g., 100 patients with 5 samples each)
groups = np.repeat(np.arange(100), 5)

print(f"Total samples: {len(y_group)}")
print(f"Number of groups: {len(np.unique(groups))}")

# Group K-Fold
gkf = GroupKFold(n_splits=5)
scores_group = cross_val_score(model, X_group, y_group, groups=groups,
                               cv=gkf, scoring='accuracy')

print(f"\nGroup K-Fold CV (5 folds):")
print(f"Fold Scores: {scores_group}")
print(f"Mean Accuracy: {scores_group.mean():.4f} (+/- {scores_group.std():.4f})")

# Show groups in each fold
print("\nGroups per fold:")
for fold, (train_idx, test_idx) in enumerate(gkf.split(X_group, y_group, groups), 1):
    train_groups = np.unique(groups[train_idx])
    test_groups = np.unique(groups[test_idx])
    print(f"Fold {fold} - Train groups: {len(train_groups)}, Test groups: {len(test_groups)}")

# 6. CROSS-VAL-PREDICT (Get Out-of-Fold Predictions)
print("\n\n6. CROSS-VAL-PREDICT (Out-of-Fold Predictions)")
print("-" * 80)

# Get predictions for entire dataset
y_pred = cross_val_predict(model, X, y, cv=5)

print(f"Accuracy: {accuracy_score(y, y_pred):.4f}")
print("\nClassification Report:")
print(classification_report(y, y_pred, target_names=['Class 0', 'Class 1']))

# 7. MULTIPLE SCORING METRICS
print("\n\n7. CROSS-VALIDATION WITH MULTIPLE METRICS")
print("-" * 80)

from sklearn.model_selection import cross_validate

# Define multiple metrics
scoring = {
    'accuracy': 'accuracy',
    'precision': 'precision',
    'recall': 'recall',
    'f1': 'f1'
}

cv_results = cross_validate(model, X, y, cv=5, scoring=scoring,
                            return_train_score=True)

print("Results across 5 folds:")
for metric in scoring.keys():
    test_scores = cv_results[f'test_{metric}']
    train_scores = cv_results[f'train_{metric}']
    print(f"\n{metric.upper()}:")
    print(f"  Train: {train_scores.mean():.4f} (+/- {train_scores.std():.4f})")
    print(f"  Test:  {test_scores.mean():.4f} (+/- {test_scores.std():.4f})")


# 8. COMPARISON OF DIFFERENT CV STRATEGIES
print("\n\n8. COMPARISON OF CV STRATEGIES (SAME DATASET)")
print("-" * 80)

strategies = {
    'K-Fold (5)': KFold(n_splits=5, shuffle=True, random_state=42),
    'K-Fold (10)': KFold(n_splits=10, shuffle=True, random_state=42),
    'Stratified K-Fold (5)': StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
}

results_comparison = {}
for name, cv_strategy in strategies.items():
    scores = cross_val_score(model, X, y, cv=cv_strategy, scoring='accuracy')
    results_comparison[name] = scores
    print(f"{name:25s}: Mean = {scores.mean():.4f}, Std = {scores.std():.4f}")

# 9. CUSTOM CV SPLIT
print("\n\n9. CUSTOM CROSS-VALIDATION SPLIT")
print("-" * 80)


# Manual train/test splits
def custom_cv_split(X, y, n_splits=3):
    """Custom CV that uses first 60% for train, last 40% for test in each fold"""
    n_samples = len(y)
    fold_size = n_samples // n_splits

    for i in range(n_splits):
        # Define custom train/test indices
        test_start = i * fold_size
        test_end = test_start + fold_size if i < n_splits - 1 else n_samples

        test_indices = np.arange(test_start, test_end)
        train_indices = np.concatenate([
            np.arange(0, test_start),
            np.arange(test_end, n_samples)
        ])

        yield train_indices, test_indices


scores_custom = []
for train_idx, test_idx in custom_cv_split(X, y, n_splits=3):
    model.fit(X[train_idx], y[train_idx])
    score = model.score(X[test_idx], y[test_idx])
    scores_custom.append(score)
    print(f"Fold - Train size: {len(train_idx)}, Test size: {len(test_idx)}, Score: {score:.4f}")

print(f"\nMean Score: {np.mean(scores_custom):.4f}")

