import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.special import logit

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix
)

import joblib
from pathlib import Path
from IPython.display import display
from .feature_engineering import add_card_history, recent_history

def evaluate_model(name, actual, scores, threshold):

    pred = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        actual, pred, labels=[0, 1]
    ).ravel()

    return {
        "Model": name,
        "Threshold": threshold,
        "Precision": precision_score(
            actual, pred, zero_division=0
        ),
        "Recall": recall_score(actual, pred),
        "F1": f1_score(actual, pred),
        "F2": fbeta_score(actual, pred, beta=2),
        "AP": average_precision_score(actual, scores),
        "ROC-AUC": roc_auc_score(actual, scores),
        "Detected frauds": tp,
        "Missed frauds": fn,
        "False alerts": fp
    }

def audit_model(df, n_train, b2, oof_scores, validation_scores, y_validation, correction_model, X_val_v4, new_features, threshold_v4):
    """Audit historical features and evaluate stability on four validation periods."""
    # ==========================================
    # 1. DATA STRUCTURE AUDIT
    # ==========================================

    dates = df["trans_date_trans_time"]

    checks = {
        "Data in chronological order":
            dates.is_monotonic_increasing,

        "Transactions with unique identifiers":
            df["trans_num"].is_unique,

        "Temporal separation between training and validation":
            dates.iloc[n_train - 1] < dates.iloc[n_train],

        "Complete temporal predictions":
            np.isfinite(oof_scores[b2:n_train]).all(),

        "V4 scores aligned with validation data":
            len(validation_scores) == len(y_validation),

        "V4 scores contain no invalid values":
            np.isfinite(validation_scores).all(),

        "Reproducible V4 scores":
            np.allclose(
                validation_scores,
                correction_model.predict_proba(X_val_v4)[:, 1]
            )
    }

    print("STRUCTURAL AUDIT:")

    display(
        pd.Series(checks)
        .map({True: "OK", False: "REVIEW"})
        .to_frame("Status")
    )

    # ==========================================
    # 2. HISTORICAL FEATURE AUDIT
    # ==========================================

    # Select a reproducible sample
    # including the first transactions of cards

    rng = np.random.default_rng(42)

    random_indices = rng.choice(
        len(df), size=500, replace=False
    )

    first_indices = (
        df.index[df["transaction_count"] == 0]
        .to_numpy()[:100]
    )

    simultaneous_indices = df.index[
        df.duplicated(
            ["cc_num", "trans_date_trans_time"],
            keep=False
        )
    ].to_numpy()[:100]

    sample_indices = np.unique(
        np.concatenate([
            random_indices,
            first_indices,
            simultaneous_indices
        ])
    )

    groups = df.groupby("cc_num", sort=False).indices

    errors = []
    total_checks = 0

    for idx in sample_indices:

        row = df.iloc[idx]

        customer = df.iloc[groups[row["cc_num"]]]

        # Strictly prior transactions only
        past = customer[
            customer["trans_date_trans_time"]
            < row["trans_date_trans_time"]
        ]

        expected = {}

        # Cumulative history
        expected["transaction_count"] = len(past)

        expected["customer_avg_amt"] = (
            past["amt"].mean()
        )

        expected["time_since_last"] = (
            (
                row["trans_date_trans_time"]
                - past["trans_date_trans_time"].max()
            ).total_seconds() / 60
            if len(past) else np.nan
        )

        # Recent history
        for name, minutes in {
            "1h": 60,
            "24h": 1440,
            "7d": 10080
        }.items():

            recent = past[
                past["trans_date_trans_time"] >=
                row["trans_date_trans_time"]
                - pd.Timedelta(minutes=minutes)
            ]

            expected[f"count_{name}"] = len(recent)
            expected[f"spent_{name}"] = recent["amt"].sum()

        # Recent mean
        avg_7d = (
            expected["spent_7d"] /
            expected["count_7d"]
            if expected["count_7d"] > 0
            else np.nan
        )

        expected["ratio_recent_7d"] = (
            row["amt"] / avg_7d
            if avg_7d > 0 else np.nan
        )

        # Category history
        category_past = past[
            past["category"] == row["category"]
        ]

        expected["category_history"] = len(category_past)

        category_avg = category_past["amt"].mean()

        expected["category_amount_ratio"] = (
            row["amt"] / category_avg
            if category_avg > 0 else np.nan
        )

        # Merchant history
        merchant_past = past[
            past["merchant"] == row["merchant"]
        ]

        expected["merchant_history"] = len(merchant_past)

        expected["new_merchant"] = int(
            len(merchant_past) == 0
        )

        # Compare independent calculations with model features
        for feature, value in expected.items():

            if feature in new_features:
                calculated = new_features[feature][idx]
            else:
                calculated = row[feature]

            total_checks += 1

            if not np.isclose(
                calculated,
                value,
                rtol=1e-5,
                atol=1e-4,
                equal_nan=True
            ):

                errors.append({
                    "Record": idx,
                    "Feature": feature,
                    "Calculated": calculated,
                    "Expected": value
                })

    print("\nHISTORICAL FEATURE AUDIT:")

    print("Audited transactions:", len(sample_indices))
    print("Checks performed:", total_checks)
    print("Inconsistencies found:", len(errors))

    if errors:
        display(pd.DataFrame(errors).head(30))
    else:
        print("No inconsistencies in the audited sample.")

    # ==========================================
    # 3. MODEL TEMPORAL STABILITY
    # ==========================================

    # Keep previously defined thresholds

    periods = np.array_split(
        np.arange(len(y_validation)), 4
    )

    stability_results = []

    for name, scores, threshold in [
        ("Risk Scoring V4", validation_scores, threshold_v4)
    ]:

        for i, idx in enumerate(periods, start=1):

            actual = y_validation[idx]
            period_scores = scores[idx]

            pred = (
                period_scores >= threshold
            ).astype(int)

            tn, fp, fn, tp = confusion_matrix(
                actual, pred, labels=[0, 1]
            ).ravel()

            stability_results.append({
                "Model": name,
                "Period": i,
                "Start": dates.iloc[n_train + idx[0]].date(),
                "End": dates.iloc[n_train + idx[-1]].date(),
                "Transactions": len(idx),
                "Actual frauds": actual.sum(),
                "Precision": precision_score(
                    actual, pred, zero_division=0
                ),
                "Recall": recall_score(
                    actual, pred, zero_division=0
                ),
                "F1": f1_score(actual, pred, zero_division=0),
                "F2": fbeta_score(
                    actual, pred, beta=2, zero_division=0
                ),
                "AP": average_precision_score(
                    actual, period_scores
                ) if actual.sum() else np.nan,
                "Detected frauds": tp,
                "False negatives": fn,
                "False positives": fp
            })

    df_stability_v4 = pd.DataFrame(stability_results)

    print("\nTEMPORAL STABILITY:")
    display(df_stability_v4.round(4))

    # ==========================================
    # 4. METRIC VARIATION
    # ==========================================

    summary = (
        df_stability_v4
        .groupby("Model")[
            ["Precision", "Recall", "F1", "F2", "AP"]
        ]
        .agg(["mean", "std", "min", "max"])
    )

    print("\nPERFORMANCE VARIATION:")
    display(summary.round(4))

    # ==========================================
    # 5. VISUALIZATIONS
    # ==========================================

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    for ax, metric in zip(
        axes.flatten(),
        ["Precision", "Recall", "F2", "AP"]
    ):

        for name, group in df_stability_v4.groupby("Model"):

            ax.plot(
                group["Period"],
                group[metric],
                marker="o",
                linewidth=2,
                label=name
            )

        ax.set_title(f"Temporal stability — {metric}")
        ax.set_xlabel("Validation period")
        ax.set_ylabel(metric)
        ax.set_xticks(range(1, 5))
        ax.set_ylim(0, 1.05)
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()

    print("\nAudit completed without retraining.")

    assert all(checks.values()), "Structural audit failed"
    assert not errors, "Historical feature audit failed"
    return df_stability_v4

def evaluate_independent_test(project_root, df, n_train, base_model, tables, selected, vocabularies, radix, bins_config, correction_model, historical_features, base_threshold, threshold_v4, base_validation_scores, validation_scores, y_validation):
    """Freeze parameters, reconstruct validation scores and assess the independent test."""
    frozen = {
        "risk_model": base_model,
        "risk_tables": tables,
        "selected_features": selected,
        "vocabularies": vocabularies,
        "radix": radix,
        "bins_config": bins_config,
        "correction_model": correction_model,
        "historical_features": historical_features,
        "threshold_v2": float(base_threshold),
        "threshold_v4": float(threshold_v4)
    }

    model_path = Path(project_root) / "models"
    model_path.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        frozen,
        model_path / "risk_scoring_v4.joblib",
        compress=3
    )

    print("Model and parameters saved.")
    print("Threshold V4:", frozen["threshold_v4"])

    # ==========================================
    # 2. LOAD THE TEST SET
    # ==========================================

    raw_columns = [
        "trans_num",
        "trans_date_trans_time",
        "cc_num",
        "amt",
        "category",
        "merchant"
    ]

    test = pd.read_csv(
        Path(project_root) / "data/raw/fraudTest.csv",
        usecols=raw_columns + ["is_fraud"],
        parse_dates=["trans_date_trans_time"],
        dtype={"cc_num": str}
    )

    test = test.sort_values(
        "trans_date_trans_time",
        kind="stable"
    ).reset_index(drop=True)

    assert test["trans_num"].is_unique

    assert df["trans_date_trans_time"].max() < (
        test["trans_date_trans_time"].min()
    ), "Temporal overlap between development and test data."

    assert not pd.Index(
        df["trans_num"]
    ).intersection(test["trans_num"]).size

    print("\nTest transactions:", len(test))

    # ==========================================
    # 3. PRESERVE CARD HISTORY
    # ==========================================

    # Use history preceding the test set,
    # without incorporating fraud labels.

    history = df[raw_columns].copy()

    history_end = len(history)

    data = pd.concat(
        [history, test[raw_columns]],
        ignore_index=True
    )

    assert data["trans_date_trans_time"].is_monotonic_increasing

    # ==========================================
    # 4. RECONSTRUCT BASE RISK FEATURES
    # ==========================================

    data, _ = add_card_history(data)
    recent_features = recent_history(data)

    print("\nHistorical features reconstructed.")

    # ==========================================
    # 8. RECONSTRUCT RISK FACTORS
    # ==========================================

    # Include validation data to verify that the
    # reconstruction reproduces the original model.

    evaluation_data = data.iloc[n_train:]

    selected = frozen["selected_features"]

    required_features = sorted({
        feature
        for combo in selected
        for feature in combo
    })

    encoded_eval = {}

    for feature in required_features:

        if feature in frozen["bins_config"]:

            column, bins = frozen["bins_config"][feature]

            values = pd.cut(
                evaluation_data[column],
                bins=bins,
                include_lowest=True
            )

        else:

            values = evaluation_data[feature]

        values = (
            values.astype("string")
            .fillna("sem_historico")
        )

        # Use only categories learned
        # during training

        encoded_eval[feature] = (
            pd.Categorical(
                values,
                categories=frozen["vocabularies"][feature]
            ).codes.astype(np.int32) + 1
        )

    # ==========================================
    # 9. APPLY FROZEN RISK TABLES
    # ==========================================

    X_base_evaluation = np.empty(
        (len(evaluation_data), len(selected)),
        dtype=np.float32
    )

    for j, combo in enumerate(selected):

        keys = np.zeros(
            len(evaluation_data),
            dtype=np.int64
        )

        for feature in combo:

            keys *= frozen["radix"][feature]
            keys += encoded_eval[feature]

        table = frozen["risk_tables"][combo]

        X_base_evaluation[:, j] = table[keys]

    # Base risk score

    base_evaluation_scores = frozen[
        "risk_model"
    ].predict_proba(X_base_evaluation)[:, 1]

    # ==========================================
    # 10. APPLY BEHAVIORAL CORRECTION
    # ==========================================

    X_eval_v4 = pd.DataFrame()

    X_eval_v4["risk_logit"] = logit(
        np.clip(base_evaluation_scores, 1e-6, 1 - 1e-6)
    )

    for feature in frozen["historical_features"]:

        values = np.asarray(
            recent_features[feature][n_train:],
            dtype=float
        )

        values = np.where(
            np.isfinite(values) & (values >= 0),
            values,
            np.nan
        )

        if feature == "new_merchant":

            X_eval_v4[feature] = values

        else:

            X_eval_v4[feature] = np.log1p(values)

    scores_eval_v4 = frozen[
        "correction_model"
    ].predict_proba(X_eval_v4)[:, 1]

    # ==========================================
    # 11. REPRODUCIBILITY AUDIT
    # ==========================================

    n_val = history_end - n_train

    assert np.allclose(
        base_evaluation_scores[:n_val],
        base_validation_scores,
        atol=1e-6,
        rtol=1e-5
    ), "V2 reconstruction mismatch."

    assert np.allclose(
        scores_eval_v4[:n_val],
        validation_scores,
        atol=1e-6,
        rtol=1e-5
    ), "V4 reconstruction mismatch."

    print("\nModel reconstruction validated.")

    # Separate test scores

    base_test_scores = base_evaluation_scores[n_val:]
    scores_test_v4 = scores_eval_v4[n_val:]

    assert len(scores_test_v4) == len(test)

    assert np.isfinite(scores_test_v4).all()

    # ==========================================
    # 12. FINAL CLASSIFICATION
    # ==========================================

    base_test_predictions = (
        base_test_scores >= frozen["threshold_v2"]
    ).astype(int)

    pred_test_v4 = (
        scores_test_v4 >= frozen["threshold_v4"]
    ).astype(int)

    # Only now use the actual test labels

    y_test = test["is_fraud"].to_numpy(dtype=int)

    print("\nFrauds in test set:", y_test.sum())

    print(
        "Test fraud rate:",
        round(y_test.mean() * 100, 4),
        "%"
    )

    # Report final performance without tuning or retraining on the test set.
    final_results = pd.DataFrame([
        evaluate_model('Validation', y_validation, validation_scores, threshold_v4),
        evaluate_model('Independent test', y_test, scores_test_v4, threshold_v4),
    ])
    display(final_results.round(4))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for name, actual, score in [('Validation', y_validation, validation_scores), ('Independent test', y_test, scores_test_v4)]:
        p, r, _ = precision_recall_curve(actual, score)
        axes[0].plot(r, p, label=f'{name} (AP={average_precision_score(actual, score):.4f})')
    axes[0].set(xlabel='Recall', ylabel='Precision', title='Precision–recall curves')
    axes[0].legend()
    sns.heatmap(confusion_matrix(y_test, pred_test_v4, labels=[0, 1]), annot=True, fmt='d', cmap='Blues', xticklabels=['Legitimate', 'Fraud'], yticklabels=['Legitimate', 'Fraud'], ax=axes[1])
    axes[1].set(xlabel='Predicted class', ylabel='Actual class', title='Independent test confusion matrix')
    plt.tight_layout()
    figure_dir = Path(project_root) / 'reports/figures'
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_dir / 'risk_scoring_v4_test.png', dpi=150, bbox_inches='tight')
    plt.show()
    return final_results

