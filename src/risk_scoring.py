import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from itertools import combinations

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score
)

from IPython.display import display
from .feature_engineering import add_card_history
from scipy.special import logit
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

def fit_base_risk(data_path):
    """Fit smoothed interaction risk and generate expanding-window scores."""
    sns.set_theme(style="whitegrid")

    # ==========================================
    # 1. SETTINGS
    # ==========================================

    SMOOTHING = 100
    MIN_SUPPORT = 30
    TOP_PAIRS = 20
    TOP_TRIPLES = 15
    MIN_PRECISION = 0.30

    # Regularization strengths
    C_VALUES = [0.001, 0.01, 0.1]

    # ==========================================
    # 2. DATA LOADING
    # ==========================================

    columns = [
        "trans_date_trans_time",
        "trans_num",
        "cc_num",
        "amt",
        "category",
        "merchant",
        "dob",
        "state",
        "city_pop",
        "lat",
        "long",
        "merch_lat",
        "merch_long",
        "is_fraud"
    ]

    df = pd.read_csv(
        Path(data_path),
        usecols=columns,
        parse_dates=["trans_date_trans_time", "dob"],
        dtype={"cc_num": str}
    )

    df = df.sort_values(
        "trans_date_trans_time",
        kind="stable"
    ).reset_index(drop=True)

    # ==========================================
    # 3. FEATURE ENGINEERING
    # ==========================================

    df, ties = add_card_history(df)
    df["age"] = (
        (df["trans_date_trans_time"] - df["dob"])
        .dt.days / 365.25
    ).astype(int)

    # Geographical distance - Haversine
    lat1 = np.radians(df["lat"])
    lon1 = np.radians(df["long"])
    lat2 = np.radians(df["merch_lat"])
    lon2 = np.radians(df["merch_long"])

    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2)
        * np.sin((lon2 - lon1) / 2) ** 2
    )

    df["distance_km"] = (
        2 * 6371 * np.arcsin(np.sqrt(a.clip(0, 1)))
    )

    # ==========================================
    # 4. TEMPORAL SPLIT
    # ==========================================

    n_train = int(len(df) * 0.8)
    n_total = len(df)

    train = df.iloc[:n_train]
    val = df.iloc[n_train:]

    y = df["is_fraud"].to_numpy(dtype=np.int8)
    y_val = y[n_train:]

    dates = df["trans_date_trans_time"]

    # Internal boundaries that do not split identical timestamps
    boundaries = [
        dates.searchsorted(
            dates.iloc[int(n_train * proportion)],
            side="left"
        )
        for proportion in [0.2, 0.4, 0.6, 0.8]
    ]

    b1, b2, b3, b4 = boundaries

    print("Training:", len(train))
    print("Validation:", len(val))
    print("Simultaneous transactions:", ties.sum())

    print(
        "Strict temporal separation:",
        dates.iloc[n_train - 1] < dates.iloc[n_train]
    )

    print(
        "Duplicate transaction identifiers:",
        df["trans_num"].duplicated().sum()
    )

    # ==========================================
    # 5. RISK FACTOR CONSTRUCTION
    # ==========================================

    risk = pd.DataFrame(index=df.index)

    bins_config = {
        "amount": (
            "amt",
            [0, 5, 10, 20, 50, 100, 150, 200,
             250, 300, 400, 500, 750, 1000, 1500, np.inf]
        ),
        "amount_ratio": (
            "amount_ratio",
            [0, .1, .25, .5, 1, 2, 3,
             5, 7, 10, 15, 20, np.inf]
        ),
        "frequency": (
            "time_since_last",
            [0, 1, 5, 10, 15, 30, 60,
             120, 180, 360, 720, 1440, np.inf]
        ),
        "customer_avg": (
            "customer_avg_amt",
            [0, 25, 50, 75, 100, 150, 250, np.inf]
        ),
        "transaction_count": (
            "transaction_count",
            [0, 10, 50, 100, 250, 500,
             1000, 2000, np.inf]
        ),
        "age": (
            "age",
            [0, 20, 30, 40, 50, 60, 70, 80, np.inf]
        ),
        "distance": (
            "distance_km",
            [0, 10, 25, 50, 75, 100, 125, 150, np.inf]
        ),
        "city_population": (
            "city_pop",
            [0, 500, 1000, 5000, 10000,
             50000, 100000, 500000, np.inf]
        )
    }

    for name, (column, bins) in bins_config.items():

        risk[name] = pd.cut(
            df[column],
            bins=bins,
            include_lowest=True
        )

    for column in [
        "category", "merchant", "hour",
        "day_of_week", "state"
    ]:
        risk[column] = df[column]

    # ==========================================
    # 6. EFFICIENT ENCODING
    # ==========================================

    # Integer representation to avoid creating
    # millions of string combinations

    encoded = {}
    radix = {}
    vocabularies = {}

    for column in risk.columns:

        values = (
            risk[column]
            .astype("string")
            .fillna("sem_historico")
        )

        levels = pd.Index(
            values.iloc[:n_train].unique()
        )

        codes = pd.Categorical(
            values,
            categories=levels
        ).codes.astype(np.int32) + 1

        encoded[column] = codes
        radix[column] = len(levels) + 1
        vocabularies[column] = levels

    del risk

    # ==========================================
    # 7. AUTOMATIC INTERACTION GENERATION
    # ==========================================

    behavioral = [
        "amount",
        "category",
        "merchant",
        "hour",
        "day_of_week",
        "amount_ratio",
        "frequency",
        "customer_avg",
        "transaction_count"
    ]

    contextual = behavioral + [
        "age",
        "state",
        "distance",
        "city_population"
    ]

    candidates = [
        combo
        for degree in [1, 2, 3]
        for combo in combinations(contextual, degree)
    ]

    print("\nTotal candidate factors:", len(candidates))

    # ==========================================
    # 8. RISK CALCULATION FUNCTIONS
    # ==========================================

    def combination_key(combo, end):

        keys = np.zeros(end, dtype=np.int64)
        size = 1

        for column in combo:

            keys *= radix[column]
            keys += encoded[column][:end]

            size *= radix[column]

        return keys, size


    def fit_table(keys, size, end):

        prior = y[:end].mean()

        counts = np.bincount(
            keys[:end],
            minlength=size
        )

        frauds = np.bincount(
            keys[:end],
            weights=y[:end],
            minlength=size
        )

        # Statistical smoothing
        rates = (
            frauds + SMOOTHING * prior
        ) / (counts + SMOOTHING)

        relative_risk = np.log(rates / prior)

        # Rare combinations receive neutral risk
        relative_risk[counts < MIN_SUPPORT] = 0

        return relative_risk.astype(np.float32)


    # ==========================================
    # 9. AUTOMATIC INTERACTION SELECTION
    # ==========================================

    # First block: estimate rates
    # Second block: evaluate interactions

    ranking = []

    for i, combo in enumerate(candidates, start=1):

        keys, size = combination_key(combo, b2)

        table = fit_table(keys, size, b1)

        scores = table[keys[b1:b2]]

        ap = average_precision_score(
            y[b1:b2], scores
        )

        ranking.append({
            "interaction": combo,
            "feature": " × ".join(combo),
            "degree": len(combo),
            "average_precision": ap
        })

        if i % 50 == 0 or i == len(candidates):
            print(f"Interactions evaluated: {i}/{len(candidates)}")

    ranking = (
        pd.DataFrame(ranking)
        .sort_values("average_precision", ascending=False)
        .reset_index(drop=True)
    )

    display(ranking.head(20).round(4))


    def select_features(allowed):

        available = ranking[
            ranking["interaction"].apply(
                lambda x: set(x).issubset(allowed)
            )
        ]

        selected = pd.concat([
            available[available["degree"] == 1],
            available[available["degree"] == 2].head(TOP_PAIRS),
            available[available["degree"] == 3].head(TOP_TRIPLES)
        ])

        return selected["interaction"].tolist()


    # ==========================================
    # 10. EXPANDING-WINDOW TEMPORAL LEARNING
    # ==========================================

    def build_matrices(selected):

        X_train_risk = np.empty(
            (n_train - b2, len(selected)),
            dtype=np.float32
        )

        X_val_risk = np.empty(
            (n_total - n_train, len(selected)),
            dtype=np.float32
        )

        blocks = [
            (b2, b3),
            (b3, b4),
            (b4, n_train)
        ]

        final_tables = {}

        for j, combo in enumerate(selected):

            keys, size = combination_key(
                combo, n_total
            )

            # Each block uses only past data
            for start, end in blocks:

                table = fit_table(keys, size, start)

                X_train_risk[
                    start - b2:end - b2, j
                ] = table[keys[start:end]]

            # Final table: training data only
            table = fit_table(keys, size, n_train)

            X_val_risk[:, j] = table[keys[n_train:]]

            final_tables[combo] = table

        return X_train_risk, X_val_risk, final_tables


    # ==========================================
    # 11. LOGISTIC REGRESSION OPTIMIZATION
    # ==========================================

    def make_model(C):

        return LogisticRegression(
            penalty="l1",
            solver="liblinear",
            class_weight="balanced",
            C=C,
            max_iter=1000,
            random_state=42
        )


    def optimize_model(X):

        internal_cutoff = b4 - b2

        y_internal = y[b2:n_train]

        tuning = []

        for C in C_VALUES:

            model = make_model(C)

            model.fit(
                X[:internal_cutoff],
                y_internal[:internal_cutoff]
            )

            scores = model.predict_proba(
                X[internal_cutoff:]
            )[:, 1]

            ap = average_precision_score(
                y_internal[internal_cutoff:],
                scores
            )

            tuning.append({
                "C": C,
                "average_precision": ap
            })

        tuning = (
            pd.DataFrame(tuning)
            .sort_values("average_precision", ascending=False)
        )

        best_C = tuning.iloc[0]["C"]

        # Refit using all available blocks
        model = make_model(best_C)
        model.fit(X, y_internal)

        return model, best_C, tuning

    # Fit the base risk component of the V4 architecture.
    selected = select_features(behavioral)
    X_tr, X_va, tables = build_matrices(selected)
    base_model, base_C, base_tuning = optimize_model(X_tr)
    scores_base = base_model.predict_proba(X_va)[:, 1]
    print('Selected behavioral factors:', len(selected))

    del X_tr, X_va

    # Generate temporal predictions for the behavioral correction.
    y_all = y.astype(int)
    X_temporal = np.empty(
        (n_train - b1, len(selected)),
        dtype=np.float32
    )

    blocks = [
        (b1, b2),
        (b2, b3),
        (b3, b4),
        (b4, n_train)
    ]

    for j, combo in enumerate(selected):

        keys, size = combination_key(combo, n_train)

        for start, end in blocks:

            table = fit_table(keys, size, start)

            X_temporal[
                start - b1:end - b1, j
            ] = table[keys[start:end]]

    # Temporal out-of-fold (OOF) predictions
    oof_scores = np.full(n_train, np.nan)

    # Fixed regularization to avoid using
    # future information for parameter selection
    OOF_C = 0.01

    for start, end in [
        (b2, b3),
        (b3, b4),
        (b4, n_train)
    ]:

        fit_start = b1 if start == b2 else b2

        temporal_model = make_model(OOF_C)

        temporal_model.fit(
            X_temporal[fit_start - b1:start - b1],
            y_all[fit_start:start]
        )

        oof_scores[start:end] = (
            temporal_model.predict_proba(
                X_temporal[start - b1:end - b1]
            )[:, 1]
        )

        print(f"Temporal predictions: {start} to {end}")

    del X_temporal

    assert np.isfinite(oof_scores[b2:n_train]).all()
    return df, n_train, b2, b3, b4, y_all, y_val, scores_base, base_model, tables, selected, vocabularies, radix, bins_config, oof_scores, base_tuning

def fit_behavioral_correction(df, n_train, b2, b3, b4, y_all, y_val, scores_base, oof_scores, new_features):
    """Fit and calibrate the behavioral correction on chronological blocks."""
    y_validation = y_val
    base_validation_scores = scores_base
    assert np.isfinite(oof_scores[b2:n_train]).all()

    # 2. ADDITIONAL FEATURES
    # ==========================================

    historical_features = [
        "count_1h",
        "count_24h",
        "count_7d",
        "spent_1h",
        "spent_24h",
        "spent_7d",
        "ratio_recent_7d",
        "category_history",
        "category_amount_ratio",
        "merchant_history",
        "new_merchant"
    ]

    def build_correction_matrix(start, end, scores):

        matrix = pd.DataFrame()

        # Convert risk score to logit scale
        matrix["risk_logit"] = logit(
            np.clip(scores, 1e-6, 1 - 1e-6)
        )

        # Transform historical features
        for col in historical_features:

            values = np.asarray(
                new_features[col][start:end],
                dtype=float
            )

            values = np.where(
                np.isfinite(values) & (values >= 0),
                values,
                np.nan
            )

            if col == "new_merchant":
                matrix[col] = values
            else:
                matrix[col] = np.log1p(values)

        return matrix


    # ==========================================
    # 3. TEMPORAL SPLIT
    # ==========================================

    # Initial training
    X_fit = build_correction_matrix(
        b2, b3, oof_scores[b2:b3]
    )

    y_fit = y_all[b2:b3]

    # Hyperparameter selection
    X_tune = build_correction_matrix(
        b3, b4, oof_scores[b3:b4]
    )

    y_tune = y_all[b3:b4]

    # Threshold calibration
    X_cal = build_correction_matrix(
        b4, n_train, oof_scores[b4:n_train]
    )

    y_cal = y_all[b4:n_train]

    # Final validation for this stage
    X_val_v4 = build_correction_matrix(
        n_train, len(df), base_validation_scores
    )

    print("Initial training:", len(X_fit))
    print("Tuning:", len(X_tune))
    print("Calibration:", len(X_cal))
    print("Validation:", len(X_val_v4))

    # ==========================================
    # 4. BUILD THE CORRECTION MODEL
    # ==========================================

    def make_correction_model(C):

        return Pipeline([
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    add_indicator=True
                )
            ),
            (
                "scaler",
                StandardScaler()
            ),
            (
                "model",
                LogisticRegression(
                    C=C,
                    solver="lbfgs",
                    class_weight="balanced",
                    max_iter=1000
                )
            )
        ])


    # ==========================================
    # 5. OPTIMIZE REGULARIZATION
    # ==========================================

    C_values = [0.001, 0.01, 0.1, 1.0, 10.0]

    tuning_results = []

    for C in C_values:

        candidate = make_correction_model(C)

        candidate.fit(X_fit, y_fit)

        scores = candidate.predict_proba(X_tune)[:, 1]

        tuning_results.append({
            "C": C,
            "Average Precision": average_precision_score(
                y_tune, scores
            ),
            "ROC-AUC": roc_auc_score(y_tune, scores)
        })

    df_tuning = (
        pd.DataFrame(tuning_results)
        .sort_values("Average Precision", ascending=False)
        .reset_index(drop=True)
    )

    best_C = df_tuning.iloc[0]["C"]

    print("\nRegularization tuning:")


    print("Best C:", best_C)

    # ==========================================
    # 6. FINAL V4 TRAINING
    # ==========================================

    X_correction_train = pd.concat(
        [X_fit, X_tune],
        ignore_index=True
    )

    y_correction_train = np.concatenate(
        [y_fit, y_tune]
    )

    correction_model = make_correction_model(best_C)

    correction_model.fit(
        X_correction_train,
        y_correction_train
    )

    # Calibration scores
    scores_cal_v4 = correction_model.predict_proba(
        X_cal
    )[:, 1]

    # Validation scores
    validation_scores = correction_model.predict_proba(
        X_val_v4
    )[:, 1]

    # ==========================================
    # 7. OPTIMIZE THRESHOLDS ON CALIBRATION DATA
    # ==========================================

    def optimize_threshold(actual, scores,
                           min_precision=None):

        precision, recall, thresholds = (
            precision_recall_curve(actual, scores)
        )

        p = precision[:-1]
        r = recall[:-1]

        f2 = (
            5 * p * r /
            (4 * p + r + 1e-10)
        )

        if min_precision is None:

            idx = np.argmax(f2)

        else:

            valid = np.flatnonzero(
                p >= min_precision
            )

            if len(valid) == 0:
                return None

            idx = valid[np.argmax(r[valid])]

        return thresholds[idx]


    base_threshold = optimize_threshold(y_cal, oof_scores[b4:n_train])
    threshold_v4 = optimize_threshold(y_cal, scores_cal_v4)


    feature_names = correction_model.named_steps['imputer'].get_feature_names_out(X_correction_train.columns)
    weights = pd.Series(correction_model.named_steps['model'].coef_[0], index=feature_names).sort_values()
    return correction_model, historical_features, base_threshold, threshold_v4, validation_scores, X_val_v4, y_cal, scores_cal_v4, df_tuning, weights

