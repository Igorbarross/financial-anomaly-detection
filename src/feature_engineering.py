import numpy as np
import pandas as pd

def add_card_history(df):
    """Add strictly prior card history to chronologically sorted transactions."""
    df["hour"] = df["trans_date_trans_time"].dt.hour

    df["day_of_week"] = (
        df["trans_date_trans_time"].dt.dayofweek
    )

    # Financial history by card
    group = df.groupby("cc_num", sort=False)

    count = group.cumcount().to_numpy()

    previous_total = (
        group["amt"].cumsum() - df["amt"]
    ).to_numpy()

    delta = (
        group["trans_date_trans_time"]
        .diff()
        .dt.total_seconds() / 60
    )

    # Avoid using simultaneous transactions
    # as if they were prior history

    ties = delta.eq(0)

    if ties.any():

        first_row = (
            pd.Series(df.index, index=df.index)
            .where(~ties)
            .groupby(df["cc_num"], sort=False)
            .ffill()
            .astype(int)
            .to_numpy()
        )

        count = count[first_row]
        previous_total = previous_total[first_row]
        delta = delta.to_numpy()[first_row]

    df["transaction_count"] = count
    df["time_since_last"] = np.asarray(delta)

    df["customer_avg_amt"] = (
        previous_total / np.where(count > 0, count, np.nan)
    )

    df["amount_ratio"] = (
        df["amt"] / df["customer_avg_amt"]
    )
    return df, ties

def recent_history(df):
    """Compute prior spending, frequency and category and merchant familiarity."""
    times = df["trans_date_trans_time"].to_numpy(
        dtype="datetime64[ns]"
    ).astype(np.int64)

    amounts = df["amt"].to_numpy(dtype=float)

    minute = 60 * 10**9

    windows = {
        "1h": 60,
        "24h": 1440,
        "7d": 10080
    }

    new_features = {}

    for name in windows:

        new_features[f"count_{name}"] = np.zeros(
            len(df), dtype=np.int32
        )

        new_features[f"spent_{name}"] = np.zeros(
            len(df), dtype=np.float32
        )

    # Calculate recent frequency and spending
    # separately for each card

    for indices in df.groupby(
        "cc_num", sort=False
    ).indices.values():

        idx = np.sort(indices)

        t = times[idx]
        a = amounts[idx]

        cumulative = np.r_[0, np.cumsum(a)]

        # Exclude the current and simultaneous transactions
        right = np.searchsorted(t, t, side="left")

        for name, minutes in windows.items():

            left = np.searchsorted(
                t,
                t - minutes * minute,
                side="left"
            )

            new_features[f"count_{name}"][idx] = (
                right - left
            )

            new_features[f"spent_{name}"][idx] = (
                cumulative[right] - cumulative[left]
            )

    # Ratio of current amount to the previous seven-day mean

    avg_7d = np.divide(
        new_features["spent_7d"],
        new_features["count_7d"],
        out=np.full(len(df), np.nan),
        where=new_features["count_7d"] > 0
    )

    new_features["ratio_recent_7d"] = np.divide(
        amounts,
        avg_7d,
        out=np.full(len(df), np.nan),
        where=avg_7d > 0
    )

    # ==========================================
    # 5. CATEGORY AND MERCHANT HISTORY
    # ==========================================

    # How many times has the card been used
    # in that category?

    group_category = df.groupby(
        ["cc_num", "category"],
        sort=False
    )

    category_count = group_category.cumcount()

    category_sum = (
        group_category["amt"].cumsum() - df["amt"]
    )

    # Remove the influence of simultaneous transactions

    same_category_time = [
        df["cc_num"],
        df["category"],
        df["trans_date_trans_time"]
    ]

    category_count = (
        category_count
        .groupby(same_category_time, sort=False)
        .transform("first")
    )

    category_sum = (
        category_sum
        .groupby(same_category_time, sort=False)
        .transform("first")
    )

    category_avg = (
        category_sum /
        category_count.replace(0, np.nan)
    )

    new_features["category_history"] = (
        category_count.to_numpy()
    )

    new_features["category_amount_ratio"] = (
        df["amt"] / category_avg
    ).to_numpy()

    # How many times has the card been used
    # at that merchant?

    merchant_count = df.groupby(
        ["cc_num", "merchant"],
        sort=False
    ).cumcount()

    merchant_count = merchant_count.groupby(
        [
            df["cc_num"],
            df["merchant"],
            df["trans_date_trans_time"]
        ],
        sort=False
    ).transform("first")

    new_features["merchant_history"] = (
        merchant_count.to_numpy()
    )

    new_features["new_merchant"] = (
        merchant_count.eq(0).astype(int).to_numpy()
    )
    return new_features

