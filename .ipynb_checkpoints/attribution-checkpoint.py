import pandas as pd
import numpy as np
from preprocessing import load_data, get_converted_users, get_user_journey

df = load_data()
converted_users = get_converted_users(df)
print(f"Converted users: {len(converted_users)}")


# ════════════════════════════════════════════════
# MODEL 1 — FIRST TOUCH
# 100% credit to the FIRST channel in journey
# ════════════════════════════════════════════════
def first_touch():
    result = {}
    for user in converted_users:
        journey = get_user_journey(df, user)
        first_ch = journey.iloc[0]['channel']
        result[first_ch] = result.get(first_ch, 0) + 1
    return pd.Series(result).sort_values(ascending=False)


# ════════════════════════════════════════════════
# MODEL 2 — LAST TOUCH
# 100% credit to the LAST channel in journey
# ════════════════════════════════════════════════
def last_touch():
    result = {}
    for user in converted_users:
        journey = get_user_journey(df, user)
        last_ch = journey.iloc[-1]['channel']
        result[last_ch] = result.get(last_ch, 0) + 1
    return pd.Series(result).sort_values(ascending=False)


# ════════════════════════════════════════════════
# MODEL 3 — LINEAR
# Equal credit split across all channels
# ════════════════════════════════════════════════
def linear():
    result = {}
    for user in converted_users:
        journey = get_user_journey(df, user)
        channels = journey['channel'].tolist()
        credit = 1.0 / len(channels)
        for ch in channels:
            result[ch] = result.get(ch, 0) + credit
    return pd.Series(result).sort_values(ascending=False)


# ════════════════════════════════════════════════
# MODEL 4 — TIME DECAY
# More credit to channels closer to conversion
# ════════════════════════════════════════════════
def time_decay(half_life_days=3):
    result = {}
    for user in converted_users:
        journey = get_user_journey(df, user).copy()
        conv_time = journey['timestamp'].max()
        journey['days_before'] = (
            conv_time - journey['timestamp']
        ).dt.total_seconds() / 86400
        journey['weight'] = np.exp(
            -journey['days_before'] * np.log(2) / half_life_days
        )
        total_weight = journey['weight'].sum()
        if total_weight == 0:
            continue
        journey['weight'] /= total_weight
        for _, row in journey.iterrows():
            result[row['channel']] = result.get(row['channel'], 0) + row['weight']
    return pd.Series(result).sort_values(ascending=False)


# ════════════════════════════════════════════════
# BONUS — MARKOV CHAIN
# Credit based on removal effect per channel
# ════════════════════════════════════════════════
def markov_chain():
    all_channels = df['channel'].unique().tolist()
    total_users  = df['user_id'].nunique()

    # Build all user paths (converted and non-converted)
    all_user_paths = []
    for user in df['user_id'].unique():
        journey  = get_user_journey(df, user)
        did_conv = user in converted_users
        path     = journey['channel'].tolist()
        all_user_paths.append((path, did_conv))

    # Base conversion rate across ALL users
    base_conversions = sum(1 for _, c in all_user_paths if c)
    base_rate = base_conversions / total_users if total_users > 0 else 0

    def conversion_rate_without(channel):
        """
        Remove channel from every user path.
        If a converting user's path becomes empty → they lose their conversion.
        Non-converting users are unaffected.
        """
        conversions = 0
        for path, did_conv in all_user_paths:
            reduced_path = [c for c in path if c != channel]
            if did_conv:
                # Only counts as conversion if they still have other touchpoints
                if len(reduced_path) > 0:
                    conversions += 1
            # Non-converters stay non-converters
        return conversions / total_users if total_users > 0 else 0

    result = {}
    for ch in all_channels:
        reduced_rate = conversion_rate_without(ch)
        result[ch]   = max(0, base_rate - reduced_rate)

    total = sum(result.values())
    if total == 0:
        # Fallback: equal distribution
        return pd.Series({ch: 1/len(all_channels) for ch in all_channels})
    return pd.Series(
        {k: v / total for k, v in result.items()}
    ).sort_values(ascending=False)
