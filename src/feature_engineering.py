# src/feature_engineering.py

import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

def encode_categorical(df):
    """Encode categorical variables using LabelEncoder"""
    df_encoded = df.copy()
    cat_cols = df_encoded.select_dtypes(include=['object']).columns
    le = LabelEncoder()
    for col in cat_cols:
        df_encoded[col] = le.fit_transform(df_encoded[col])
    return df_encoded

def scale_features(df, exclude_cols=None):
    """Scale numeric features except excluded columns"""
    df_scaled = df.copy()
    if exclude_cols is None:
        exclude_cols = []
    num_cols = [c for c in df_scaled.select_dtypes(include=['int64', 'float64']).columns if c not in exclude_cols]
    scaler = StandardScaler()
    df_scaled[num_cols] = scaler.fit_transform(df_scaled[num_cols])
    return df_scaled

def feature_engineering_telco(df):
    """Create new useful features for churn prediction"""
    df_feat = df.copy()

    # Example derived features
    df_feat["charges_per_tenure"] = df_feat["monthly_charges"] * df_feat["tenure"]
    df_feat["is_long_term"] = (df_feat["tenure"] > 12).astype(int)
    df_feat["total_services"] = (
        df_feat[["phone_service", "internet_service", "online_security",
                 "online_backup", "tech_support", "streaming_tv", "streaming_movies"]]
        .apply(lambda x: sum(x == "Yes"), axis=1)
    )

    return df_feat

