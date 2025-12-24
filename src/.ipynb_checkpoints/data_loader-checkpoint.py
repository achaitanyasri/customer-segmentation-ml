# src/data_loader.py
import re
import pandas as pd
import numpy as np
import os

def to_snake(s):
    if pd.isna(s): return ""
    s = str(s).strip().lower()
    s = re.sub(r'[^a-z0-9]+', '_', s)
    s = re.sub(r'__+', '_', s)
    return s.strip('_')

def load_raw_excel(path, sheet=0):
    """Load Excel or CSV. Returns dataframe with normalized column names."""
    if path.lower().endswith(('.xls','.xlsx')):
        df = pd.read_excel(path, sheet_name=sheet)
    else:
        df = pd.read_csv(path)
    df.columns = [to_snake(c) for c in df.columns]
    return df

def clean_telco_df(df, fill_total_with_median=True):
    """Clean Telco churn dataframe and return cleaned copy."""
    df = df.copy()
    # drop ambiguous ID if present (keep only if needed)
    if 'loyaltyid' in df.columns:
        df.drop(columns=['loyaltyid'], inplace=True, errors='ignore')
    # total charges numeric
    if 'total_charges' in df.columns:
        df['total_charges'] = pd.to_numeric(df['total_charges'], errors='coerce')
        if fill_total_with_median:
            med = df['total_charges'].median(skipna=True)
            df['total_charges'] = df['total_charges'].fillna(med)
    # churn flag
    if 'churn' in df.columns:
        df['churn_flag'] = df['churn'].astype(str).str.strip().str.lower().map(lambda x: 1 if x=='yes' else 0)
    # replace 'No internet service'/'No phone service' -> 'No'
    for c in df.select_dtypes(include=['object']).columns:
        if df[c].isin(['No internet service','No phone service']).any():
            df[c] = df[c].replace({'No internet service':'No','No phone service':'No'})
    # convert obvious yes/no object columns to binary ints
    for c in df.select_dtypes(include=['object']).columns:
        vals = set([str(v).strip().lower() for v in df[c].dropna().unique()])
        if vals <= {'yes','no'}:
            df[c] = df[c].astype(str).str.strip().str.lower().map(lambda x: 1 if x=='yes' else 0)
    # create avg charges/month safely
    if all(k in df.columns for k in ['total_charges','tenure','monthly_charges']):
        df['avg_charges_per_month'] = df.apply(
            lambda r: (r['total_charges']/r['tenure']) if (pd.notna(r['total_charges']) and r['tenure']>0) else r['monthly_charges'],
            axis=1
        )
    return df

def save_processed(df, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    return out_path
