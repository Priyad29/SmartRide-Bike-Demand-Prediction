import pandas as pd

def preprocess_data(df):
    drop_cols = ['instant', 'dteday']

    for col in drop_cols:
        if col in df.columns:
            df = df.drop(col, axis=1)

    return df