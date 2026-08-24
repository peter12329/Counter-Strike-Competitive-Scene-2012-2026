import pandas as pd

def load_data(filepath):
    return pd.read_csv(filepath)


def encode_categorical(df, column, sep=None):
    if sep:
        dummies = df[column].str.get_dummies(sep=sep)
    else:
        dummies = pd.get_dummies(df[column])
    df = pd.concat([df, dummies], axis=1)
    return df, dummies

def get_features(base_columns, dummy_df=None):
    features = list(base_columns)
    if dummy_df is not None:
        features += dummy_df.columns.tolist()
    return features