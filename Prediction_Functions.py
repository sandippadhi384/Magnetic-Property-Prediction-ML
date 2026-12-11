from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.exceptions import InconsistentVersionWarning


# Load a fitted pipeline or a bundle containing the fitted imputer and model.
def load_model(filename):
    with warnings.catch_warnings():
        warnings.simplefilter('error', InconsistentVersionWarning)
        saved = joblib.load(filename)
    if isinstance(saved, dict):
        model = Pipeline([('imputer', saved['imputer']), ('model', saved['model'])])
        names = list(saved['feature_names'])
        source = saved.get('source_feature_names')
        source_names = names.copy() if source is None else list(source)
    else:
        model = saved
        names = list(model.feature_names_in_)
        source_names = names.copy()
    if len(names) != len(source_names) or len(set(names)) != len(names):
        raise ValueError('Invalid feature schema')
    if list(getattr(model, 'feature_names_in_', names)) != names:
        raise ValueError('Feature order does not match the fitted preprocessing')
    if model.n_features_in_ != len(names):
        raise ValueError('Feature count does not match the fitted model')
    if hasattr(model, 'classes_') and set(model.classes_) != {0, 1}:
        raise ValueError('Expected class labels AFM=0 and FM=1')
    if isinstance(saved, dict) and saved.get('class_names'):
        if {str(k): str(v) for k,v in saved['class_names'].items()} != {'0':'AFM','1':'FM'}:
            raise ValueError('Check the saved class mapping')
    return model, names, source_names


# Match original or prefix-stripped descriptor names in training order.
def clean_name(name):
    return name.replace('MagpieData ', '').replace('DemlData ', '')


def select_features(df, names, source_names=None):
    if not df.columns.is_unique:
        raise ValueError('Descriptor names must be unique')
    source_names = names if source_names is None else source_names
    columns = []
    for name, source in zip(names, source_names):
        if source in df.columns:
            matches = [source]
        elif name in df.columns:
            matches = [name]
        else:
            matches = [c for c in df.columns if clean_name(c) == clean_name(source)]
        if len(matches) != 1:
            raise ValueError(f'Check descriptor {name}: {matches}')
        columns.append(matches[0])
    if len(set(columns)) != len(columns):
        raise ValueError('Descriptor mapping is not unique')
    X = df[columns].copy()
    X.columns = names
    X = X.apply(pd.to_numeric, errors='raise')
    if np.isinf(X.to_numpy(dtype=float)).any():
        raise ValueError('Infinite descriptor values')
    return X


def model_input(df, fitted):
    model, names, source_names = fitted
    X = select_features(df, names, source_names)
    return X if hasattr(model, 'feature_names_in_') else X.to_numpy()


def predict_temperature(df, fitted):
    return fitted[0].predict(model_input(df, fitted))


def predict_ordering(df, fitted):
    model = fitted[0]
    X = model_input(df, fitted)
    labels = model.predict(X)
    probability = model.predict_proba(X)[:, list(model.classes_).index(1)]
    return np.where(labels == 1, 'FM', 'AFM'), probability


# Use the saved PCA and K-means objects, never fit on new compositions.
def assign_clusters(df, routing):
    X = select_features(df, routing['feature_cols'])
    X = routing['imputer'].transform(X)
    X = routing['scaler'].transform(X)
    X = routing['pca'].transform(X)
    labels = routing['kmeans'].predict(X)
    return np.array([routing['cluster_mapping'][int(k)] for k in labels])


def load_routing(filename):
    with warnings.catch_warnings():
        warnings.simplefilter('error', InconsistentVersionWarning)
        return joblib.load(filename)


def predict_clusters(df, routing, cluster_dir, mode='deployment', cluster=None):
    if mode not in ('internal', 'deployment'):
        raise ValueError('Choose internal or deployment')
    labels = assign_clusters(df, routing) if cluster is None else np.full(len(df), int(cluster))
    pred = np.empty(len(df))
    for k in np.unique(labels):
        idx = np.flatnonzero(labels == k)
        fitted = load_model(Path(cluster_dir)/f'Cluster_{k}'/f'ET_MBSFS_{mode}.joblib')
        pred[idx] = predict_temperature(df.iloc[idx], fitted)
    return labels, pred
