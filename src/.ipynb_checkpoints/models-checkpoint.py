# src/models.py
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

def train_logistic(X_train, y_train, **kw):
    lr = LogisticRegression(max_iter=2000, class_weight='balanced', solver='liblinear', **kw)
    lr.fit(X_train, y_train)
    return lr

def train_rf(X_train, y_train, n_jobs=-1, **kw):
    rf = RandomForestClassifier(n_estimators=200, class_weight='balanced', n_jobs=n_jobs, **kw)
    rf.fit(X_train, y_train)
    return rf

def evaluate_model(model, X_test, y_test, proba=True):
    y_pred = model.predict(X_test)
    out = {}
    out['accuracy'] = (y_pred==y_test).mean()
    if proba:
        out['roc_auc'] = roc_auc_score(y_test, model.predict_proba(X_test)[:,1])
    return out
