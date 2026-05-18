"""
Định nghĩa và huấn luyện tất cả mô hình hồi quy.
Gồm: Linear, Polynomial, Ridge, Lasso, ElasticNet, Random Forest, Gradient Boosting.
"""
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.preprocessing import PolynomialFeatures
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, cross_val_score
import joblib, os


# =====================================================================
# CẤU HÌNH SIÊU THAM SỐ TÌM KIẾM
# =====================================================================
RIDGE_PARAM_GRID    = {'alpha': [0.01, 0.1, 1.0, 10, 100, 500]}
LASSO_PARAM_GRID    = {'alpha': [0.0001, 0.001, 0.01, 0.1, 1.0, 10]}
ELASTIC_PARAM_GRID  = {'alpha': [0.001, 0.01, 0.1, 1.0], 'l1_ratio': [0.2, 0.5, 0.8]}
RF_PARAM_GRID       = {
    'n_estimators': [100, 200],
    'max_depth':    [8, 12, None],
    'min_samples_split': [2, 5],
}
GB_PARAM_GRID       = {
    'n_estimators':  [100, 200],
    'learning_rate': [0.05, 0.1, 0.2],
    'max_depth':     [3, 5],
    'subsample':     [0.8, 1.0],
}


def train_linear_regression(X_train, y_train):
    """Hồi quy tuyến tính cơ bản (OLS)."""
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def train_polynomial_regression(X_train, y_train, degree: int = 2):
    """Hồi quy đa thức bậc degree."""
    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=degree, include_bias=False)),
        ('lr',   LinearRegression()),
    ])
    pipeline.fit(X_train, y_train)
    return pipeline


def train_ridge(X_train, y_train, cv: int = 5):
    """Ridge Regression với GridSearchCV chọn alpha tối ưu."""
    model = Ridge()
    gs = GridSearchCV(model, RIDGE_PARAM_GRID, cv=cv,
                      scoring='neg_root_mean_squared_error', n_jobs=-1)
    gs.fit(X_train, y_train)
    best = Ridge(**gs.best_params_)
    best.fit(X_train, y_train)
    best.best_params_ = gs.best_params_
    return best


def train_lasso(X_train, y_train, cv: int = 5):
    """Lasso Regression với GridSearchCV chọn alpha tối ưu."""
    model = Lasso(max_iter=10000)
    gs = GridSearchCV(model, LASSO_PARAM_GRID, cv=cv,
                      scoring='neg_root_mean_squared_error', n_jobs=-1)
    gs.fit(X_train, y_train)
    best = Lasso(max_iter=10000, **gs.best_params_)
    best.fit(X_train, y_train)
    best.best_params_ = gs.best_params_
    return best


def train_elasticnet(X_train, y_train, cv: int = 5):
    """ElasticNet (kết hợp L1 + L2)."""
    model = ElasticNet(max_iter=10000)
    gs = GridSearchCV(model, ELASTIC_PARAM_GRID, cv=cv,
                      scoring='neg_root_mean_squared_error', n_jobs=-1)
    gs.fit(X_train, y_train)
    best = ElasticNet(max_iter=10000, **gs.best_params_)
    best.fit(X_train, y_train)
    best.best_params_ = gs.best_params_
    return best


def train_random_forest(X_train, y_train, cv: int = 5, fast: bool = False):
    """Random Forest Regressor."""
    if fast:
        model = RandomForestRegressor(n_estimators=200, max_depth=12,
                                       random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        model.best_params_ = {'n_estimators': 200, 'max_depth': 12}
        return model

    model = RandomForestRegressor(random_state=42, n_jobs=-1)
    gs = GridSearchCV(model, RF_PARAM_GRID, cv=cv,
                      scoring='neg_root_mean_squared_error', n_jobs=-1)
    gs.fit(X_train, y_train)
    best = RandomForestRegressor(random_state=42, n_jobs=-1, **gs.best_params_)
    best.fit(X_train, y_train)
    best.best_params_ = gs.best_params_
    return best


def train_gradient_boosting(X_train, y_train, cv: int = 5, fast: bool = False):
    """Gradient Boosting Regressor (sklearn)."""
    if fast:
        model = GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.1, max_depth=4,
            subsample=0.8, random_state=42
        )
        model.fit(X_train, y_train)
        model.best_params_ = {'n_estimators': 200, 'learning_rate': 0.1,
                               'max_depth': 4, 'subsample': 0.8}
        return model

    model = GradientBoostingRegressor(random_state=42)
    gs = GridSearchCV(model, GB_PARAM_GRID, cv=cv,
                      scoring='neg_root_mean_squared_error', n_jobs=-1)
    gs.fit(X_train, y_train)
    best = GradientBoostingRegressor(random_state=42, **gs.best_params_)
    best.fit(X_train, y_train)
    best.best_params_ = gs.best_params_
    return best


def train_svr(X_train, y_train):
    """Support Vector Regression (chuẩn hoá input trước khi đưa vào)."""
    model = SVR(kernel='rbf', C=100, epsilon=0.05, gamma='scale')
    model.fit(X_train, y_train)
    return model


def cross_validate_model(model, X_train, y_train, cv: int = 5):
    """Đánh giá cross-validation trên tập train."""
    scores = cross_val_score(model, X_train, y_train,
                              cv=cv, scoring='r2', n_jobs=-1)
    return scores


def save_model(model, name: str, save_dir: str = 'models/saved'):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f'{name}.pkl')
    joblib.dump(model, path)
    return path


def load_model(name: str, save_dir: str = 'models/saved'):
    path = os.path.join(save_dir, f'{name}.pkl')
    return joblib.load(path)


# Bảng tên hiển thị
MODEL_DISPLAY_NAMES = {
    'linear':           'Linear Regression',
    'poly2':            'Polynomial (bậc 2)',
    'poly3':            'Polynomial (bậc 3)',
    'ridge':            'Ridge Regression',
    'lasso':            'Lasso Regression',
    'elasticnet':       'ElasticNet',
    'random_forest':    'Random Forest',
    'gradient_boosting':'Gradient Boosting',
    'svr':              'SVR',
}
