"""
Tính toán và so sánh các độ đo đánh giá mô hình hồi quy.
Hỗ trợ: R², Adjusted R², MAE, RMSE, MAPE.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Percentage Error (%)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def adjusted_r2(r2: float, n: int, p: int) -> float:
    """Adjusted R² = 1 - (1-R²)*(n-1)/(n-p-1)."""
    if n - p - 1 <= 0:
        return np.nan
    return 1 - (1 - r2) * (n - 1) / (n - p - 1)


def evaluate_model(model, X_train, X_test, y_train, y_test,
                   log_transformed: bool = True,
                   n_features: int = None) -> dict:
    """
    Tính đầy đủ các metrics cho tập train và test.

    Parameters
    ----------
    log_transformed : bool
        True nếu y đang ở dạng log1p (sẽ inverse về giá gốc để tính MAPE).
    """
    y_pred_train = model.predict(X_train)
    y_pred_test  = model.predict(X_test)

    if log_transformed:
        y_tr_orig = np.expm1(y_train)
        y_te_orig = np.expm1(y_test)
        y_pr_tr   = np.expm1(y_pred_train)
        y_pr_te   = np.expm1(y_pred_test)
    else:
        y_tr_orig = y_train
        y_te_orig = y_test
        y_pr_tr   = y_pred_train
        y_pr_te   = y_pred_test

    r2_tr  = r2_score(y_train, y_pred_train)
    r2_te  = r2_score(y_test,  y_pred_test)
    p      = n_features if n_features else X_train.shape[1]

    metrics = {
        # --- TEST SET (chỉ số chính) ---
        'R2':          round(r2_te, 4),
        'Adj_R2':      round(adjusted_r2(r2_te, len(y_test), p), 4),
        'MAE':         round(mean_absolute_error(y_te_orig, y_pr_te), 2),
        'RMSE':        round(np.sqrt(mean_squared_error(y_te_orig, y_pr_te)), 2),
        'MAPE':        round(mape(y_te_orig, y_pr_te), 2),
        # --- TRAIN SET (kiểm tra overfit) ---
        'R2_train':    round(r2_tr, 4),
        'RMSE_train':  round(np.sqrt(mean_squared_error(y_tr_orig, y_pr_tr)), 2),
        # --- Overfit gap ---
        'Overfit_gap': round(r2_tr - r2_te, 4),
    }
    return metrics


def build_comparison_table(results: dict) -> pd.DataFrame:
    """
    Tổng hợp kết quả tất cả mô hình thành DataFrame so sánh.

    Parameters
    ----------
    results : dict
        {model_name: metrics_dict, ...}
    """
    rows = []
    for name, m in results.items():
        rows.append({'Mo hinh': name, **m})
    df = pd.DataFrame(rows)
    df = df.sort_values('R2', ascending=False).reset_index(drop=True)
    df.index += 1  # rank từ 1
    return df


def rank_models(comparison_df: pd.DataFrame) -> pd.DataFrame:
    """Thêm cột hạng tổng hợp dựa trên nhiều tiêu chí."""
    df = comparison_df.copy()
    # Chuẩn hoá về [0,1]: R2 cao hơn tốt, MAPE thấp hơn tốt
    df['rank_R2']   = df['R2'].rank(ascending=False)
    df['rank_MAPE'] = df['MAPE'].rank(ascending=True)
    df['rank_RMSE'] = df['RMSE'].rank(ascending=True)
    df['rank_overfit'] = df['Overfit_gap'].abs().rank(ascending=True)
    # Trọng số: R2 40%, MAPE 30%, RMSE 20%, overfit 10%
    df['Score_tong_hop'] = (
        0.40 * df['rank_R2'] +
        0.30 * df['rank_MAPE'] +
        0.20 * df['rank_RMSE'] +
        0.10 * df['rank_overfit']
    )
    df['Hang'] = df['Score_tong_hop'].rank().astype(int)
    df = df.drop(columns=['rank_R2', 'rank_MAPE', 'rank_RMSE', 'rank_overfit'])
    return df.sort_values('Hang')
