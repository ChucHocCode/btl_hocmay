"""
Pipeline tiền xử lý dữ liệu xe điện và xe xăng.
Bao gồm: xử lý missing values, encoding, feature engineering, scaling.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split


# ------------------------------------------------------------------
# CÁC ĐẶC TRƯNG SỬ DỤNG CHO MÔ HÌNH
# ------------------------------------------------------------------
CAT_FEATURES = ['loai_xe', 'phan_khuc', 'xuat_xu']

NUM_FEATURES_BASE = [
    'nam', 'quy',
    'cong_suat_hp', 'trong_luong_kg', 'so_cho_ngoi', 'so_sao_an_toan',
    'so_tinh_nang',
    'gia_dau_brent_usd', 'chi_phi_pin_usd_kwh',
    'ty_le_lam_phat', 'toc_do_tang_gdp',
    'tro_cap_xe_dien_tr', 'ty_gia_usd_vnd',
]

# Đặc trưng sau khi bổ sung từ feature engineering
ENGINEERED_FEATURES = [
    'pin_cost_weighted',      # chi_phi_pin * dung_luong_pin / 85
    'gia_dau_norm',           # giá dầu chuẩn hoá
    'tuoi_xe',                # 2024 - nam (độ trẻ của dòng xe)
    'hp_per_kg',              # công suất / khối lượng
    'la_xe_dien',             # biến nhị phân 0/1
    'phan_khuc_score',        # Pho thong=1, Trung cap=2, Cao cap=3, Sieu sang=4
    'xuat_xu_score',          # Mức độ cao cấp của xuất xứ
    'tuong_tac_loai_phan_khuc',  # interaction: loai_xe x phan_khuc_score
]

SEGMENT_SCORE = {'Pho thong': 1, 'Trung cap': 2, 'Cao cap': 3, 'Sieu sang': 4}
ORIGIN_SCORE  = {'Viet Nam': 1, 'Trung Quoc': 2, 'Han Quoc': 3,
                  'Nhat Ban': 4, 'My': 5, 'Duc': 5}


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Tạo các đặc trưng mới từ dữ liệu thô."""
    df = df.copy()

    # Biến nhị phân loại xe
    df['la_xe_dien'] = (df['loai_xe'] == 'Xe dien').astype(int)

    # Điểm phân khúc
    df['phan_khuc_score'] = df['phan_khuc'].map(SEGMENT_SCORE).fillna(2)

    # Điểm xuất xứ
    df['xuat_xu_score'] = df['xuat_xu'].map(ORIGIN_SCORE).fillna(3)

    # Tuổi (tính từ 2024 - dùng như chỉ số mức độ cập nhật công nghệ)
    df['tuoi_xe'] = 2024 - df['nam']

    # Tỉ lệ công suất / khối lượng (performance index)
    df['hp_per_kg'] = df['cong_suat_hp'] / df['trong_luong_kg']

    # Chi phí pin có trọng số: quan trọng hơn với xe điện
    df['dung_luong_pin_kwh_filled'] = df['dung_luong_pin_kwh'].fillna(0)
    df['pin_cost_weighted'] = (
        df['chi_phi_pin_usd_kwh'] * df['dung_luong_pin_kwh_filled'] / 85.0
    )

    # Giá dầu chuẩn hoá so với mức trung bình lịch sử
    mean_oil = df['gia_dau_brent_usd'].mean()
    df['gia_dau_norm'] = df['gia_dau_brent_usd'] / mean_oil

    # Interaction: loại xe × phân khúc
    df['tuong_tac_loai_phan_khuc'] = df['la_xe_dien'] * df['phan_khuc_score']

    return df


def get_feature_columns() -> list:
    """Trả về danh sách đặc trưng cuối cùng đưa vào mô hình."""
    return NUM_FEATURES_BASE + ENGINEERED_FEATURES


def preprocess(df: pd.DataFrame,
               test_size: float = 0.2,
               random_state: int = 42,
               log_target: bool = True):
    """
    Tiền xử lý hoàn chỉnh: FE → encoding → scaling → split.

    Returns
    -------
    X_train, X_test, y_train, y_test, scaler, feature_names
    """
    df = feature_engineering(df)

    feature_cols = get_feature_columns()
    target_col   = 'gia_xe_trieu_vnd'

    # Xây dựng X
    X = df[feature_cols].copy()

    # Điền NaN còn lại = 0 (các đặc trưng chỉ áp dụng cho 1 loại xe)
    X = X.fillna(0)

    y = df[target_col].copy()

    # Log-transform giảm lệch phân phối giá
    if log_target:
        y = np.log1p(y)

    # Chia train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # Chuẩn hoá
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    return (X_train_sc, X_test_sc,
            y_train.values, y_test.values,
            scaler, list(X.columns))


def inverse_log_price(y_log: np.ndarray) -> np.ndarray:
    """Chuyển log-giá về giá gốc (triệu VND)."""
    return np.expm1(y_log)
