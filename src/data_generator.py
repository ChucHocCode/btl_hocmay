"""
Module sinh dữ liệu giả lập thị trường xe điện và xe xăng Việt Nam (2015-2024).
Dữ liệu được tạo dựa trên các xu hướng thực tế của thị trường:
  - Giá pin lithium giảm ~15%/năm (Wright's Law)
  - Xe điện: giá cao năm 2015, tiếp cận giá xe xăng vào 2024
  - Xe xăng: tăng theo lạm phát ~4%/năm + ảnh hưởng giá dầu
"""
import numpy as np
import pandas as pd
import os


# =====================================================================
# CÁC THÔNG SỐ KINH TẾ LỊCH SỬ THEO NĂM (nguồn: World Bank, IEA, GSO)
# =====================================================================
YEAR_PARAMS = {
    # nam: (gia_dau_brent_usd, chi_phi_pin_usd_kwh, ty_le_lam_phat,
    #        toc_do_tang_gdp, tro_cap_xe_dien_trieu_vnd, ty_gia_usd_vnd)
    2015: (53.0, 350, 0.063, 0.068, 0,  22450),
    2016: (45.0, 270, 0.027, 0.062, 0,  22340),
    2017: (54.0, 209, 0.035, 0.068, 0,  22695),
    2018: (71.0, 176, 0.035, 0.070, 0,  23174),
    2019: (64.0, 156, 0.028, 0.070, 0,  23222),
    2020: (43.0, 137, 0.032, 0.029, 15, 23200),
    2021: (71.0, 118, 0.018, 0.026, 20, 22750),
    2022: (101.0, 102, 0.032, 0.080, 30, 23600),
    2023: (83.0,  99, 0.032, 0.050, 35, 24100),
    2024: (80.0,  85, 0.040, 0.068, 50, 25000),
}

# =====================================================================
# ĐỊNH NGHĨA THƯƠNG HIỆU XE XĂNG
# =====================================================================
XE_XANG_BRANDS = {
    'Toyota': {
        'tier': 'standard', 'xuat_xu': 'Nhat Ban',
        'models': {
            'Pho thong': ['Wigo', 'Vios', 'Yaris'],
            'Trung cap': ['Corolla Cross', 'C-HR', 'Rush'],
            'Cao cap':   ['Camry', 'Fortuner'],
            'Sieu sang': ['Land Cruiser', 'Alphard'],
        }
    },
    'Honda': {
        'tier': 'standard', 'xuat_xu': 'Nhat Ban',
        'models': {
            'Pho thong': ['Brio', 'City'],
            'Trung cap': ['HR-V', 'CR-V', 'Civic'],
            'Cao cap':   ['Accord', 'Pilot'],
            'Sieu sang': ['Legend'],
        }
    },
    'Hyundai': {
        'tier': 'standard', 'xuat_xu': 'Han Quoc',
        'models': {
            'Pho thong': ['Grand i10', 'Accent'],
            'Trung cap': ['Elantra', 'Creta', 'Tucson'],
            'Cao cap':   ['Santa Fe', 'Palisade'],
            'Sieu sang': ['Genesis G80'],
        }
    },
    'Mazda': {
        'tier': 'standard', 'xuat_xu': 'Nhat Ban',
        'models': {
            'Pho thong': ['Mazda2'],
            'Trung cap': ['Mazda3', 'CX-3', 'CX-5'],
            'Cao cap':   ['Mazda6', 'CX-8'],
            'Sieu sang': ['CX-90'],
        }
    },
    'KIA': {
        'tier': 'economy', 'xuat_xu': 'Han Quoc',
        'models': {
            'Pho thong': ['Morning', 'Soluto'],
            'Trung cap': ['K3', 'Sportage', 'Seltos'],
            'Cao cap':   ['Sorento', 'Carnival'],
            'Sieu sang': ['Stinger'],
        }
    },
    'Mercedes': {
        'tier': 'luxury', 'xuat_xu': 'Duc',
        'models': {
            'Pho thong': ['A-Class'],
            'Trung cap': ['C-Class'],
            'Cao cap':   ['E-Class', 'GLC'],
            'Sieu sang': ['S-Class', 'G-Class'],
        }
    },
    'BMW': {
        'tier': 'luxury', 'xuat_xu': 'Duc',
        'models': {
            'Pho thong': ['Series 1'],
            'Trung cap': ['Series 3', 'X1'],
            'Cao cap':   ['Series 5', 'X3'],
            'Sieu sang': ['Series 7', 'X7'],
        }
    },
    'VinFast': {
        'tier': 'standard', 'xuat_xu': 'Viet Nam',
        'models': {
            'Pho thong': [],
            'Trung cap': ['Lux A2.0'],
            'Cao cap':   ['Lux SA2.0'],
            'Sieu sang': [],
        }
    },
}

# =====================================================================
# ĐỊNH NGHĨA THƯƠNG HIỆU XE ĐIỆN
# =====================================================================
XE_DIEN_BRANDS = {
    'VinFast': {
        'tier': 'standard', 'xuat_xu': 'Viet Nam',
        'models': {
            'Pho thong': ['VF3', 'VF5'],
            'Trung cap': ['VF6', 'VF7'],
            'Cao cap':   ['VF8', 'VF9'],
            'Sieu sang': ['VF Wild'],
        }
    },
    'Tesla': {
        'tier': 'premium', 'xuat_xu': 'My',
        'models': {
            'Pho thong': [],
            'Trung cap': ['Model 3'],
            'Cao cap':   ['Model Y', 'Model S'],
            'Sieu sang': ['Model X', 'Cybertruck'],
        }
    },
    'BYD': {
        'tier': 'economy', 'xuat_xu': 'Trung Quoc',
        'models': {
            'Pho thong': ['Seagull', 'Dolphin'],
            'Trung cap': ['Atto 3', 'Seal'],
            'Cao cap':   ['Tang', 'Han'],
            'Sieu sang': ['Yangwang U8'],
        }
    },
    'Hyundai EV': {
        'tier': 'standard', 'xuat_xu': 'Han Quoc',
        'models': {
            'Pho thong': [],
            'Trung cap': ['Kona Electric'],
            'Cao cap':   ['Ioniq 5', 'Ioniq 6'],
            'Sieu sang': ['Ioniq 7'],
        }
    },
    'Mercedes EQ': {
        'tier': 'luxury', 'xuat_xu': 'Duc',
        'models': {
            'Pho thong': [],
            'Trung cap': ['EQA'],
            'Cao cap':   ['EQC', 'EQE'],
            'Sieu sang': ['EQS'],
        }
    },
    'BMW iSeries': {
        'tier': 'luxury', 'xuat_xu': 'Duc',
        'models': {
            'Pho thong': [],
            'Trung cap': ['i4'],
            'Cao cap':   ['iX', 'iX3'],
            'Sieu sang': ['i7'],
        }
    },
}

# =====================================================================
# GIÁ CƠ SỞ (tham chiếu năm 2020, đơn vị triệu VND)
# =====================================================================
BASE_PRICE_XANG = {
    'Pho thong': {'mean': 430,  'std': 55,   'min': 270,  'max': 620},
    'Trung cap': {'mean': 780,  'std': 120,  'min': 560,  'max': 1150},
    'Cao cap':   {'mean': 1500, 'std': 350,  'min': 900,  'max': 2600},
    'Sieu sang': {'mean': 4200, 'std': 1600, 'min': 2500, 'max': 9500},
}

BASE_PRICE_DIEN_2024 = {
    'Pho thong': {'mean': 560,  'std': 80,   'min': 370,  'max': 790},
    'Trung cap': {'mean': 960,  'std': 160,  'min': 680,  'max': 1380},
    'Cao cap':   {'mean': 1850, 'std': 420,  'min': 1200, 'max': 3200},
    'Sieu sang': {'mean': 5200, 'std': 2000, 'min': 3000, 'max': 13000},
}

# =====================================================================
# THAM SỐ KỸ THUẬT THEO PHÂN KHÚC
# =====================================================================
TECH_PARAMS_XANG = {
    'Pho thong': {
        'dung_tich_cc':  [1000, 1200, 1300, 1400, 1500],
        'hp_mean': 90,   'hp_std': 14,
        'l100_mean': 6.5,'l100_std': 0.8,
        'kg_mean': 1100, 'kg_std': 90,
        'feat_mean': 18, 'feat_std': 4,
        'seats': [4, 5],
    },
    'Trung cap': {
        'dung_tich_cc':  [1500, 1600, 1800, 2000],
        'hp_mean': 138,  'hp_std': 22,
        'l100_mean': 7.8,'l100_std': 1.1,
        'kg_mean': 1420, 'kg_std': 120,
        'feat_mean': 27, 'feat_std': 5,
        'seats': [5, 7],
    },
    'Cao cap': {
        'dung_tich_cc':  [2000, 2400, 2500, 3000],
        'hp_mean': 205,  'hp_std': 38,
        'l100_mean': 9.8,'l100_std': 1.5,
        'kg_mean': 1720, 'kg_std': 150,
        'feat_mean': 37, 'feat_std': 5,
        'seats': [5, 7],
    },
    'Sieu sang': {
        'dung_tich_cc':  [3000, 4000, 4700, 5000, 6000],
        'hp_mean': 390,  'hp_std': 85,
        'l100_mean': 13.5,'l100_std': 2.5,
        'kg_mean': 2200, 'kg_std': 200,
        'feat_mean': 50, 'feat_std': 5,
        'seats': [4, 5, 7],
    },
}

TECH_PARAMS_DIEN = {
    'Pho thong': {
        'kwh_min': 18,  'kwh_max': 46,
        'range_mean': 210, 'range_std': 45,
        'hp_mean': 100, 'hp_std': 22,
        'sac_kw': [7.4, 11, 22, 50],
        'kg_mean': 1220, 'kg_std': 100,
        'feat_mean': 22, 'feat_std': 4,
        'seats': [4, 5],
    },
    'Trung cap': {
        'kwh_min': 50,  'kwh_max': 77,
        'range_mean': 390, 'range_std': 65,
        'hp_mean': 205, 'hp_std': 38,
        'sac_kw': [50, 100, 150],
        'kg_mean': 1720, 'kg_std': 150,
        'feat_mean': 33, 'feat_std': 5,
        'seats': [5, 7],
    },
    'Cao cap': {
        'kwh_min': 75,  'kwh_max': 105,
        'range_mean': 510, 'range_std': 75,
        'hp_mean': 355, 'hp_std': 65,
        'sac_kw': [100, 150, 250],
        'kg_mean': 2050, 'kg_std': 200,
        'feat_mean': 43, 'feat_std': 5,
        'seats': [5, 7],
    },
    'Sieu sang': {
        'kwh_min': 100, 'kwh_max': 155,
        'range_mean': 620, 'range_std': 85,
        'hp_mean': 620, 'hp_std': 110,
        'sac_kw': [150, 250, 350],
        'kg_mean': 2450, 'kg_std': 210,
        'feat_mean': 57, 'feat_std': 5,
        'seats': [4, 5, 7],
    },
}

TIER_FACTOR = {
    'economy': 0.87,
    'standard': 1.00,
    'premium': 1.22,
    'luxury': 1.50,
}

BASE_HP_XANG   = {'Pho thong': 90,  'Trung cap': 130, 'Cao cap': 190, 'Sieu sang': 300}
BASE_KWH_DIEN  = {'Pho thong': 30,  'Trung cap': 60,  'Cao cap': 85,  'Sieu sang': 120}


def _calc_price_xang(year, phan_khuc, tier, hp, features, gia_dau, rng):
    bp = BASE_PRICE_XANG[phan_khuc]
    base = rng.normal(bp['mean'], bp['std'] * 0.5)
    base = float(np.clip(base, bp['min'], bp['max']))

    year_factor  = 1.04 ** (year - 2020)
    oil_factor   = 0.90 + 0.10 * (gia_dau / 75.0)
    tier_f       = TIER_FACTOR[tier]
    hp_base      = BASE_HP_XANG[phan_khuc]
    hp_factor    = 1.0 + (hp - hp_base) / hp_base * 0.14
    feat_factor  = 1.0 + (features - 20) * 0.004

    price = base * year_factor * oil_factor * tier_f * hp_factor * feat_factor
    price *= float(rng.normal(1.0, 0.05))
    return round(max(price, bp['min'] * 0.65), 1)


def _calc_price_dien(year, phan_khuc, tier, battery_kwh, features, pin_cost, tro_cap, rng):
    bp = BASE_PRICE_DIEN_2024[phan_khuc]
    base_2024 = rng.normal(bp['mean'], bp['std'] * 0.4)
    base_2024 = float(np.clip(base_2024, bp['min'], bp['max']))

    # Chi phí pin 2024 = 85 USD/kWh (baseline)
    battery_ratio = pin_cost / 85.0

    # Cấu trúc chi phí: 45% cố định + 55% phụ thuộc pin
    inflation_f   = 1.035 ** (year - 2024)
    price_ratio   = 0.45 * inflation_f + 0.55 * battery_ratio

    tier_f        = TIER_FACTOR.get(tier, 1.0)
    kwh_base      = BASE_KWH_DIEN[phan_khuc]
    kwh_factor    = 1.0 + (battery_kwh - kwh_base) / kwh_base * 0.20
    feat_factor   = 1.0 + (features - 25) * 0.003

    price = base_2024 * price_ratio * tier_f * kwh_factor * feat_factor
    price -= tro_cap  # trừ trợ cấp
    price = max(price, bp['min'] * 0.55)
    price *= float(rng.normal(1.0, 0.055))
    return round(price, 1)


def generate_vehicle_dataset(n_samples: int = 3000, random_state: int = 42) -> pd.DataFrame:
    """
    Sinh bộ dữ liệu xe Việt Nam 2015-2024.

    Returns
    -------
    pd.DataFrame với ~3000 bản ghi gồm xe xăng và xe điện.
    """
    rng = np.random.default_rng(random_state)
    years = list(YEAR_PARAMS.keys())

    # Trọng số phân bổ theo năm
    w_xang = np.array([0.09, 0.09, 0.11, 0.12, 0.12, 0.10, 0.10, 0.11, 0.10, 0.06])
    w_dien = np.array([0.01, 0.01, 0.02, 0.04, 0.06, 0.09, 0.12, 0.18, 0.22, 0.25])
    w_xang = w_xang / w_xang.sum()
    w_dien = w_dien / w_dien.sum()

    n_xang = int(n_samples * 0.60)
    n_dien = n_samples - n_xang

    records = []

    # ------------------------------------------------------------------
    # SINH XE XĂNG
    # ------------------------------------------------------------------
    brand_list_xang = list(XE_XANG_BRANDS.keys())
    for _ in range(n_xang):
        year    = int(rng.choice(years, p=w_xang))
        quarter = int(rng.integers(1, 5))
        gia_dau, pin_cost, lam_phat, gdp, tro_cap, ty_gia = YEAR_PARAMS[year]

        brand_name = str(rng.choice(brand_list_xang))
        brand_info = XE_XANG_BRANDS[brand_name]
        avail = [s for s, m in brand_info['models'].items() if len(m) > 0]
        if not avail:
            continue

        seg_w = np.array([4.0 if s == 'Pho thong'
                           else 3.0 if s == 'Trung cap'
                           else 2.0 if s == 'Cao cap'
                           else 1.0 for s in avail])
        seg_w /= seg_w.sum()
        phan_khuc  = str(rng.choice(avail, p=seg_w))
        ten_model  = str(rng.choice(brand_info['models'][phan_khuc]))

        tp = TECH_PARAMS_XANG[phan_khuc]
        dung_tich  = int(rng.choice(tp['dung_tich_cc']))
        hp         = int(max(60, rng.normal(tp['hp_mean'], tp['hp_std'])))
        l100       = round(float(max(4.0, rng.normal(tp['l100_mean'], tp['l100_std']))), 1)
        trong      = int(max(850, rng.normal(tp['kg_mean'], tp['kg_std'])))
        features   = int(np.clip(rng.normal(tp['feat_mean'], tp['feat_std']), 8, 62))
        so_cho     = int(rng.choice(tp['seats']))
        so_sao     = int(rng.choice([3, 4, 5], p=[0.20, 0.50, 0.30]))

        gia = _calc_price_xang(year, phan_khuc, brand_info['tier'], hp, features, gia_dau, rng)

        records.append({
            'nam': year, 'quy': quarter,
            'loai_xe': 'Xe xang',
            'hang_xe': brand_name, 'ten_model': ten_model,
            'phan_khuc': phan_khuc, 'xuat_xu': brand_info['xuat_xu'],
            'cong_suat_hp': hp, 'trong_luong_kg': trong,
            'so_cho_ngoi': so_cho, 'so_sao_an_toan': so_sao,
            'so_tinh_nang': features,
            # xe xăng
            'dung_tich_may_cc': dung_tich, 'muc_tieu_thu_l100km': l100,
            # xe điện (NaN)
            'dung_luong_pin_kwh': np.nan, 'pham_vi_km': np.nan, 'toc_do_sac_kw': np.nan,
            # kinh tế
            'gia_dau_brent_usd': gia_dau, 'chi_phi_pin_usd_kwh': pin_cost,
            'ty_le_lam_phat': lam_phat, 'toc_do_tang_gdp': gdp,
            'tro_cap_xe_dien_tr': 0, 'ty_gia_usd_vnd': ty_gia,
            'gia_xe_trieu_vnd': gia,
        })

    # ------------------------------------------------------------------
    # SINH XE ĐIỆN
    # ------------------------------------------------------------------
    brand_list_dien = list(XE_DIEN_BRANDS.keys())
    for _ in range(n_dien):
        year    = int(rng.choice(years, p=w_dien))
        quarter = int(rng.integers(1, 5))
        gia_dau, pin_cost, lam_phat, gdp, tro_cap, ty_gia = YEAR_PARAMS[year]

        brand_name = str(rng.choice(brand_list_dien))
        brand_info = XE_DIEN_BRANDS[brand_name]
        avail = [s for s, m in brand_info['models'].items() if len(m) > 0]
        if not avail:
            continue

        seg_w = np.array([4.0 if s == 'Pho thong'
                           else 3.0 if s == 'Trung cap'
                           else 2.0 if s == 'Cao cap'
                           else 1.0 for s in avail])
        seg_w /= seg_w.sum()
        phan_khuc  = str(rng.choice(avail, p=seg_w))
        ten_model  = str(rng.choice(brand_info['models'][phan_khuc]))

        tp = TECH_PARAMS_DIEN[phan_khuc]
        battery_kwh = round(float(rng.uniform(tp['kwh_min'], tp['kwh_max'])), 1)
        range_km    = int(max(100, rng.normal(tp['range_mean'], tp['range_std'])))
        hp          = int(max(60, rng.normal(tp['hp_mean'], tp['hp_std'])))
        sac_kw      = float(rng.choice(tp['sac_kw']))
        trong       = int(max(900, rng.normal(tp['kg_mean'], tp['kg_std'])))
        features    = int(np.clip(rng.normal(tp['feat_mean'], tp['feat_std']), 10, 65))
        so_cho      = int(rng.choice(tp['seats']))
        so_sao      = int(rng.choice([3, 4, 5], p=[0.10, 0.40, 0.50]))

        gia = _calc_price_dien(year, phan_khuc, brand_info['tier'],
                                battery_kwh, features, pin_cost, tro_cap, rng)

        records.append({
            'nam': year, 'quy': quarter,
            'loai_xe': 'Xe dien',
            'hang_xe': brand_name, 'ten_model': ten_model,
            'phan_khuc': phan_khuc, 'xuat_xu': brand_info['xuat_xu'],
            'cong_suat_hp': hp, 'trong_luong_kg': trong,
            'so_cho_ngoi': so_cho, 'so_sao_an_toan': so_sao,
            'so_tinh_nang': features,
            # xe xăng (NaN)
            'dung_tich_may_cc': np.nan, 'muc_tieu_thu_l100km': np.nan,
            # xe điện
            'dung_luong_pin_kwh': battery_kwh, 'pham_vi_km': range_km, 'toc_do_sac_kw': sac_kw,
            # kinh tế
            'gia_dau_brent_usd': gia_dau, 'chi_phi_pin_usd_kwh': pin_cost,
            'ty_le_lam_phat': lam_phat, 'toc_do_tang_gdp': gdp,
            'tro_cap_xe_dien_tr': tro_cap, 'ty_gia_usd_vnd': ty_gia,
            'gia_xe_trieu_vnd': gia,
        })

    df = pd.DataFrame(records)
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    df['gia_xe_trieu_vnd'] = df['gia_xe_trieu_vnd'].clip(lower=100)
    return df


# =====================================================================
# DỮ LIỆU DỰ BÁO KINH TẾ 2025-2030 (Kịch bản cơ sở)
# =====================================================================
FORECAST_PARAMS = {
    # nam: (gia_dau_brent, chi_phi_pin, lam_phat, gdp, tro_cap, ty_gia)
    2025: (78.0,  72, 0.038, 0.067, 40, 25500),
    2026: (76.0,  61, 0.036, 0.068, 25, 26000),
    2027: (74.0,  52, 0.035, 0.070, 15, 26500),
    2028: (73.0,  44, 0.033, 0.071,  8, 27000),
    2029: (72.0,  37, 0.032, 0.072,  3, 27500),
    2030: (71.0,  31, 0.030, 0.073,  0, 28000),
}


def get_forecast_economic_params() -> pd.DataFrame:
    """Trả về DataFrame chỉ số kinh tế dự báo 2025-2030."""
    rows = []
    for yr, (dau, pin, lp, gdp, tc, tg) in FORECAST_PARAMS.items():
        rows.append({
            'nam': yr,
            'gia_dau_brent_usd':   dau,
            'chi_phi_pin_usd_kwh': pin,
            'ty_le_lam_phat':      lp,
            'toc_do_tang_gdp':     gdp,
            'tro_cap_xe_dien_tr':  tc,
            'ty_gia_usd_vnd':      tg,
        })
    return pd.DataFrame(rows)


if __name__ == '__main__':
    out_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw')
    os.makedirs(out_dir, exist_ok=True)
    df = generate_vehicle_dataset(n_samples=3000)
    out_path = os.path.join(out_dir, 'vehicle_prices_raw.csv')
    df.to_csv(out_path, index=False, encoding='utf-8-sig')
    print(f"[OK] Da sinh {len(df)} ban ghi -> {out_path}")
    print(df.dtypes)
    print(df.describe())
