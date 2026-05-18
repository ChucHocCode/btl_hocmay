"""
main.py — Pipeline: sinh dữ liệu → EDA → huấn luyện → đánh giá → dự báo.
Chạy: python main.py

Kết quả in ra terminal. Toàn bộ biểu đồ xuất hiện cùng lúc ở 3 cửa sổ:
  Figure 1 — EDA: xu hướng & phân phối giá
  Figure 2 — Mô hình: so sánh + dự báo vs thực tế + feature importance
  Figure 3 — Dự báo 2025-2030 + phân tích chênh lệch EV/Xăng
"""
import sys, os, warnings
sys.path.insert(0, os.path.dirname(__file__))
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

# --- Cấu hình matplotlib ---
import matplotlib
try:
    matplotlib.use('TkAgg')
except Exception:
    try:
        matplotlib.use('Qt5Agg')
    except Exception:
        pass

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns

try:
    plt.style.use('seaborn-v0_8-whitegrid')
except Exception:
    plt.style.use('seaborn-whitegrid')
plt.rcParams.update({'figure.dpi': 100, 'font.size': 10, 'axes.titlesize': 11})

from src.data_generator import generate_vehicle_dataset, get_forecast_economic_params
from src.preprocessor   import preprocess, feature_engineering, get_feature_columns
from src.models         import (train_linear_regression, train_polynomial_regression,
                                  train_ridge, train_lasso, train_elasticnet,
                                  train_random_forest, train_gradient_boosting,
                                  save_model, MODEL_DISPLAY_NAMES)
from src.evaluator      import evaluate_model, build_comparison_table, rank_models
from sklearn.metrics    import r2_score

BLUE   = '#2196F3'
ORANGE = '#FF5722'
GREEN  = '#4CAF50'
GRAY   = '#BDBDBD'


def _sep(c='=', w=72): print(c * w)
def _header(t):
    _sep(); pad = (70 - len(t)) // 2
    print(' ' * pad + t); _sep()


# ======================================================================
def main():
    os.makedirs('data/raw',        exist_ok=True)
    os.makedirs('results',         exist_ok=True)
    os.makedirs('results/figures', exist_ok=True)
    os.makedirs('models/saved',    exist_ok=True)

    _header('DỰ BÁO GIÁ XE ĐIỆN & XE XĂNG — MÔ HÌNH HỒI QUY')

    # ==================================================================
    # 1. SINH DỮ LIỆU
    # ==================================================================
    print('\n[1/6]  Sinh dữ liệu')
    _sep('-')
    df = generate_vehicle_dataset(n_samples=3000, random_state=42)
    df.to_csv('data/raw/vehicle_prices_raw.csv', index=False, encoding='utf-8-sig')
    n_ev  = (df['loai_xe'] == 'Xe dien').sum()
    n_gas = (df['loai_xe'] == 'Xe xang').sum()
    print(f'  Tổng bản ghi : {len(df):,} | Xe điện: {n_ev} ({n_ev/len(df)*100:.0f}%) '
          f'| Xe xăng: {n_gas} ({n_gas/len(df)*100:.0f}%)')
    print(f'  Khoảng thời gian : {df["nam"].min()}–{df["nam"].max()} '
          f'| Đặc trưng thô : {df.shape[1]}')

    # ==================================================================
    # 2. EDA
    # ==================================================================
    print('\n[2/6]  Phân tích khám phá (EDA)')
    _sep('-')

    stats = df.groupby(['loai_xe', 'phan_khuc'])['gia_xe_trieu_vnd'].agg(
        ['count', 'mean', 'median', 'min', 'max']
    ).round(1)
    stats.columns = ['N', 'TB', 'Median', 'Min', 'Max']
    print('\n  Thống kê giá theo loại xe & phân khúc (triệu VND):')
    print(stats.to_string())

    pivot_yr = df.groupby(['nam', 'loai_xe'])['gia_xe_trieu_vnd'].median().unstack()
    pivot_yr.columns.name = None
    pivot_yr = pivot_yr.round(0).astype(int)
    if 'Xe dien' in pivot_yr.columns and 'Xe xang' in pivot_yr.columns:
        pivot_yr['Chênh lệch (EV-Xăng)'] = pivot_yr['Xe dien'] - pivot_yr['Xe xang']
    print('\n  Giá trung vị theo năm (triệu VND):')
    print(pivot_yr.to_string())

    corr_cols = ['cong_suat_hp', 'so_tinh_nang', 'trong_luong_kg',
                 'gia_dau_brent_usd', 'chi_phi_pin_usd_kwh',
                 'tro_cap_xe_dien_tr', 'nam', 'ty_gia_usd_vnd',
                 'ty_le_lam_phat', 'gia_xe_trieu_vnd']
    corr = df[corr_cols].corr()
    corr_target = corr['gia_xe_trieu_vnd'].drop('gia_xe_trieu_vnd').sort_values(
        key=abs, ascending=False)
    print('\n  Tương quan với giá xe (|r|, giảm dần):')
    for var, val in corr_target.items():
        bar = '█' * int(abs(val) * 25)
        print(f'    {var:28s}  {val:+.3f}  {bar}')

    # ==================================================================
    # 3. TIỀN XỬ LÝ
    # ==================================================================
    print('\n[3/6]  Tiền xử lý & Feature Engineering')
    _sep('-')
    X_train, X_test, y_train, y_test, scaler, feat_names = preprocess(df, test_size=0.2)
    print(f'  Train: {X_train.shape[0]} mẫu | Test: {X_test.shape[0]} mẫu '
          f'| {len(feat_names)} đặc trưng | Log-transform: YES')

    # ==================================================================
    # 4. HUẤN LUYỆN
    # ==================================================================
    print('\n[4/6]  Huấn luyện 7 mô hình')
    _sep('-')
    print(f'  {"Mô hình":<32} {"R²":>7} {"MAPE%":>7} {"MAE(M)":>9} {"RMSE(M)":>9}')
    print('  ' + '-' * 66)

    models_to_train = [
        ('linear',            lambda: train_linear_regression(X_train, y_train)),
        ('poly2',             lambda: train_polynomial_regression(X_train, y_train, degree=2)),
        ('ridge',             lambda: train_ridge(X_train, y_train)),
        ('lasso',             lambda: train_lasso(X_train, y_train)),
        ('elasticnet',        lambda: train_elasticnet(X_train, y_train)),
        ('random_forest',     lambda: train_random_forest(X_train, y_train, fast=True)),
        ('gradient_boosting', lambda: train_gradient_boosting(X_train, y_train, fast=True)),
    ]
    trained = {}
    results = {}
    for name, fn in models_to_train:
        disp  = MODEL_DISPLAY_NAMES.get(name, name)
        model = fn()
        trained[name] = model
        m = evaluate_model(model, X_train, X_test, y_train, y_test,
                            log_transformed=True, n_features=len(feat_names))
        results[disp] = m
        star = ' ★' if m['R2'] >= 0.97 else ''
        print(f"  {disp:<32} {m['R2']:>7.4f} {m['MAPE']:>7.2f} "
              f"{m['MAE']:>9.1f} {m['RMSE']:>9.1f}{star}")
        save_model(model, name)

    # ==================================================================
    # 5. ĐÁNH GIÁ & SO SÁNH
    # ==================================================================
    print('\n[5/6]  Đánh giá & So sánh mô hình')
    _sep('-')
    comp_df = build_comparison_table(results)
    ranked  = rank_models(comp_df)
    comp_df.to_csv('results/model_comparison.csv', index=False, encoding='utf-8-sig')

    medals = {1: '🥇', 2: '🥈', 3: '🥉'}
    print(f'\n  {"Hạng":<6} {"Mô hình":<28} {"R²":>7} {"Adj.R²":>8} '
          f'{"MAE":>8} {"RMSE":>8} {"MAPE%":>7} {"Overfit":>8}')
    print('  ' + '-' * 79)
    for _, row in ranked.iterrows():
        h = int(row['Hang'])
        m = medals.get(h, '   ')
        note = '✅' if row['Overfit_gap'] < 0.02 else '⚠️ ' if row['Overfit_gap'] < 0.05 else '❌'
        print(f"  {m} {h:<3} {row['Mo hinh']:<28} {row['R2']:>7.4f} {row['Adj_R2']:>8.4f} "
              f"{row['MAE']:>8.1f} {row['RMSE']:>8.1f} {row['MAPE']:>7.2f} "
              f"{row['Overfit_gap']:>8.4f} {note}")

    best_disp = ranked.iloc[0]['Mo hinh']
    best_key  = next((k for k, v in MODEL_DISPLAY_NAMES.items() if v == best_disp), 'gradient_boosting')
    best_model_obj = trained[best_key]
    y_pred_orig = np.expm1(best_model_obj.predict(X_test))
    y_test_orig = np.expm1(y_test)

    print(f'\n  Mô hình tốt nhất: {best_disp}')
    print(f'    R²=  {r2_score(y_test_orig, y_pred_orig):.4f} | '
          f'MAE= {np.mean(np.abs(y_test_orig-y_pred_orig)):.1f}M | '
          f'MAPE= {np.mean(np.abs((y_test_orig-y_pred_orig)/y_test_orig))*100:.2f}%')

    gb = trained.get('gradient_boosting', best_model_obj)
    if hasattr(gb, 'feature_importances_'):
        imp = pd.Series(gb.feature_importances_, index=feat_names).sort_values(ascending=False)
        print('\n  Feature Importance (Gradient Boosting — top 10):')
        for feat, val in imp.head(10).items():
            bar = '█' * int(val * 300)
            print(f'    {feat:<32} {val:.4f}  {bar}')

    # ==================================================================
    # 6. DỰ BÁO 2025-2030
    # ==================================================================
    print('\n[6/6]  Dự báo xu hướng giá 2025–2030')
    _sep('-')
    econ_df = get_forecast_economic_params()

    SEGMENT_SPECS = {
        'Pho thong': {'ev':  {'hp': 100, 'kg': 1200, 'feat': 22, 'kwh': 38},
                       'gas': {'hp': 95,  'kg': 1150, 'feat': 20}},
        'Trung cap': {'ev':  {'hp': 205, 'kg': 1720, 'feat': 33, 'kwh': 65},
                       'gas': {'hp': 140, 'kg': 1420, 'feat': 28}},
        'Cao cap':   {'ev':  {'hp': 355, 'kg': 2050, 'feat': 43, 'kwh': 88},
                       'gas': {'hp': 210, 'kg': 1720, 'feat': 38}},
        'Sieu sang': {'ev':  {'hp': 620, 'kg': 2450, 'feat': 57, 'kwh': 120},
                       'gas': {'hp': 400, 'kg': 2200, 'feat': 52}},
    }
    SEG_SCORE = {'Pho thong': 1, 'Trung cap': 2, 'Cao cap': 3, 'Sieu sang': 4}
    mean_oil  = df['gia_dau_brent_usd'].mean()
    feat_cols = get_feature_columns()

    forecast_rows = []
    for loai in ['Xe dien', 'Xe xang']:
        for pk in ['Pho thong', 'Trung cap', 'Cao cap', 'Sieu sang']:
            for _, erow in econ_df.iterrows():
                year  = int(erow['nam'])
                is_ev = (loai == 'Xe dien')
                sp    = SEGMENT_SPECS[pk]['ev' if is_ev else 'gas']
                kwh   = sp.get('kwh', 0)
                tc    = float(erow['tro_cap_xe_dien_tr']) if is_ev else 0

                row_d = {
                    'nam': year, 'quy': 2,
                    'loai_xe': loai,
                    'hang_xe': 'VinFast' if is_ev else 'Toyota',
                    'ten_model': 'VF8' if is_ev else 'Corolla',
                    'phan_khuc': pk,
                    'xuat_xu': 'Viet Nam' if is_ev else 'Nhat Ban',
                    'cong_suat_hp': sp['hp'], 'trong_luong_kg': sp['kg'],
                    'so_cho_ngoi': 5, 'so_sao_an_toan': 5,
                    'so_tinh_nang': sp['feat'],
                    'dung_tich_may_cc': np.nan if is_ev else 2000,
                    'muc_tieu_thu_l100km': np.nan if is_ev else 8.0,
                    'dung_luong_pin_kwh': float(kwh) if is_ev else np.nan,
                    'pham_vi_km': 400 if is_ev else np.nan,
                    'toc_do_sac_kw': 100.0 if is_ev else np.nan,
                    'gia_dau_brent_usd':   float(erow['gia_dau_brent_usd']),
                    'chi_phi_pin_usd_kwh': float(erow['chi_phi_pin_usd_kwh']),
                    'ty_le_lam_phat':      float(erow['ty_le_lam_phat']),
                    'toc_do_tang_gdp':     float(erow['toc_do_tang_gdp']),
                    'tro_cap_xe_dien_tr':  tc,
                    'ty_gia_usd_vnd':      float(erow['ty_gia_usd_vnd']),
                    'gia_xe_trieu_vnd': 0,
                }
                tmp_df = feature_engineering(pd.DataFrame([row_d]))
                X_f    = scaler.transform(tmp_df[feat_cols].fillna(0).values)
                price  = float(np.expm1(gb.predict(X_f)[0]))
                forecast_rows.append({
                    'nam': year, 'loai_xe': loai, 'phan_khuc': pk,
                    'gia_du_bao': round(price, 1),
                    'ci_lower':   round(price * 0.92, 1),
                    'ci_upper':   round(price * 1.08, 1),
                })

    forecast_df = pd.DataFrame(forecast_rows)
    forecast_df.to_csv('results/forecast_2025_2030.csv', index=False, encoding='utf-8-sig')

    for loai in ['Xe dien', 'Xe xang']:
        print(f'\n  Dự báo {loai.upper()} (triệu VND):')
        piv = forecast_df[forecast_df['loai_xe'] == loai].pivot_table(
            values='gia_du_bao', index='phan_khuc', columns='nam'
        ).round(0).astype(int)
        piv.index.name = 'Phân khúc'; piv.columns.name = None
        print(piv.to_string())

    print('\n  Chênh lệch EV – Xe Xăng (âm = EV rẻ hơn):')
    ev_p  = forecast_df[forecast_df['loai_xe']=='Xe dien'].pivot_table(
        values='gia_du_bao', index='phan_khuc', columns='nam').round(0)
    gas_p = forecast_df[forecast_df['loai_xe']=='Xe xang'].pivot_table(
        values='gia_du_bao', index='phan_khuc', columns='nam').round(0)
    diff  = (ev_p - gas_p).round(0).astype(int)
    diff.index.name = 'Phân khúc'; diff.columns.name = None
    print(diff.to_string())
    print()
    for pk in ['Pho thong', 'Trung cap']:
        if pk not in diff.index:
            continue
        neg = [str(yr) for yr in diff.columns if diff.loc[pk, yr] < 0]
        if neg:
            print(f'  ✅  {pk}: EV rẻ hơn xe xăng từ năm {neg[0]}')
        else:
            yr_min = diff.loc[pk].abs().idxmin()
            print(f'  ⚠️   {pk}: Chênh lệch nhỏ nhất vào {yr_min} ({diff.loc[pk, yr_min]:+d}M)')

    # ==================================================================
    # VẼ TẤT CẢ BIỂU ĐỒ — 3 cửa sổ, hiện cùng lúc
    # ==================================================================
    _fig1 = _draw_eda(df, corr, corr_target)
    _fig2 = _draw_models(ranked, comp_df, y_test_orig, y_pred_orig, gb, feat_names)
    _fig3 = _draw_forecast(df, forecast_df, diff)

    # Hiện tất cả cùng lúc
    for fig in [_fig1, _fig2, _fig3]:
        try:
            plt.figure(fig.number)
            plt.show(block=False)
            plt.pause(0.05)
        except Exception:
            n = [_fig1, _fig2, _fig3].index(fig) + 1
            p = f'results/figures/figure_{n}.png'
            fig.savefig(p, bbox_inches='tight', dpi=130)
            print(f'  [Đồ thị lưu → {p}]')

    # Kết luận
    _sep()
    print('  KẾT LUẬN')
    _sep()
    best_r = ranked.iloc[0]
    print(f"""
  Mô hình tốt nhất : {best_r['Mo hinh']}
    R²   = {best_r['R2']:.4f}  (giải thích {best_r['R2']*100:.1f}% phương sai)
    MAE  = {best_r['MAE']:.1f} triệu VND  |  MAPE = {best_r['MAPE']:.2f}%
    RMSE = {best_r['RMSE']:.1f} triệu VND |  Overfit gap = {best_r['Overfit_gap']:.4f}

  Phát hiện chính:
    1. Gradient Boosting & Random Forest vượt trội nhờ bắt quan hệ phi tuyến
    2. Ridge/Lasso/ElasticNet ổn định hơn Linear nhờ regularization
    3. Phân khúc & công suất HP là 2 yếu tố quyết định giá nhất
    4. Chi phí pin giảm đang kéo giá EV tiếp cận xe xăng tại phổ thông/trung cấp
    5. Trợ cấp nhà nước dự kiến hết vào 2030, pin rẻ là động lực chính
""")
    _sep()
    input('\n  Nhấn ENTER để đóng biểu đồ và thoát...\n')
    plt.close('all')


# ======================================================================
# CÁC HÀM VẼ BIỂU ĐỒ
# ======================================================================

def _draw_eda(df, corr, corr_target):
    """Figure 1 — EDA: 4 biểu đồ trực tiếp liên quan xu hướng giá."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('PHÂN TÍCH DỮ LIỆU (EDA) — Thị trường Xe Việt Nam 2015–2024',
                  fontsize=13, fontweight='bold')

    # [0,0] Xu hướng giá trung vị theo năm
    ax = axes[0, 0]
    trend = df.groupby(['nam', 'loai_xe'])['gia_xe_trieu_vnd'].agg(
        ['median', lambda x: x.quantile(0.25), lambda x: x.quantile(0.75)]
    ).reset_index()
    trend.columns = ['nam', 'loai_xe', 'med', 'q25', 'q75']
    for loai, c in [('Xe dien', BLUE), ('Xe xang', ORANGE)]:
        s = trend[trend['loai_xe'] == loai]
        ax.plot(s['nam'], s['med'], 'o-', color=c, lw=2.5, ms=6, label=loai)
        ax.fill_between(s['nam'], s['q25'], s['q75'], alpha=0.12, color=c)
        for _, r in s.iterrows():
            ax.annotate(f"{r['med']:.0f}", (r['nam'], r['med']),
                        textcoords='offset points', xytext=(0, 8), fontsize=7.5, color=c)
    ax.set_title('Xu hướng Giá Trung vị theo Năm', fontweight='bold')
    ax.set_xlabel('Năm'); ax.set_ylabel('Triệu VND')
    ax.legend(); ax.xaxis.set_major_locator(mtick.MultipleLocator(1))
    ax.tick_params(axis='x', rotation=45)

    # [0,1] Phân phối giá (histogram overlay)
    ax = axes[0, 1]
    for loai, c in [('Xe dien', BLUE), ('Xe xang', ORANGE)]:
        sub = df[df['loai_xe'] == loai]['gia_xe_trieu_vnd']
        ax.hist(sub, bins=50, color=c, alpha=0.55, edgecolor='none', label=loai,
                density=True)
        ax.axvline(sub.median(), color=c, ls='--', lw=2)
    ax.set_title('Phân phối Giá (Mật độ)', fontweight='bold')
    ax.set_xlabel('Giá (triệu VND)'); ax.set_ylabel('Mật độ')
    ax.legend()

    # [1,0] Giá theo phân khúc (box plot)
    ax = axes[1, 0]
    order = ['Pho thong', 'Trung cap', 'Cao cap', 'Sieu sang']
    sns.boxplot(data=df, x='phan_khuc', y='gia_xe_trieu_vnd', hue='loai_xe',
                order=order, palette={'Xe dien': BLUE, 'Xe xang': ORANGE},
                ax=ax, showfliers=True, fliersize=2, linewidth=1)
    ax.set_title('Giá theo Phân khúc & Loại xe', fontweight='bold')
    ax.set_xlabel('Phân khúc'); ax.set_ylabel('Triệu VND')
    ax.tick_params(axis='x', rotation=10)

    # [1,1] Tốc độ thay đổi giá hàng năm (YoY %)
    ax = axes[1, 1]
    pivot = df.groupby(['nam', 'loai_xe'])['gia_xe_trieu_vnd'].median().unstack()
    for loai, c, off in [('Xe dien', BLUE, -0.2), ('Xe xang', ORANGE, 0.2)]:
        if loai not in pivot.columns:
            continue
        yoy = pivot[loai].pct_change() * 100
        ax.bar(yoy.index + off, yoy.values, width=0.38, color=c, alpha=0.75, label=loai)
    ax.axhline(0, color='black', lw=1.2)
    ax.set_title('Tốc độ Thay đổi Giá Hàng năm (YoY %)', fontweight='bold')
    ax.set_xlabel('Năm'); ax.set_ylabel('% so với năm trước')
    ax.legend(); ax.xaxis.set_major_locator(mtick.MultipleLocator(1))
    ax.tick_params(axis='x', rotation=45)

    plt.tight_layout()
    return fig


def _draw_models(ranked, comp_df, y_test_orig, y_pred_orig, gb, feat_names):
    """Figure 2 — So sánh mô hình + Actual vs Predicted + Feature Importance."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('ĐÁNH GIÁ MÔ HÌNH HỒI QUY', fontsize=13, fontweight='bold')

    mdl_names = comp_df['Mo hinh'].tolist()
    col_bars  = [GREEN if i == 0 else GRAY for i in range(len(mdl_names))]

    # [0,0] So sánh R²
    ax = axes[0, 0]
    vals = comp_df['R2'].tolist()
    bars = ax.barh(mdl_names[::-1], vals[::-1], color=col_bars[::-1], edgecolor='white')
    ax.bar_label(bars, fmt='%.4f', padding=3, fontsize=9)
    ax.set_title('R² trên tập Test (cao hơn = tốt hơn)', fontweight='bold')
    ax.set_xlabel('R²'); ax.set_xlim(0.93, 1.0)
    ax.axvline(0.97, color='red', ls=':', lw=1.5, label='R²=0.97')
    ax.legend(fontsize=9)

    # [0,1] So sánh MAPE & RMSE (dual axis)
    ax = axes[0, 1]
    x = range(len(mdl_names))
    ax2 = ax.twinx()
    ax.bar(x, comp_df['MAPE'].tolist(), width=0.4, align='edge',
            color=BLUE, alpha=0.7, label='MAPE %')
    ax2.bar([i + 0.4 for i in x], comp_df['RMSE'].tolist(), width=0.4, align='edge',
             color=ORANGE, alpha=0.7, label='RMSE (M)')
    ax.set_xticks(list(x))
    ax.set_xticklabels([n.replace(' ', '\n') for n in mdl_names],
                        fontsize=8, rotation=0)
    ax.set_ylabel('MAPE (%)', color=BLUE)
    ax2.set_ylabel('RMSE (triệu VND)', color=ORANGE)
    ax.set_title('MAPE % và RMSE theo Mô hình', fontweight='bold')
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=9)

    # [1,0] Actual vs Predicted (mô hình tốt nhất)
    ax = axes[1, 0]
    best_name = ranked.iloc[0]['Mo hinh']
    ax.scatter(y_test_orig, y_pred_orig, alpha=0.35, s=14, color=BLUE)
    lim = [y_test_orig.min() * 0.9, y_test_orig.max() * 1.05]
    ax.plot(lim, lim, 'r--', lw=2, label='Lý tưởng (y=x)')
    r2_val = r2_score(y_test_orig, y_pred_orig)
    ax.set_title(f'Giá Thực tế vs Dự báo — {best_name}\nR² = {r2_val:.4f}',
                  fontweight='bold')
    ax.set_xlabel('Giá thực tế (triệu VND)')
    ax.set_ylabel('Giá dự báo (triệu VND)')
    ax.legend()

    # [1,1] Feature Importance (top 12)
    ax = axes[1, 1]
    if hasattr(gb, 'feature_importances_'):
        imp = pd.Series(gb.feature_importances_, index=feat_names).sort_values(ascending=True).tail(12)
        imp.plot.barh(ax=ax,
                       color=[GREEN if v > imp.mean() else GRAY for v in imp],
                       edgecolor='white')
        ax.axvline(imp.mean(), color='red', ls='--', lw=1.5, label=f'Mean={imp.mean():.4f}')
        ax.set_title('Feature Importance — Gradient Boosting (Top 12)', fontweight='bold')
        ax.set_xlabel('Mức độ quan trọng')
        ax.legend(fontsize=9)
    else:
        ax.text(0.5, 0.5, 'Không có feature_importances_',
                ha='center', va='center', transform=ax.transAxes)

    plt.tight_layout()
    return fig


def _draw_forecast(df, forecast_df, diff):
    """Figure 3 — Dự báo 2025-2030 + chênh lệch EV/Xăng."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('DỰ BÁO XU HƯỚNG GIÁ XE ĐIỆN & XE XĂNG 2025–2030',
                  fontsize=13, fontweight='bold')

    c_ev  = {'Pho thong': '#1565C0', 'Trung cap': '#1976D2',
              'Cao cap': '#42A5F5',   'Sieu sang': '#90CAF9'}
    c_gas = {'Pho thong': '#BF360C', 'Trung cap': '#E64A19',
              'Cao cap': '#FF7043',   'Sieu sang': '#FFAB91'}

    # [0,0] Dự báo xe điện theo phân khúc
    ax = axes[0, 0]
    for pk in ['Pho thong', 'Trung cap', 'Cao cap', 'Sieu sang']:
        hist = df[(df['loai_xe']=='Xe dien') & (df['phan_khuc']==pk)
                  ].groupby('nam')['gia_xe_trieu_vnd'].median()
        fore = forecast_df[(forecast_df['loai_xe']=='Xe dien') &
                            (forecast_df['phan_khuc']==pk)]
        if hist.empty:
            continue
        c = c_ev[pk]
        ax.plot(hist.index, hist.values, 'o-', color=c, lw=2, ms=5)
        ax.plot(fore['nam'], fore['gia_du_bao'], 's--', color=c, lw=2, ms=5, label=pk)
        ax.fill_between(fore['nam'], fore['ci_lower'], fore['ci_upper'],
                         alpha=0.1, color=c)
    ax.axvline(2024.5, color='gray', ls=':', lw=1.5)
    ax.set_title('Dự báo Giá Xe ĐIỆN theo Phân khúc', fontweight='bold')
    ax.set_xlabel('Năm'); ax.set_ylabel('Triệu VND')
    ax.legend(title='Phân khúc', fontsize=8)
    ax.xaxis.set_major_locator(mtick.MultipleLocator(1))
    ax.tick_params(axis='x', rotation=45)

    # [0,1] Dự báo xe xăng theo phân khúc
    ax = axes[0, 1]
    for pk in ['Pho thong', 'Trung cap', 'Cao cap', 'Sieu sang']:
        hist = df[(df['loai_xe']=='Xe xang') & (df['phan_khuc']==pk)
                  ].groupby('nam')['gia_xe_trieu_vnd'].median()
        fore = forecast_df[(forecast_df['loai_xe']=='Xe xang') &
                            (forecast_df['phan_khuc']==pk)]
        c = c_gas[pk]
        ax.plot(hist.index, hist.values, 'o-', color=c, lw=2, ms=5)
        ax.plot(fore['nam'], fore['gia_du_bao'], 's--', color=c, lw=2, ms=5, label=pk)
        ax.fill_between(fore['nam'], fore['ci_lower'], fore['ci_upper'],
                         alpha=0.1, color=c)
    ax.axvline(2024.5, color='gray', ls=':', lw=1.5)
    ax.set_title('Dự báo Giá Xe XĂNG theo Phân khúc', fontweight='bold')
    ax.set_xlabel('Năm'); ax.set_ylabel('Triệu VND')
    ax.legend(title='Phân khúc', fontsize=8)
    ax.xaxis.set_major_locator(mtick.MultipleLocator(1))
    ax.tick_params(axis='x', rotation=45)

    # [1,0] So sánh EV vs Xăng tại phổ thông + trung cấp
    ax = axes[1, 0]
    for pk, ls_hist, ls_fore in [('Pho thong', 'o-', 's--'), ('Trung cap', 'D-', '^--')]:
        for loai, c in [('Xe dien', BLUE), ('Xe xang', ORANGE)]:
            hist = df[(df['loai_xe']==loai) & (df['phan_khuc']==pk)
                      ].groupby('nam')['gia_xe_trieu_vnd'].median()
            fore = forecast_df[(forecast_df['loai_xe']==loai) &
                                (forecast_df['phan_khuc']==pk)]
            label = f'{loai} — {pk}'
            ax.plot(hist.index, hist.values, ls_hist, color=c,
                    lw=2, ms=5, alpha=0.9 if pk=='Pho thong' else 0.55,
                    label=label)
            ax.plot(fore['nam'], fore['gia_du_bao'], ls_fore, color=c,
                    lw=2, ms=5, alpha=0.9 if pk=='Pho thong' else 0.55)
    ax.axvline(2024.5, color='gray', ls=':', lw=1.5)
    ax.set_title('So sánh EV vs Xăng (Phổ thông & Trung cấp)\nĐiểm cắt = EV ngang giá xăng',
                  fontweight='bold')
    ax.set_xlabel('Năm'); ax.set_ylabel('Triệu VND')
    ax.legend(fontsize=7.5)
    ax.xaxis.set_major_locator(mtick.MultipleLocator(1))
    ax.tick_params(axis='x', rotation=45)

    # [1,1] Chênh lệch thu hẹp (EV - Xăng)
    ax = axes[1, 1]
    all_yrs_hist = sorted(df['nam'].unique())
    all_yrs_fore = sorted(forecast_df['nam'].unique())
    colors_pk = {'Pho thong': '#1565C0', 'Trung cap': '#2E7D32', 'Cao cap': '#BF360C'}
    for pk in ['Pho thong', 'Trung cap', 'Cao cap']:
        gaps_h, gaps_f = [], []
        for yr in all_yrs_hist:
            ev  = df[(df['loai_xe']=='Xe dien') & (df['phan_khuc']==pk) &
                      (df['nam']==yr)]['gia_xe_trieu_vnd'].median()
            gas = df[(df['loai_xe']=='Xe xang') & (df['phan_khuc']==pk) &
                      (df['nam']==yr)]['gia_xe_trieu_vnd'].median()
            gaps_h.append(ev - gas if not (pd.isna(ev) or pd.isna(gas)) else np.nan)
        for yr in all_yrs_fore:
            ef = forecast_df[(forecast_df['loai_xe']=='Xe dien') &
                              (forecast_df['phan_khuc']==pk) &
                              (forecast_df['nam']==yr)]['gia_du_bao'].values
            gf = forecast_df[(forecast_df['loai_xe']=='Xe xang') &
                              (forecast_df['phan_khuc']==pk) &
                              (forecast_df['nam']==yr)]['gia_du_bao'].values
            gaps_f.append(ef[0] - gf[0] if (len(ef)>0 and len(gf)>0) else np.nan)
        c = colors_pk[pk]
        ax.plot(all_yrs_hist, gaps_h, 'o-', color=c, lw=2)
        ax.plot(all_yrs_fore, gaps_f, 's--', color=c, lw=2, label=pk)
    ax.axhline(0, color='black', lw=2, label='Ngang bằng (gap=0)')
    ax.axvline(2024.5, color='gray', ls=':', lw=1.5)
    ax.set_title('Chênh lệch Giá EV – Xe Xăng 2015–2030\n(< 0: EV rẻ hơn)',
                  fontweight='bold')
    ax.set_xlabel('Năm'); ax.set_ylabel('Chênh lệch (triệu VND)')
    ax.legend(fontsize=9)
    ax.xaxis.set_major_locator(mtick.MultipleLocator(1))
    ax.tick_params(axis='x', rotation=45)

    plt.tight_layout()
    return fig


if __name__ == '__main__':
    main()
