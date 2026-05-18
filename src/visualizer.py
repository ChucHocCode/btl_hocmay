"""
Hàm vẽ đồ thị cho toàn bộ project dự báo giá xe.
Sử dụng matplotlib + seaborn.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
import os

# Cấu hình style
plt.rcParams.update({
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 11,
    'figure.dpi': 110,
})
try:
    plt.style.use('seaborn-v0_8-whitegrid')
except Exception:
    plt.style.use('seaborn-whitegrid')

COLORS = {
    'xe_dien':  '#2196F3',
    'xe_xang':  '#FF5722',
    'accent':   '#4CAF50',
    'warning':  '#FFC107',
    'neutral':  '#9E9E9E',
}

PALETTE = [COLORS['xe_dien'], COLORS['xe_xang'], COLORS['accent'],
           COLORS['warning'], '#9C27B0', '#795548', '#607D8B']


def save_fig(fig, name: str, out_dir: str = 'results/figures'):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f'{name}.png')
    fig.savefig(path, bbox_inches='tight', dpi=150)
    return path


# =====================================================================
def plot_price_distribution(df: pd.DataFrame, ax=None, save=False):
    """Phân phối giá xe theo loại."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for i, (loai, color) in enumerate([('Xe dien', COLORS['xe_dien']),
                                         ('Xe xang', COLORS['xe_xang'])]):
        sub = df[df['loai_xe'] == loai]['gia_xe_trieu_vnd']
        axes[i].hist(sub, bins=40, color=color, alpha=0.75, edgecolor='white')
        axes[i].axvline(sub.mean(), color='red', ls='--', lw=1.5,
                         label=f'TB: {sub.mean():.0f}M')
        axes[i].axvline(sub.median(), color='orange', ls='--', lw=1.5,
                          label=f'Median: {sub.median():.0f}M')
        axes[i].set_title(f'Phân phối giá {loai}')
        axes[i].set_xlabel('Giá (triệu VND)')
        axes[i].set_ylabel('Số lượng')
        axes[i].legend()

    fig.suptitle('Phân phối giá xe điện và xe xăng (2015-2024)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    if save:
        save_fig(fig, 'price_distribution')
    return fig


def plot_price_trend_by_year(df: pd.DataFrame, save=False):
    """Xu hướng giá trung bình theo năm."""
    trend = df.groupby(['nam', 'loai_xe'])['gia_xe_trieu_vnd'].median().reset_index()

    fig, ax = plt.subplots(figsize=(12, 6))
    for loai, color in [('Xe dien', COLORS['xe_dien']), ('Xe xang', COLORS['xe_xang'])]:
        sub = trend[trend['loai_xe'] == loai]
        ax.plot(sub['nam'], sub['gia_xe_trieu_vnd'], 'o-',
                color=color, lw=2.5, ms=7, label=loai)
        for _, row in sub.iterrows():
            ax.annotate(f"{row['gia_xe_trieu_vnd']:.0f}",
                        (row['nam'], row['gia_xe_trieu_vnd']),
                        textcoords='offset points', xytext=(0, 10), fontsize=8.5)

    ax.set_title('Xu hướng Giá Trung vị theo Năm (2015–2024)', fontsize=14, fontweight='bold')
    ax.set_xlabel('Năm')
    ax.set_ylabel('Giá trung vị (triệu VND)')
    ax.legend(fontsize=11)
    ax.xaxis.set_major_locator(mtick.MultipleLocator(1))
    plt.tight_layout()
    if save:
        save_fig(fig, 'price_trend_year')
    return fig


def plot_price_by_segment(df: pd.DataFrame, save=False):
    """Box plot giá theo phân khúc và loại xe."""
    order = ['Pho thong', 'Trung cap', 'Cao cap', 'Sieu sang']
    fig, ax = plt.subplots(figsize=(13, 6))
    sns.boxplot(data=df, x='phan_khuc', y='gia_xe_trieu_vnd', hue='loai_xe',
                order=order, palette=[COLORS['xe_dien'], COLORS['xe_xang']],
                ax=ax, showfliers=True, fliersize=3)
    ax.set_title('Phân phối Giá theo Phân khúc và Loại xe', fontsize=14, fontweight='bold')
    ax.set_xlabel('Phân khúc')
    ax.set_ylabel('Giá (triệu VND)')
    ax.legend(title='Loại xe')
    plt.tight_layout()
    if save:
        save_fig(fig, 'price_by_segment')
    return fig


def plot_correlation_heatmap(df: pd.DataFrame, save=False):
    """Heatmap tương quan giữa các biến số."""
    num_cols = ['nam', 'cong_suat_hp', 'trong_luong_kg', 'so_tinh_nang',
                'so_sao_an_toan', 'gia_dau_brent_usd', 'chi_phi_pin_usd_kwh',
                'ty_le_lam_phat', 'toc_do_tang_gdp', 'ty_gia_usd_vnd',
                'tro_cap_xe_dien_tr', 'gia_xe_trieu_vnd']
    corr = df[num_cols].corr()

    fig, ax = plt.subplots(figsize=(12, 9))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdYlGn',
                center=0, vmin=-1, vmax=1, ax=ax,
                linewidths=0.5, annot_kws={'size': 8.5})
    ax.set_title('Ma trận Tương quan giữa các Biến số', fontsize=14, fontweight='bold')
    plt.tight_layout()
    if save:
        save_fig(fig, 'correlation_heatmap')
    return fig


def plot_economic_vs_price(df: pd.DataFrame, save=False):
    """Scatter giá dầu, chi phí pin vs giá xe."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Giá dầu vs giá xe xăng
    sub = df[df['loai_xe'] == 'Xe xang']
    axes[0].scatter(sub['gia_dau_brent_usd'], sub['gia_xe_trieu_vnd'],
                    alpha=0.3, s=18, color=COLORS['xe_xang'])
    m, b = np.polyfit(sub['gia_dau_brent_usd'], sub['gia_xe_trieu_vnd'], 1)
    xs = np.linspace(sub['gia_dau_brent_usd'].min(), sub['gia_dau_brent_usd'].max(), 100)
    axes[0].plot(xs, m * xs + b, 'r--', lw=2)
    axes[0].set_title('Giá Dầu vs Giá Xe Xăng')
    axes[0].set_xlabel('Giá dầu Brent (USD/thùng)')
    axes[0].set_ylabel('Giá xe (triệu VND)')

    # Chi phí pin vs giá xe điện
    sub2 = df[df['loai_xe'] == 'Xe dien']
    axes[1].scatter(sub2['chi_phi_pin_usd_kwh'], sub2['gia_xe_trieu_vnd'],
                    alpha=0.3, s=18, color=COLORS['xe_dien'])
    m2, b2 = np.polyfit(sub2['chi_phi_pin_usd_kwh'], sub2['gia_xe_trieu_vnd'], 1)
    xs2 = np.linspace(sub2['chi_phi_pin_usd_kwh'].min(), sub2['chi_phi_pin_usd_kwh'].max(), 100)
    axes[1].plot(xs2, m2 * xs2 + b2, 'b--', lw=2)
    axes[1].set_title('Chi phí Pin vs Giá Xe Điện')
    axes[1].set_xlabel('Chi phí pin (USD/kWh)')
    axes[1].set_ylabel('Giá xe (triệu VND)')

    fig.suptitle('Ảnh hưởng của Chỉ số Kinh tế đến Giá Xe', fontsize=14, fontweight='bold')
    plt.tight_layout()
    if save:
        save_fig(fig, 'economic_vs_price')
    return fig


def plot_actual_vs_predicted(y_test, y_pred, model_name: str,
                              log_transformed: bool = True, save=False):
    """Scatter thực tế vs dự báo."""
    if log_transformed:
        y_t = np.expm1(y_test)
        y_p = np.expm1(y_pred)
    else:
        y_t, y_p = y_test, y_pred

    from sklearn.metrics import r2_score
    r2 = r2_score(y_t, y_p)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Actual vs Predicted
    axes[0].scatter(y_t, y_p, alpha=0.35, s=15, color=COLORS['xe_dien'])
    lim = [min(y_t.min(), y_p.min()) * 0.9, max(y_t.max(), y_p.max()) * 1.05]
    axes[0].plot(lim, lim, 'r--', lw=2, label='Lý tưởng (y=x)')
    axes[0].set_xlabel('Giá thực tế (triệu VND)')
    axes[0].set_ylabel('Giá dự báo (triệu VND)')
    axes[0].set_title(f'Thực tế vs Dự báo — {model_name}\nR² = {r2:.4f}')
    axes[0].legend()

    # Residuals
    residuals = y_t - y_p
    axes[1].scatter(y_p, residuals, alpha=0.35, s=15, color=COLORS['xe_xang'])
    axes[1].axhline(0, color='red', ls='--', lw=1.5)
    axes[1].set_xlabel('Giá dự báo (triệu VND)')
    axes[1].set_ylabel('Phần dư (Residuals)')
    axes[1].set_title(f'Biểu đồ Phần dư — {model_name}')

    plt.tight_layout()
    if save:
        safe_name = model_name.lower().replace(' ', '_')
        save_fig(fig, f'actual_vs_pred_{safe_name}')
    return fig


def plot_model_comparison(comparison_df: pd.DataFrame, save=False):
    """Bar chart so sánh R², MAPE, RMSE các mô hình."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    models = comparison_df['Mo hinh'].tolist()
    colors = [COLORS['accent'] if i == 0 else COLORS['neutral']
              for i in range(len(models))]

    for ax, metric, title, ascending in [
        (axes[0], 'R2',   'R² (cao hơn = tốt hơn)',   False),
        (axes[1], 'MAPE', 'MAPE % (thấp hơn = tốt)', True),
        (axes[2], 'RMSE', 'RMSE (thấp hơn = tốt)',   True),
    ]:
        vals = comparison_df[metric].tolist()
        bars = ax.barh(models[::-1], vals[::-1], color=colors[::-1], edgecolor='white')
        ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=9)
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel(metric)
        ax.axvline(0, color='gray', lw=0.5)

    fig.suptitle('So sánh Hiệu năng các Mô hình Hồi quy', fontsize=14, fontweight='bold')
    plt.tight_layout()
    if save:
        save_fig(fig, 'model_comparison')
    return fig


def plot_feature_importance(model, feature_names: list,
                             model_name: str, top_n: int = 15, save=False):
    """Feature importance cho tree-based models."""
    if not hasattr(model, 'feature_importances_'):
        print(f"[WARN] {model_name} không có feature_importances_")
        return None

    imp = pd.Series(model.feature_importances_, index=feature_names)
    imp = imp.sort_values(ascending=True).tail(top_n)

    fig, ax = plt.subplots(figsize=(9, 6))
    colors_bar = [COLORS['xe_dien'] if v > imp.mean() else COLORS['neutral']
                  for v in imp.values]
    imp.plot.barh(ax=ax, color=colors_bar, edgecolor='white')
    ax.set_title(f'Top {top_n} Feature Importance — {model_name}',
                 fontsize=13, fontweight='bold')
    ax.set_xlabel('Mức độ quan trọng')
    plt.tight_layout()
    if save:
        save_fig(fig, f'feature_importance_{model_name.lower().replace(" ", "_")}')
    return fig


def plot_forecast(forecast_df: pd.DataFrame, historical_df: pd.DataFrame,
                  save=False):
    """Biểu đồ dự báo giá 2025-2030 cùng lịch sử 2015-2024."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    for ax, loai, color in [(axes[0], 'Xe dien', COLORS['xe_dien']),
                              (axes[1], 'Xe xang', COLORS['xe_xang'])]:
        # Lịch sử
        hist = historical_df[historical_df['loai_xe'] == loai].groupby(
            'nam')['gia_xe_trieu_vnd'].median().reset_index()
        ax.plot(hist['nam'], hist['gia_xe_trieu_vnd'], 'o-',
                color=color, lw=2.5, ms=6, label='Lịch sử (thực tế)')

        # Dự báo
        fore = forecast_df[forecast_df['loai_xe'] == loai]
        if not fore.empty:
            ax.plot(fore['nam'], fore['gia_du_bao'], 's--',
                    color=color, lw=2, ms=6, alpha=0.85, label='Dự báo')
            if 'ci_lower' in fore.columns:
                ax.fill_between(fore['nam'], fore['ci_lower'], fore['ci_upper'],
                                 alpha=0.15, color=color, label='Khoảng tin cậy 90%')

        ax.axvline(2024.5, color='gray', ls=':', lw=1.5)
        ax.set_title(f'Dự báo Giá — {loai}', fontsize=13, fontweight='bold')
        ax.set_xlabel('Năm')
        ax.set_ylabel('Giá trung vị (triệu VND)')
        ax.legend(fontsize=9)
        ax.xaxis.set_major_locator(mtick.MultipleLocator(1))

    fig.suptitle('Dự báo Xu hướng Giá Xe 2025–2030', fontsize=14, fontweight='bold')
    plt.tight_layout()
    if save:
        save_fig(fig, 'forecast_2025_2030')
    return fig


def plot_ev_vs_gasoline_gap(historical_df: pd.DataFrame,
                             forecast_df: pd.DataFrame, save=False):
    """Biểu đồ khoảng cách giá xe điện vs xe xăng qua các năm."""
    # Lịch sử
    pivot = historical_df.groupby(['nam', 'loai_xe'])['gia_xe_trieu_vnd'].median().unstack()
    pivot.columns = [c.replace(' ', '_') for c in pivot.columns]
    pivot['gap'] = pivot.get('Xe_dien', 0) - pivot.get('Xe_xang', 0)

    # Dự báo (nếu có cả 2 loại)
    if not forecast_df.empty:
        fp = forecast_df.groupby(['nam', 'loai_xe'])['gia_du_bao'].mean().unstack()
        fp.columns = [c.replace(' ', '_') for c in fp.columns]
        if 'Xe_dien' in fp.columns and 'Xe_xang' in fp.columns:
            fp['gap'] = fp['Xe_dien'] - fp['Xe_xang']
        else:
            fp['gap'] = np.nan

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(pivot.index, pivot['gap'], color=[
        COLORS['xe_dien'] if g > 0 else COLORS['xe_xang'] for g in pivot['gap']
    ], alpha=0.7, label='Chênh lệch lịch sử')

    if not forecast_df.empty and 'gap' in fp.columns:
        ax.bar(fp.index, fp['gap'], color=COLORS['accent'], alpha=0.6,
               label='Chênh lệch dự báo', hatch='///')

    ax.axhline(0, color='black', lw=1.5)
    ax.set_title('Chênh lệch Giá Xe Điện – Xe Xăng theo Năm\n(>0: EV đắt hơn, <0: EV rẻ hơn)',
                  fontsize=13, fontweight='bold')
    ax.set_xlabel('Năm')
    ax.set_ylabel('Chênh lệch giá (triệu VND)')
    ax.legend()
    plt.tight_layout()
    if save:
        save_fig(fig, 'ev_vs_gasoline_gap')
    return fig
