"""
Bước F1 - Tính feature theo phiên, 2005–2025.

Đầu vào (data/processed/): d1_vnindex.csv, d2_rf.csv, d3_vi_mo.csv, d4_breadth.csv
Đầu ra  : data/processed/f1_feature.csv, data/processed/f1_kiem_dinh.txt
Feature (mọi giá trị tại t chỉ dùng thông tin đến hết phiên t; biến vĩ mô đã trễ d+1 ở D3):
  Giá (Shu et al. 2024a, Bảng 2; Proposal 5.3): r_t = ln(P_t/P_(t-1)) − rf_t (thập phân)
    dd10       = sqrt(EWM_10(min(r,0)^2))
    sortino20  = EWM_20(r) / (sqrt(EWM_20(min(r,0)^2)) + 1e-6)
    sortino60  = EWM_60(r) / (sqrt(EWM_60(min(r,0)^2)) + 1e-6)
  Vĩ mô (Proposal 4.3), tính trên chuỗi đã ghép lên lịch HOSE:
    vm1_dgs2_d     = EWM_21(Δ DGS2)          vm2_slope      = EWM_10(T10Y2Y)
    vm3_slope_d    = EWM_21(Δ T10Y2Y)        vm4_vix_dl     = EWM_63(Δ ln VIX)
    vm5_vn1y_d     = EWM_21(Δ lãi suất 1 năm VN)   vm6_usdvnd_dl = EWM_21(Δ ln USD/VND)
    vm7_hsi_dl     = EWM_21(Δ ln Hang Seng)
  Breadth (Q004): br_F1 … br_F7 từ D4 (có từ 2009).
EWM đệ quy: m_t = (1 − a) m_(t−1) + a x_t, a = 1 − 0,5^(1/h), m_0 = x_0 (pandas ewm(adjust=False)).
Không z-score ở đây: z-score chỉ trên cửa sổ huấn luyện của từng lần fit.
"""
import os
import numpy as np
import pandas as pd

GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # thư mục gốc repo
OUT = os.path.join(GOC, 'data', 'processed')
EPS_SORTINO = 1e-6
HL = {'dd': 10, 'sortino': (20, 60)}


def ewm(x, halflife):
    """EWM đệ quy, chỉ dùng dữ liệu đến t; bỏ qua NaN đầu chuỗi."""
    x = np.asarray(x, float)
    a = 1.0 - 0.5 ** (1.0 / halflife)
    out = np.full_like(x, np.nan)
    m = np.nan
    for t in range(len(x)):
        if np.isnan(x[t]):
            out[t] = m
            continue
        m = x[t] if np.isnan(m) else (1.0 - a) * m + a * x[t]
        out[t] = m
    return out


def feature_gia(r_dec):
    r = np.asarray(r_dec, float)
    if np.nanmax(np.abs(r)) > 1.0:
        raise ValueError('feature_gia nhận lợi suất thập phân; |r| > 1 cho thấy chuỗi đang ở đơn vị phần trăm')
    neg2 = np.where(r < 0, r * r, np.where(np.isnan(r), np.nan, 0.0))
    out = {'dd10': np.sqrt(ewm(neg2, HL['dd']))}
    for h in HL['sortino']:
        out[f'sortino{h}'] = ewm(r, h) / (np.sqrt(ewm(neg2, h)) + EPS_SORTINO)
    return pd.DataFrame(out)


def feature_vi_mo(m):
    d = pd.DataFrame({'date': m['date']})
    d['vm1_dgs2_d'] = ewm(m['dgs2'].diff(), 21)
    d['vm2_slope'] = ewm(m['t10y2y'], 10)
    d['vm3_slope_d'] = ewm(m['t10y2y'].diff(), 21)
    d['vm4_vix_dl'] = ewm(np.log(m['vix']).diff(), 63)
    d['vm5_vn1y_d'] = ewm(m['vn1y'].diff(), 21)
    d['vm6_usdvnd_dl'] = ewm(np.log(m['usdvnd']).diff(), 21)
    d['vm7_hsi_dl'] = ewm(np.log(m['hsi']).diff(), 21)
    return d


def tinh(v, rf, m, b):
    df = v[['date', 'close']].merge(rf[['date', 'rf']], on='date')
    df['r_vuot_rf'] = np.log(df['close']).diff() - df['rf']
    df = pd.concat([df.reset_index(drop=True), feature_gia(df['r_vuot_rf'].values)], axis=1)
    df = df.merge(feature_vi_mo(m), on='date', how='left')
    br = b[['date', 'F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7']].rename(columns={f'F{k}': f'br_F{k}' for k in range(1, 8)})
    return df.merge(br, on='date', how='left')


def main():
    log = []
    v = pd.read_csv(os.path.join(OUT, 'd1_vnindex.csv'), parse_dates=['date'])
    rf = pd.read_csv(os.path.join(OUT, 'd2_rf.csv'), parse_dates=['date'])
    m = pd.read_csv(os.path.join(OUT, 'd3_vi_mo.csv'), parse_dates=['date'])
    b = pd.read_csv(os.path.join(OUT, 'd4_breadth.csv'), parse_dates=['date'])
    f = tinh(v, rf, m, b)
    assert f['date'].is_unique and f['date'].max() <= pd.Timestamp('2025-12-31')
    cols = [c for c in f.columns if c not in ('date', 'close', 'rf')]
    log.append(f'Feature: {len(f)} phiên, {f.date.min().date()} -> {f.date.max().date()}, {len(cols)} cột')
    for c in cols:
        x = f[c]
        dau = f.date[x.notna()].min()
        log.append(f'  {c}: có từ {dau.date() if pd.notna(dau) else "-"}; thiếu sau ngày đầu: '
                   f'{int(x[f.date >= dau].isna().sum()) if pd.notna(dau) else "-"}; '
                   f'trung bình {x.mean():.4g}; độ lệch chuẩn {x.std():.4g}; min {x.min():.4g}; max {x.max():.4g}')
    tr = f[(f.date >= '2006-01-01') & (f.date <= '2015-12-31')]
    gia_vm = ['dd10', 'sortino20', 'sortino60'] + [c for c in cols if c.startswith('vm')]
    log.append('Thiếu trong 2006–2015 (giá + vĩ mô): ' + str(int(tr[gia_vm].isna().sum().sum())))
    log.append('Tương quan trên 2006–2015 (chỉ mô tả):')
    log.append(tr[gia_vm].corr().round(2).to_string())
    f.to_csv(os.path.join(OUT, 'f1_feature.csv'), index=False, date_format='%Y-%m-%d', float_format='%.8g')
    open(os.path.join(OUT, 'f1_kiem_dinh.txt'), 'w', encoding='utf-8').write('\n'.join(log) + '\n')
    print('\n'.join(log))


if __name__ == '__main__':
    main()
