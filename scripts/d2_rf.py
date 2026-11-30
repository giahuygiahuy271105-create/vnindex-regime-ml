"""
D2 - Lãi suất phi rủi ro theo phiên giao dịch, 2005–2025.

Đầu vào (data/raw/):
  lai_suat_co_ban_nhnn_2005_2008.csv       lãi suất cơ bản NHNN theo ngày hiệu lực (dùng đến 29/06/2007)
  Vietnam_Rf_1Y_Daily_2010_2025_GMT7.xlsx  TVC:VN01Y, sheet Full_History_1Y (dùng từ 02/07/2007)
  data/processed/d1_vnindex.csv            lịch giao dịch (đầu ra D1)
Đầu ra (data/processed/):
  d2_rf.csv          date, nguon, y_pct, y_ngay_quan_sat, tuoi_ngay, cu_qua_5_ngay, y_truoc_pct, so_ngay, rf
  d2_kiem_dinh.txt
Quy tắc (Proposal 4.2):
  - y_pct(t) = lãi suất cơ bản có hiệu lực tại t nếu t <= 29/06/2007; ngược lại = VN01Y quan sát gần nhất có ngày <= t.
  - Không look-ahead: rf(t) = y(t-1)/100 * (số ngày lịch từ phiên t-1 đến t)/365.
  - Không dùng dữ liệu sau 31/12/2025.
"""
import os
import numpy as np
import pandas as pd

GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # thư mục gốc repo
RAW = os.path.join(GOC, 'data', 'raw')
OUT = os.path.join(GOC, 'data', 'processed')
NGAY_CUOI = pd.Timestamp('2025-12-31')
NGAY_CUOI_LSCB = pd.Timestamp('2007-06-29')
NGAY_DAU_VN01Y = pd.Timestamp('2007-07-02')


def doc_lscb(path=os.path.join(RAW, 'lai_suat_co_ban_nhnn_2005_2008.csv')):
    d = pd.read_csv(path, parse_dates=['hieu_luc_tu'])
    d = d[['hieu_luc_tu', 'lai_suat_co_ban_pct_nam']].rename(columns={'hieu_luc_tu': 'ngay', 'lai_suat_co_ban_pct_nam': 'y'})
    return d.sort_values('ngay').reset_index(drop=True)


def doc_vn01y(path=os.path.join(RAW, 'Vietnam_Rf_1Y_Daily_2010_2025_GMT7.xlsx')):
    d = pd.read_excel(path, sheet_name='Full_History_1Y')[['Date', 'Rf_1Y_Annual_Pct']]
    d = d.rename(columns={'Date': 'ngay', 'Rf_1Y_Annual_Pct': 'y'}).dropna()
    d['ngay'] = pd.to_datetime(d['ngay'])
    d = d[d['ngay'] <= NGAY_CUOI].sort_values('ngay').reset_index(drop=True)
    assert d['ngay'].is_unique and (d['y'] > 0).all()
    return d


def lai_suat_theo_phien(cal, lscb, vn01y):
    """y_pct tại mỗi phiên t: chỉ dùng quan sát có ngày <= t."""
    cal = pd.DataFrame({'date': pd.DatetimeIndex(cal)}).sort_values('date')
    a = pd.merge_asof(cal[cal['date'] <= NGAY_CUOI_LSCB], lscb, left_on='date', right_on='ngay', direction='backward')
    a['nguon'] = 'lai_suat_co_ban'
    b = pd.merge_asof(cal[cal['date'] >= NGAY_DAU_VN01Y], vn01y, left_on='date', right_on='ngay', direction='backward')
    b['nguon'] = 'vn01y'
    m = pd.concat([a, b], ignore_index=True).rename(columns={'y': 'y_pct', 'ngay': 'y_ngay_quan_sat'})
    assert len(m) == len(cal), 'có phiên rơi vào khoảng 30/06–01/07/2007'
    m['tuoi_ngay'] = (m['date'] - m['y_ngay_quan_sat']).dt.days
    return m


def tinh_rf(m):
    m = m.copy()
    m['y_truoc_pct'] = m['y_pct'].shift(1)
    m['so_ngay'] = m['date'].diff().dt.days
    m['rf'] = m['y_truoc_pct'] / 100 * m['so_ngay'] / 365
    return m


def main():
    log = []
    cal = pd.read_csv(os.path.join(OUT, 'd1_vnindex.csv'), usecols=['date'], parse_dates=['date'])['date']
    lscb, vn01y = doc_lscb(), doc_vn01y()
    log.append(f'Lãi suất cơ bản: {len(lscb)} văn bản, {lscb.ngay.min().date()} -> {lscb.ngay.max().date()}')
    log.append(f'VN01Y: {len(vn01y)} quan sát, {vn01y.ngay.min().date()} -> {vn01y.ngay.max().date()}')
    m = tinh_rf(lai_suat_theo_phien(cal, lscb, vn01y))
    m['cu_qua_5_ngay'] = m['tuoi_ngay'] > 5
    # Kiểm tra theo tiêu chí D2
    assert m['date'].tolist() == sorted(cal.tolist()), 'không khớp lịch D1'
    assert m['y_pct'].notna().all(), 'có phiên thiếu lãi suất'
    log.append(f'Khớp lịch D1: {len(m)}/{len(cal)} phiên (100%)')
    t0 = m[m['date'] <= NGAY_CUOI_LSCB].iloc[-1]
    t1 = m[m['date'] >= NGAY_DAU_VN01Y].iloc[0]
    log.append(f'Chỗ nối: {t0.date.date()} lãi suất cơ bản {t0.y_pct:.2f}% -> {t1.date.date()} VN01Y {t1.y_pct:.2f}% '
               f'(chênh {t1.y_pct - t0.y_pct:+.2f} điểm %)')
    cu = m[m['cu_qua_5_ngay'] & (m['nguon'] == 'vn01y')]
    if len(cu):
        doan = (cu['date'].diff().dt.days > 7).cumsum()
        log.append(f'VN01Y: {len(cu)} phiên dùng quan sát cũ hơn 5 ngày, {doan.nunique()} đoạn:')
        for _, g in cu.groupby(doan):
            log.append(f'  {g.date.min().date()} -> {g.date.max().date()} ({len(g)} phiên, tuổi lớn nhất {g.tuoi_ngay.max()} ngày)')
    nam = m.groupby(m['date'].dt.year).agg(tong_rf=('rf', 'sum'), y_tb=('y_truoc_pct', 'mean'))
    log.append('Tổng rf theo năm (%) so với y trung bình (%): ' +
               str({int(k): (round(float(v.tong_rf) * 100, 2), round(float(v.y_tb), 2)) for k, v in nam.iterrows()}))
    cols = ['date', 'nguon', 'y_pct', 'y_ngay_quan_sat', 'tuoi_ngay', 'cu_qua_5_ngay', 'y_truoc_pct', 'so_ngay', 'rf']
    m[cols].to_csv(os.path.join(OUT, 'd2_rf.csv'), index=False, date_format='%Y-%m-%d', float_format='%.8g')
    open(os.path.join(OUT, 'd2_kiem_dinh.txt'), 'w', encoding='utf-8').write('\n'.join(log) + '\n')
    print('\n'.join(log))


if __name__ == '__main__':
    main()
