"""
D3 - Ghép biến vĩ mô lên lịch giao dịch HOSE với độ trễ d+1 (Proposal 4.3).

Đầu vào (data/raw/): fred_DGS2.csv, fred_T10Y2Y.csv, fred_VIXCLS.csv, yahoo_HSI.json (d3_tai_vi_mo.py);
  tradingview_USDVND.csv (d1_d3_tai_tradingview_colab.py; thay Yahoo VND=X, Q003 mục 4); data/processed/d1_vnindex.csv (lịch), data/processed/d2_rf.csv (lãi suất 1 năm VN)
Đầu ra (data/processed/):
  d3_vi_mo.csv       date + mức của 6 chuỗi tại phiên t (giá trị quan sát gần nhất có ngày < t) + tuổi quan sát (ngày)
  d3_kiem_dinh.txt
Quy tắc chống leakage:
  - Phiên t chỉ nhận quan sát có ngày lịch < ngày t (Mỹ đóng cửa sau 4h sáng giờ VN; Hang Seng đóng cửa sau HOSE).
  - Lãi suất 1 năm VN: giá trị của phiên t-1 (cột y_truoc_pct của D2).
  - Ngày nghỉ lệch nhau: chỉ forward-fill bằng giá trị đã biết; không bao giờ dùng giá trị sau.
  - Ngày Yahoo lấy theo múi giờ của sàn (meta.exchangeTimezoneName). Không dùng dữ liệu sau 31/12/2025.
Biến đổi (sai phân, EWMA) thuộc bước F1, không làm ở đây.
"""
import json, os
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # thư mục gốc repo
RAW = os.path.join(GOC, 'data', 'raw')
OUT = os.path.join(GOC, 'data', 'processed')
NGAY_CUOI = pd.Timestamp('2025-12-31')


def doc_fred(ma):
    d = pd.read_csv(os.path.join(RAW, f'fred_{ma}.csv'))
    d.columns = ['ngay', 'gia_tri']
    d['ngay'] = pd.to_datetime(d['ngay'])
    d['gia_tri'] = pd.to_numeric(d['gia_tri'], errors='coerce')
    return d.dropna().query('ngay <= @NGAY_CUOI').reset_index(drop=True)


def doc_yahoo(file):
    r = json.load(open(os.path.join(RAW, file), encoding='utf-8'))['chart']['result'][0]
    tz = ZoneInfo(r['meta']['exchangeTimezoneName'])
    ngay = [pd.Timestamp(pd.Timestamp(t, unit='s', tz='UTC').tz_convert(tz).date()) for t in r['timestamp']]
    d = pd.DataFrame({'ngay': ngay, 'gia_tri': r['indicators']['quote'][0]['close']})
    d = d.dropna().drop_duplicates('ngay', keep='last').sort_values('ngay')
    return d.query('ngay <= @NGAY_CUOI').reset_index(drop=True)


def doc_tradingview_usdvnd(path=os.path.join(RAW, 'tradingview_USDVND.csv')):
    d = pd.read_csv(path)
    # nhãn gốc 22:00 UTC ngày trước = 05:00 giờ VN của ngày giao dịch -> cộng 7 giờ rồi lấy ngày
    d['ngay'] = (pd.to_datetime(d['thoi_gian_goc']) + pd.Timedelta(hours=7)).dt.normalize()
    d = d[['ngay', 'close']].rename(columns={'close': 'gia_tri'}).dropna().sort_values('ngay')
    return d.query('ngay <= @NGAY_CUOI').reset_index(drop=True)


def dinh_nhon_mot_ngay(obs, nguong=0.02, quay_lai=0.005):
    """Đỉnh nhọn một ngày: |log-sai phân| > 2% hai ngày liên tiếp ngược dấu và giá hôm sau quay về trong 0,5%.
    Chỉ để báo cáo; không sửa dữ liệu (Q003 mục 4, phương án a)."""
    s = obs.set_index('ngay')['gia_tri']
    lr = np.log(s).diff()
    m = (lr.abs() > nguong) & (lr.shift(-1).abs() > nguong) & (np.sign(lr) != np.sign(lr.shift(-1))) \
        & ((s.shift(-1) / s.shift(1) - 1).abs() < quay_lai)
    return s[m]


def ghep_tre_1(cal, obs, ten):
    """Phiên t nhận quan sát gần nhất có ngày < t."""
    left = pd.DataFrame({'date': pd.DatetimeIndex(cal)}).sort_values('date')
    left['moc'] = (left['date'] - pd.Timedelta(days=1)).astype('datetime64[ns]')
    obs = obs.assign(ngay=obs['ngay'].astype('datetime64[ns]'))   # merge_asof cần cùng đơn vị thời gian (pandas 3)
    m = pd.merge_asof(left, obs.sort_values('ngay'), left_on='moc', right_on='ngay', direction='backward')
    return pd.DataFrame({'date': m['date'].values, ten: m['gia_tri'].values,
                         f'tuoi_{ten}': (m['date'] - m['ngay']).dt.days.values})


def main():
    log = []
    cal = pd.read_csv(os.path.join(OUT, 'd1_vnindex.csv'), usecols=['date'], parse_dates=['date'])['date']
    rf = pd.read_csv(os.path.join(OUT, 'd2_rf.csv'), usecols=['date', 'y_truoc_pct'], parse_dates=['date'])
    nguon = {'dgs2': doc_fred('DGS2'), 't10y2y': doc_fred('T10Y2Y'), 'vix': doc_fred('VIXCLS'),
             'usdvnd': doc_tradingview_usdvnd(), 'hsi': doc_yahoo('yahoo_HSI.json')}
    out = pd.DataFrame({'date': cal})
    for ten, obs in nguon.items():
        log.append(f'{ten}: {len(obs)} quan sát, {obs.ngay.min().date()} -> {obs.ngay.max().date()}')
        out = out.merge(ghep_tre_1(cal, obs, ten), on='date')
    out = out.merge(rf.rename(columns={'y_truoc_pct': 'vn1y'}), on='date')
    out['tuoi_vn1y'] = out['date'].diff().dt.days
    # Kiểm tra
    for ten in list(nguon) + ['vn1y']:
        s = out[out['date'] >= '2005-01-04']
        thieu = s[ten].isna().sum()
        tuoi = out[f'tuoi_{ten}']
        log.append(f'  {ten}: thiếu {thieu} phiên; tuổi quan sát >= 1 ngày ở mọi phiên: {bool((tuoi.dropna() >= 1).all())}; '
                   f'tuổi > 5 ngày: {int((tuoi > 5).sum())} phiên; tuổi lớn nhất {int(tuoi.max()) if tuoi.notna().any() else "-"} ngày')
    for ten in ['usdvnd', 'hsi', 'vix']:
        o = nguon[ten]
        lr = np.log(o['gia_tri']).diff().abs()
        big = o[lr > {'usdvnd': 0.03, 'hsi': 0.12, 'vix': 0.5}[ten]]
        log.append(f'  {ten}: log-sai phân bất thường ({len(big)}): ' +
                   ', '.join(f'{d.date()}={v:g}' for d, v in zip(big.ngay, big.gia_tri)))
    dn = dinh_nhon_mot_ngay(nguon['usdvnd'])
    log.append(f'  usdvnd: {len(dn)} đỉnh nhọn một ngày (giữ nguyên, không sửa): ' +
               ', '.join(f'{d.date()}={v:g}' for d, v in dn.items()))
    y = doc_yahoo('yahoo_VND_X.json')
    mm = nguon['usdvnd'].merge(y, on='ngay', suffixes=('_tv', '_yahoo'))
    lech = (mm['gia_tri_tv'] / mm['gia_tri_yahoo'] - 1).abs()
    log.append(f'  usdvnd: đối chiếu TradingView với Yahoo trên {len(mm)} ngày chung: lệch <= 0,5% ở '
               f'{(lech <= 0.005).mean() * 100:.1f}% số ngày (Yahoo không đạt chất lượng, chỉ để tham khảo)')
    out = out[out['date'] <= NGAY_CUOI]
    os.makedirs(OUT, exist_ok=True)
    out.to_csv(os.path.join(OUT, 'd3_vi_mo.csv'), index=False, date_format='%Y-%m-%d', float_format='%.8g')
    rng = np.random.default_rng(20261129)
    mau = sorted(rng.choice(nguon['usdvnd']['ngay'].values, 10, replace=False))
    log.append('10 ngày ngẫu nhiên để đối chiếu USD/VND với Vietcombank/NHNN (seed 20261129): ' +
               ', '.join(f'{pd.Timestamp(d).date()}={nguon["usdvnd"].set_index("ngay").gia_tri[d]:g}' for d in mau))
    open(os.path.join(OUT, 'd3_kiem_dinh.txt'), 'w', encoding='utf-8').write('\n'.join(log) + '\n')
    print('\n'.join(log))


if __name__ == '__main__':
    main()
