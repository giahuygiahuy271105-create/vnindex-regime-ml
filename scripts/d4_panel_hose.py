"""
D4a - Panel cổ phiếu HOSE theo ngày, 2009–2025 (point-in-time, không survivorship bias).

Đầu vào : data/raw/hose_eod_2009_2026.json.gz  (thống kê cuối ngày HOSE; mỗi ngày là chuỗi
          "SYM,tran,san,dong_cua_phien_truoc,mo,cao,thap,dong,gia_TB,KL,GT;..."; ngày nghỉ = chuỗi rỗng)
Đầu ra  : data/processed/d4_panel_hose.csv.gz, data/processed/d4_panel_kiem_dinh.txt
Quy tắc :
  - Mã có mặt tại t là mọi mã 3 ký tự có dòng trong thống kê ngày t (kể cả mã hủy niêm yết về sau).
  - Đơn vị: giá nghìn đồng; KL trang HOSE x 100 = cổ phiếu; GT triệu đồng -> tỷ đồng.
  - Lỗi HOSE: một số ngày cột trần/sàn là biên độ của PHIÊN SAU (tâm biên độ = giá đóng cửa cùng ngày). Phát hiện theo
    ngày bằng mặt cắt của chính ngày đó; sửa bằng trần/sàn của phiên trước cùng mã nếu phiên trước cũng lệch,
    ngược lại xấp xỉ bằng giá đóng cửa phiên trước x (1 ± biên độ), gắn cờ 'xap_xi'.
  - Giá tham chiếu = giá đóng cửa phiên trước, trừ ngày GDKHQ/ngày đầu niêm yết (tâm biên độ lệch > 1%) thì = tâm biên độ.
  - Không dùng dữ liệu sau 31/12/2025.
"""
import gzip, json, os, re
import numpy as np
import pandas as pd

GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # thư mục gốc repo
RAW = os.path.join(GOC, 'data', 'raw')
OUT = os.path.join(GOC, 'data', 'processed')
NGAY_CUOI = '2025-12-31'
COLS = ['date', 'symbol', 'ceiling', 'floor', 'prior_close', 'open', 'high', 'low', 'close', 'avg_price', 'volume_raw', 'value_mil']


def doc_panel_tho(path=os.path.join(RAW, 'hose_eod_2009_2026.json.gz')):
    days = json.load(gzip.open(path, 'rt', encoding='utf-8'))['days']
    rows = []
    for day, s in days.items():
        if not s or day > NGAY_CUOI:
            continue
        for r in s.split(';'):
            p = r.split(',')
            if len(p) == 11 and re.fullmatch(r'[A-Z0-9]{3}', p[0].strip()):
                rows.append([day, p[0].strip()] + p[1:])
    df = pd.DataFrame(rows, columns=COLS)
    for c in COLS[2:]:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df['date'] = pd.to_datetime(df['date'])
    return df


def lam_sach(df, log):
    df = df.copy()
    df['volume_shares'] = df['volume_raw'] * 100
    df['value_bn'] = df['value_mil'] / 1000
    df['traded'] = (df['close'] > 0).astype(int)
    df.loc[df['close'] <= 0, ['close', 'open', 'high', 'low', 'avg_price']] = np.nan
    df.loc[df['floor'] <= 0, ['floor', 'ceiling']] = np.nan
    # Ngày trần/sàn bị lệch 1 phiên: phát hiện bằng mặt cắt cùng ngày
    d = df[(df['close'] > 0) & df['ceiling'].notna() & ((df['close'] - df['prior_close']).abs() > 1e-9)]
    mid = (d['ceiling'] + d['floor']) / 2
    tol = 0.006 * d['prior_close']
    s = pd.DataFrame({'date': d['date'], 'mc': (mid - d['close']).abs() <= tol,
                      'mp': (mid - d['prior_close']).abs() <= tol}).groupby('date').mean()
    lech = set(s.index[s['mc'] > s['mp'] + 0.2])
    log.append(f'Ngày có trần/sàn lệch 1 phiên: {len(lech)}')
    df = df.sort_values(['symbol', 'date']).reset_index(drop=True)
    df['band_source'] = 'hose'
    sh = df['date'].isin(lech)
    prev_sh = df.groupby('symbol')['date'].shift(1).isin(lech)
    pc, pf = df.groupby('symbol')['ceiling'].shift(1), df.groupby('symbol')['floor'].shift(1)
    fix = sh & prev_sh
    df.loc[fix, 'ceiling'] = pc[fix]
    df.loc[fix, 'floor'] = pf[fix]
    df.loc[fix, 'band_source'] = 'hose_lech_1_phien_da_sua'
    approx = sh & ~prev_sh
    L = pd.Series(np.where(df['date'] < '2013-01-15', 0.05, 0.07), index=df.index)
    df.loc[approx, 'ceiling'] = (df['prior_close'] * (1 + L))[approx]
    df.loc[approx, 'floor'] = (df['prior_close'] * (1 - L))[approx]
    df.loc[approx, 'band_source'] = 'xap_xi'
    log.append(f'  dòng đã sửa theo phiên trước: {int(fix.sum())}; dòng xấp xỉ: {int(approx.sum())}')
    mid = (df['ceiling'] + df['floor']) / 2
    exr = ((mid / df['prior_close'] - 1).abs() > 0.01) & (df['band_source'] != 'xap_xi')
    df['ref'] = np.where(exr, mid, df['prior_close'])
    df['ex_right_flag'] = exr.astype(int)
    tol = pd.Series(np.where(df['band_source'] == 'xap_xi', 0.006 * df['prior_close'], 1e-6), index=df.index)
    df['at_floor'] = ((df['close'] <= df['floor'] + tol) & (df['traded'] == 1)).astype(int)
    df['at_ceiling'] = ((df['close'] >= df['ceiling'] - tol) & (df['traded'] == 1)).astype(int)
    df['ret'] = np.where(df['traded'] == 1, df['close'] / df['ref'] - 1, 0.0)
    return df.sort_values(['date', 'symbol']).reset_index(drop=True)


def main():
    log = []
    df = lam_sach(doc_panel_tho(), log)
    assert df['date'].max() <= pd.Timestamp(NGAY_CUOI)
    assert not df.duplicated(['date', 'symbol']).any()
    log.append(f'Panel: {len(df)} dòng mã-ngày, {df.date.nunique()} phiên, {df.symbol.nunique()} mã, '
               f'{df.date.min().date()} -> {df.date.max().date()}')
    nam = df.groupby(df.date.dt.year).agg(so_ma=('symbol', 'nunique'), dong=('symbol', 'size'))
    log.append('Số mã theo năm: ' + str({int(k): int(v) for k, v in nam.so_ma.items()}))
    cuoi = df.groupby('symbol').date.max()
    log.append(f'Mã ngừng xuất hiện trước 2025-12-01 (hủy niêm yết/chuyển sàn, vẫn giữ trong panel): '
               f'{int((cuoi < "2025-12-01").sum())}')
    ngoai = (df.close < df.floor - 1e-6) | (df.close > df.ceiling + 1e-6)
    log.append(f'Dòng không khớp lệnh: {int((df.traded == 0).sum())}; giá đóng cửa ngoài [sàn, trần]: {int(ngoai.sum())}')
    cols = ['date', 'symbol', 'ref', 'prior_close', 'ceiling', 'floor', 'open', 'high', 'low', 'close', 'traded',
            'volume_shares', 'value_bn', 'ex_right_flag', 'band_source', 'at_floor', 'at_ceiling', 'ret']
    os.makedirs(OUT, exist_ok=True)
    df[cols].to_csv(os.path.join(OUT, 'd4_panel_hose.csv.gz'), index=False, date_format='%Y-%m-%d', float_format='%.6g')
    open(os.path.join(OUT, 'd4_panel_kiem_dinh.txt'), 'w', encoding='utf-8').write('\n'.join(log) + '\n')
    print('\n'.join(log))


if __name__ == '__main__':
    main()
