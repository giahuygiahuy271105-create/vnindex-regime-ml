"""
D1 - Chuỗi VN-Index theo ngày 2005–2025.

Đầu vào (data/raw/, xem nguon_du_lieu.csv):
  cafef_vnindex_2005_2008.json.gz        CafeF 2005–2008 (d1_tai_cafef_2005_2008.py)
  vnindex_daily_2009_2025_cafef.csv      CafeF 2009–2025
  hose_vnindex_marketcap_official.csv    VN-Index chính thức HOSE (từ 14/01/2010)
  hose_eod_2009_2026.json.gz             thống kê cuối ngày HOSE, chỉ dùng để lấy lịch giao dịch
  tradingview_VNINDEX.csv                TradingView HOSE:VNINDEX (nguồn thứ hai; d1_d3_tai_tradingview_colab.py)
Đầu ra (data/processed/):
  d1_vnindex.csv       date, close, source, ghi_chu
  d1_kiem_dinh.txt     các kiểm tra theo tiêu chí D1
Quy tắc:
  - Không dùng dữ liệu sau 31/12/2025 (cắt ngay khi đọc).
  - 2009–2025: lịch = ngày có giao dịch trong thống kê cuối ngày HOSE. Phiên CafeF thiếu lấy từ HOSE chính thức.
  - 2005–2008: không có lịch HOSE gốc (API HOSE rỗng trước 2009); so với lịch thứ Hai–thứ Sáu, ngày thiếu được liệt kê và chú thích.
  - Phiên CafeF và HOSE chính thức lệch > 0,1%: chọn nguồn khớp với TradingView (lệch <= 0,05%); không khớp nguồn nào thì giữ cờ.
  - 2005–2008: so CafeF với TradingView; phiên CafeF vượt biên độ mà TradingView không vượt thì lấy TradingView.
  - Lợi suất ngày được so với biên độ HOSE (Proposal 4.4), dung sai 0,5 điểm %.
"""
import gzip, json, os
import numpy as np
import pandas as pd

GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # thư mục gốc repo
RAW = os.path.join(GOC, 'data', 'raw')
OUT = os.path.join(GOC, 'data', 'processed')
NGAY_CUOI = pd.Timestamp('2025-12-31')
NGAY_DAU = pd.Timestamp('2005-01-01')

# Biên độ HOSE (Proposal 4.4): (hiệu lực từ, biên độ)
BIEN_DO = [('2002-12-23', 0.05), ('2008-03-27', 0.01), ('2008-04-07', 0.02), ('2008-06-16', 0.03),
           ('2008-08-18', 0.05), ('2013-01-15', 0.07)]
# Ngày nghỉ lễ đã biết 2005–2008 dùng để chú thích ngày thiếu (không dùng để lấp dữ liệu)
TET = {2005: '2005-02-09', 2006: '2006-01-29', 2007: '2007-02-17', 2008: '2008-02-07'}   # mùng 1 Tết
GIO_TO = {2007: '2007-04-26', 2008: '2008-04-15'}                                        # 10/3 âm lịch
# Ngày thiếu đã có nguồn xác nhận (nguồn web, chỉ dùng cho dữ liệu)
DA_XAC_NHAN = {'2007-12-31': 'HOSE có 248 phiên năm 2007, khớp số phiên CafeF (VDSC, 01/2008: '
                             'https://dataen.vdsc.com.vn/2008/01/ho-chi-minh-city-stock-exchange-ends-2007-on-a-high-note-36-53278.htm)'}


# CafeF và TradingView cùng không có; chưa tìm được thông báo gốc (Huy duyệt 30/11/2026, ghi vào hạn chế)
HAI_NGUON_CUNG_THIEU = {'2005-05-03', '2006-01-16', '2006-09-04', '2008-09-01'}


def doc_tradingview(path=os.path.join(RAW, 'tradingview_VNINDEX.csv')):
    d = pd.read_csv(path)
    # nhãn gốc là giờ UTC lúc mở phiên (02:00 UTC = 09:00 giờ VN) -> ngày giao dịch VN
    d['date'] = (pd.to_datetime(d['thoi_gian_goc']) + pd.Timedelta(hours=7)).dt.normalize()
    return cat_2026(d[['date', 'close']].rename(columns={'close': 'tv'}))


def cat_2026(df):
    """Cắt mọi dòng ngoài [2005-01-01, 2025-12-31]."""
    return df[(df['date'] >= NGAY_DAU) & (df['date'] <= NGAY_CUOI)].reset_index(drop=True)


def doc_cafef_2005_2008(path=os.path.join(RAW, 'cafef_vnindex_2005_2008.json.gz')):
    raw = json.load(gzip.open(path, 'rt', encoding='utf-8'))
    rows = []
    for y, trang in raw['nam'].items():
        for t in trang:
            for x in t['raw']['Data']['Data']:
                rows.append({'date': pd.to_datetime(x['Ngay'], format='%d/%m/%Y'), 'open': x['GiaMoCua'],
                             'high': x['GiaCaoNhat'], 'low': x['GiaThapNhat'], 'close': x['GiaDongCua'],
                             'close_adj': x['GiaDieuChinh']})
    df = pd.DataFrame(rows).sort_values('date').reset_index(drop=True)
    assert df['date'].is_unique
    return cat_2026(df)


def doc_cafef_2009_2025(path=os.path.join(RAW, 'vnindex_daily_2009_2025_cafef.csv')):
    df = pd.read_csv(path, parse_dates=['date'])[['date', 'open', 'high', 'low', 'close', 'close_adj']]
    return cat_2026(df.sort_values('date').reset_index(drop=True))


def doc_hose_chinh_thuc(path=os.path.join(RAW, 'hose_vnindex_marketcap_official.csv')):
    df = pd.read_csv(path, parse_dates=['date'])[['date', 'vnindex_hose']]
    return cat_2026(df)


def lich_hose(path=os.path.join(RAW, 'hose_eod_2009_2026.json.gz')):
    days = json.load(gzip.open(path, 'rt', encoding='utf-8'))['days']
    d = pd.DatetimeIndex(sorted(pd.Timestamp(k) for k, v in days.items() if v))
    return d[(d >= NGAY_DAU) & (d <= NGAY_CUOI)]


def bien_do(dates):
    s = pd.Series(np.nan, index=pd.DatetimeIndex(dates))
    for tu, b in BIEN_DO:
        s[s.index >= pd.Timestamp(tu)] = b
    return s.values


def chu_thich_ngay_thieu(d):
    """Chú thích một ngày làm việc không có trong dữ liệu 2005–2008."""
    if d.strftime('%Y-%m-%d') in DA_XAC_NHAN:
        return 'đã xác nhận nghỉ'
    if d.strftime('%Y-%m-%d') in HAI_NGUON_CUNG_THIEU:
        return 'hai nguồn cùng không có (chấp nhận là ngày nghỉ, Q003)'
    if (d.month, d.day) in [(1, 1), (4, 30), (5, 1), (9, 2)]:
        return 'lễ cố định'
    if (d.month, d.day) in [(1, 2), (5, 2), (9, 3)] or (d.month == 1 and d.day <= 3 and d.weekday() == 0):
        return 'có thể nghỉ bù lễ cố định'
    t = pd.Timestamp(TET[d.year]) if d.year in TET else None
    if t is not None and -7 <= (d - t).days <= 7:
        return 'quanh Tết Nguyên đán'
    g = pd.Timestamp(GIO_TO[d.year]) if d.year in GIO_TO else None
    if g is not None and abs((d - g).days) <= 1:
        return 'Giỗ tổ Hùng Vương'
    return 'CHƯA GIẢI THÍCH'


def ghep(log):
    a = doc_cafef_2005_2008()
    b = doc_cafef_2009_2025()
    off = doc_hose_chinh_thuc()
    cal = lich_hose()
    cal = cal[cal >= b['date'].min()]

    # --- 2005–2008: so với lịch thứ Hai–thứ Sáu ---
    wd = pd.bdate_range('2005-01-01', '2008-12-31')
    thieu = wd.difference(pd.DatetimeIndex(a['date']))
    du = pd.DatetimeIndex(a['date']).difference(wd)
    log.append(f'2005–2008: CafeF {len(a)} phiên; ngày thứ Hai–thứ Sáu {len(wd)}; thiếu {len(thieu)}; ngày ngoài thứ Hai–thứ Sáu {len(du)}')
    ct = pd.Series([chu_thich_ngay_thieu(d) for d in thieu], index=thieu, dtype=object)
    for k, v in ct.value_counts().items():
        log.append(f'  chú thích "{k}": {v} ngày')
    chua = ct[ct == 'CHƯA GIẢI THÍCH']
    log.append('  ngày thiếu chưa giải thích: ' + ', '.join(d.strftime('%Y-%m-%d') for d in chua.index))

    # --- 2009–2025: so với lịch HOSE ---
    thieu2 = cal.difference(pd.DatetimeIndex(b['date']))
    du2 = pd.DatetimeIndex(b['date']).difference(cal)
    log.append(f'2009–2025: lịch HOSE {len(cal)} phiên; CafeF {len(b)}; CafeF thiếu {len(thieu2)}: '
               + ', '.join(d.strftime('%Y-%m-%d') for d in thieu2))
    log.append(f'  CafeF có nhưng lịch HOSE không có ({len(du2)}): ' + ', '.join(d.strftime('%Y-%m-%d') for d in du2))
    fill = off[off['date'].isin(thieu2)].rename(columns={'vnindex_hose': 'close'})
    khong_lap = thieu2.difference(pd.DatetimeIndex(fill['date']))
    log.append(f'  lấp từ HOSE chính thức: {len(fill)}; chưa lấp được: ' + ', '.join(d.strftime('%Y-%m-%d') for d in khong_lap))

    a['source'] = 'cafef'
    b['source'] = 'cafef'
    fill = fill.assign(source='hose_official')
    b2 = pd.concat([b[b['date'].isin(cal)], fill], ignore_index=True).sort_values('date').reset_index(drop=True)

    # Lệch CafeF – HOSE chính thức
    m = b2.merge(off, on='date', how='left')
    dev = (m['close'] / m['vnindex_hose'] - 1).abs()
    loi_x100 = dev > 0.5
    can_xu = (dev > 1e-3) & ~loi_x100 & (m['source'] == 'cafef')
    log.append(f'  HOSE chính thức bị sai đơn vị (lệch > 50%, giữ CafeF): {int(loi_x100.sum())} phiên: '
               + ', '.join(d.strftime('%Y-%m-%d') for d in m['date'][loi_x100]))
    log.append(f'  CafeF và HOSE chính thức lệch > 0,1% (cần phân xử bằng nguồn thứ hai): {int(can_xu.sum())} phiên')
    for _, r in m[can_xu].iterrows():
        log.append(f'    {r["date"].date()}: CafeF {r["close"]:.2f} | HOSE {r["vnindex_hose"]:.2f} | lệch {(r["close"]/r["vnindex_hose"]-1)*100:+.2f}%')

    out = pd.concat([a, b2], ignore_index=True).sort_values('date').reset_index(drop=True)
    out['ghi_chu'] = ''

    # --- Phân xử bằng TradingView ---
    tv = doc_tradingview().set_index('date')['tv']
    hose = off.set_index('date')['vnindex_hose']
    for dt in m['date'][can_xu]:
        i = out.index[out['date'] == dt][0]
        c, h, t = out.at[i, 'close'], hose.get(dt, np.nan), tv.get(dt, np.nan)
        if abs(c / t - 1) <= 5e-4:
            out.at[i, 'ghi_chu'] = 'phan_xu_giu_cafef'
        elif abs(h / t - 1) <= 5e-4:
            out.at[i, 'close'] = h; out.at[i, 'source'] = 'hose_official'; out.at[i, 'ghi_chu'] = 'phan_xu_chon_hose'
        else:
            out.at[i, 'ghi_chu'] = 'cho_phan_xu'
        log.append(f'  phân xử {dt.date()}: CafeF {c:.2f} | HOSE {h:.2f} | TradingView {t:.2f} -> {out.at[i, "ghi_chu"]}')

    # --- 2005–2008: đối chiếu CafeF với TradingView ---
    k = out[out['date'] <= '2008-12-31'].merge(tv.rename('tv'), left_on='date', right_index=True, how='left')
    lech = (k['close'] / k['tv'] - 1)
    log.append(f'Đối chiếu 2005–2008 với TradingView: {int(k.tv.notna().sum())}/{len(k)} phiên có ở cả hai; '
               f'lệch tuyệt đối trung vị {lech.abs().median():.1e}; lệch > 0,5%: {int((lech.abs() > 5e-3).sum())}; '
               f'lệch > 0,1%: {int((lech.abs() > 1e-3).sum())}')
    log.append('  phiên CafeF có mà TradingView không có: ' + ', '.join(d.strftime('%Y-%m-%d') for d in k.date[k.tv.isna()]))
    tv_d = tv[(tv.index >= '2005-01-01') & (tv.index <= '2008-12-31')].index
    log.append('  phiên TradingView có mà CafeF không có: ' + ', '.join(d.strftime('%Y-%m-%d') for d in tv_d.difference(pd.DatetimeIndex(k.date))))
    for j in k.index[(lech.abs() > 1e-3) & (lech.abs() <= 5e-3)]:
        log.append(f'  lệch 0,1–0,5%: {out.at[j, "date"].date()} CafeF {out.at[j, "close"]:.2f} | TradingView {tv[out.at[j, "date"]]:.2f} (giữ CafeF)')
    chua_tv = [x for x in chua.index if x not in tv.index]
    log.append(f'  ngày thiếu chưa giải thích mà TradingView cũng không có: {len(chua_tv)}/{len(chua)}')
    r_c = out['close'].pct_change()
    for j in k.index[lech.abs() > 5e-3]:
        dt = out.at[j, 'date']
        r_t_truoc = tv[dt] / out.at[j - 1, 'close'] - 1
        r_t_sau = out.at[j + 1, 'close'] / tv[dt] - 1
        b = bien_do([dt])[0]
        cafef_vuot = max(abs(r_c[j]), abs(r_c[j + 1])) > b + 0.005
        tv_vuot = max(abs(r_t_truoc), abs(r_t_sau)) > b + 0.005
        log.append(f'  {dt.date()}: CafeF {out.at[j, "close"]:.2f} (r {r_c[j]*100:+.2f}%, phiên sau {r_c[j+1]*100:+.2f}%) | '
                   f'TradingView {tv[dt]:.2f} (r {r_t_truoc*100:+.2f}%, phiên sau {r_t_sau*100:+.2f}%) | biên độ {b*100:.0f}%')
        if cafef_vuot and not tv_vuot:
            out.at[j, 'close'] = tv[dt]; out.at[j, 'source'] = 'tradingview'; out.at[j, 'ghi_chu'] = 'thay_cafef_vuot_bien_do'
            log.append('    -> dùng TradingView (CafeF vượt biên độ, TradingView không vượt)')
        else:
            out.at[j, 'ghi_chu'] = 'lech_tradingview'
    return out, chua, khong_lap


def kiem_tra_bien_do(out, log, dung_sai=0.005):
    r = out['close'].pct_change()
    b = bien_do(out['date'])
    vuot = (r.abs() > b + dung_sai)
    log.append(f'Lợi suất vượt biên độ + {dung_sai*100:.1f} điểm %: {int(vuot.sum())} phiên')
    for i in np.flatnonzero(vuot.values):
        log.append(f'  {out["date"][i].date()}: r = {r[i]*100:+.2f}% | biên độ {b[i]*100:.0f}% | phiên trước {out["date"][i-1].date()}')
    return vuot


def main():
    log = []
    out, chua, khong_lap = ghep(log)
    assert out['date'].is_unique, 'trùng ngày'
    assert out['date'].max() <= NGAY_CUOI and out['date'].min() >= NGAY_DAU
    assert (out['date'].dt.weekday < 5).all(), 'có ngày cuối tuần'
    i = out.index[out['date'] == pd.Timestamp('2009-01-02')][0]
    log.append(f'Chỗ nối: {out["date"][i-1].date()} = {out["close"][i-1]:.2f} -> {out["date"][i].date()} = '
               f'{out["close"][i]:.2f} (r = {(out["close"][i]/out["close"][i-1]-1)*100:+.2f}%)')
    kiem_tra_bien_do(out, log)
    gap = out['date'].diff().dt.days
    log.append(f'Khoảng cách lịch dài nhất: {int(gap.max())} ngày, kết thúc {out["date"][gap.idxmax()].date()}')
    log.append(f'Tổng: {len(out)} phiên, {out["date"].min().date()} -> {out["date"].max().date()}; nguồn: '
               + str(out['source'].value_counts().to_dict()))
    log.append(f'Phiên chờ phân xử: {int((out["ghi_chu"] == "cho_phan_xu").sum())}; '
               f'phiên CafeF thiếu chưa lấp: {len(khong_lap)}; ngày thiếu 2005–2008 chưa giải thích: {len(chua)}')
    os.makedirs(OUT, exist_ok=True)
    out[['date', 'close', 'source', 'ghi_chu']].to_csv(os.path.join(OUT, 'd1_vnindex.csv'), index=False, date_format='%Y-%m-%d')
    open(os.path.join(OUT, 'd1_kiem_dinh.txt'), 'w', encoding='utf-8').write('\n'.join(log) + '\n')
    print('\n'.join(log))


if __name__ == '__main__':
    main()
