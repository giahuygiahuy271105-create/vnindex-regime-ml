"""
D4b - Độ rộng thị trường theo thanh khoản (Liquidity-weighted Market Breadth), F1–F7, 2009–2025 (Q004).

Đầu vào : data/processed/d4_panel_hose.csv.gz (scripts/d4_panel_hose.py)
Đầu ra  : data/processed/d4_breadth.csv, data/processed/d4_breadth_kiem_dinh.txt
Định nghĩa (Q004 mục 3):
  w_i,t = trung bình value_bn của mã i trên 20 dòng t−20 … t−1 của chính mã đó (tối thiểu 5; thiếu -> 0)
  F_k,t = Σ w_i,t · 1{trạng thái k} / Σ w_i,t trên mọi mã có dòng ngày t
  F1 đóng cửa tại sàn | F2 đóng cửa tại trần | F3 = F2 − F1 (âm = nghiêng về kẹt sàn) | F4 tỷ lệ số mã đóng cửa tại sàn
  F5 thấp nhất chạm sàn, đóng cửa trên sàn | F6 tại sàn ở t và ở dòng trước của mã | F7 cao = thấp = đóng = sàn
  Trắng bên mua cả phiên (proxy, Q004 mục 3): mã không khớp lệnh tại t mà phiên trước của mã đang ở trạng thái nằm sàn
  (kể cả nằm sàn theo chính proxy này) được tính là nằm sàn và khóa sàn cả phiên tại t (vào F1, F6, F7; F4 giữ cách đếm mã có khớp lệnh).
Quy tắc F7 (chốt trước): |r(F7, F6)| > 0,7 trên 2009–2015 -> bỏ F7.
"""
import json, os
import numpy as np
import pandas as pd

GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # thư mục gốc repo
OUT = os.path.join(GOC, 'data', 'processed')
CUA_SO, TOI_THIEU = 20, 5
QUY_TAC_F7 = ('2009-01-01', '2015-12-31', 0.7)


def trong_so(p):
    """w_i,t chỉ dùng giá trị giao dịch của các dòng trước t (shift 1 trước khi lấy trung bình trượt)."""
    p = p.sort_values(['symbol', 'date'])
    w = p.groupby('symbol')['value_bn'].transform(
        lambda x: x.shift(1).rolling(CUA_SO, min_periods=TOI_THIEU).mean())
    return w.fillna(0.0).reindex(p.index)


def trang_thai(p):
    p = p.sort_values(['symbol', 'date']).copy()
    tol = np.where(p['band_source'] == 'xap_xi', 0.006 * p['prior_close'], 1e-6)
    gd = p['traded'] == 1
    san_kl = gd & (p['close'] <= p['floor'] + tol)                     # nằm sàn có khớp lệnh
    khoa_kl = san_kl & (p['high'] <= p['floor'] + tol) & (p['low'] <= p['floor'] + tol)
    # Proxy trắng bên mua: không khớp lệnh và phiên trước của mã đang nằm sàn (lan truyền qua các phiên không khớp liên tiếp)
    p['trang_mua'] = 0
    san = san_kl.values.copy()
    trang = np.zeros(len(p), dtype=bool)
    sym = p['symbol'].values
    khong_kl = (~gd).values
    for i in range(1, len(p)):
        if khong_kl[i] and sym[i] == sym[i - 1] and san[i - 1]:
            trang[i] = True
            san[i] = True
    p['trang_mua'] = trang.astype(int)
    san = pd.Series(san, index=p.index)
    p['s1'] = san.astype(int)
    p['s4'] = san_kl.astype(int)                                       # F4: chỉ mã có khớp lệnh (Q004)
    p['s2'] = (gd & (p['close'] >= p['ceiling'] - tol)).astype(int)
    p['s5'] = (gd & (p['low'] <= p['floor'] + tol) & (p['close'] > p['floor'] + tol)).astype(int)
    p['s6'] = (san & p.groupby('symbol')['s1'].shift(1).eq(1)).astype(int)
    p['s7'] = (khoa_kl | pd.Series(trang, index=p.index)).astype(int)
    return p


def tinh_breadth(p):
    p = trang_thai(p)
    p['w'] = trong_so(p)
    g = p.groupby('date')
    tw = g['w'].sum()
    b = pd.DataFrame({'n_ma': g.size(), 'tong_w': tw})
    for k in ['1', '2', '5', '6', '7']:
        b[f'F{k}'] = (p['w'] * p[f's{k}']).groupby(p['date']).sum() / tw
    b['F3'] = b['F2'] - b['F1']
    b['F4'] = g['s4'].mean()
    return b[['n_ma', 'tong_w', 'F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7']].reset_index(), p


def main():
    log = []
    p = pd.read_csv(os.path.join(OUT, 'd4_panel_hose.csv.gz'), parse_dates=['date'])
    b, p = tinh_breadth(p)
    log.append(f'Breadth: {len(b)} phiên, {b.date.min().date()} -> {b.date.max().date()}')
    log.append(f'Phiên thiếu F1–F7: {int(b[["F1","F2","F5","F6","F7"]].isna().any(axis=1).sum())} '
               f'(phiên đầu chưa đủ {TOI_THIEU} dòng lịch sử thì tổng trọng số = 0)')
    log.append(f'Proxy trắng bên mua: {int(p.trang_mua.sum())} dòng mã-ngày; phần trọng số lớn nhất trong một phiên: '
               f'{((p.w * p.trang_mua).groupby(p.date).sum() / p.w.groupby(p.date).sum()).max():.4f}')
    log.append(f'Kiểm tra F6 <= F1: vi phạm {int((b.F6 > b.F1 + 1e-12).sum())}; F7 <= F1: vi phạm {int((b.F7 > b.F1 + 1e-12).sum())}')
    log.append(f'Kiểm tra theo mã: dòng vừa nằm sàn vừa chạm sàn đóng trên sàn (F1 ∩ F5): {int((p.s1 & p.s5).sum())}')
    for c in ['F1', 'F2', 'F4', 'F5', 'F6', 'F7']:
        x = b[c]
        log.append(f'  {c}: trung bình {x.mean():.4f} | phân vị 99% {x.quantile(.99):.4f} | lớn nhất {x.max():.4f} '
                   f'ngày {b.date[x.idxmax()].date()} | số phiên > 0: {int((x > 0).sum())}')
    log.append(f'Tương quan F1 (thanh khoản) với F4 (số mã) trên 2009–2015: '
               f'{b[(b.date <= "2015-12-31")][["F1", "F4"]].corr().iloc[0, 1]:.3f}')
    a, z, ng = QUY_TAC_F7
    m = b[(b.date >= a) & (b.date <= z)].dropna(subset=['F6', 'F7'])
    r = float(np.corrcoef(m.F7, m.F6)[0, 1]) if m.F7.std() > 0 else float('nan')
    giu = bool(np.isfinite(r) and abs(r) <= ng)
    log.append(f'Quy tắc F7 trên {a} -> {z}: r(F7, F6) = {r:.4f} trên {len(m)} phiên '
               f'(số phiên F7 > 0: {int((m.F7 > 0).sum())}) => {"GIỮ F7" if giu else "BỎ F7"}')
    os.makedirs(OUT, exist_ok=True)
    b.to_csv(os.path.join(OUT, 'd4_breadth.csv'), index=False, date_format='%Y-%m-%d', float_format='%.8g')
    json.dump({'r_F7_F6': r, 'so_phien': int(len(m)), 'giu_F7': giu},
              open(os.path.join(OUT, 'd4_quy_tac_f7.json'), 'w'), ensure_ascii=False)
    open(os.path.join(OUT, 'd4_breadth_kiem_dinh.txt'), 'w', encoding='utf-8').write('\n'.join(log) + '\n')
    print('\n'.join(log))


if __name__ == '__main__':
    main()
