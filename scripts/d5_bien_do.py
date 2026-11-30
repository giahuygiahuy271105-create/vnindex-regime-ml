"""
D5 - Xác minh biên độ giá HOSE 2009–2025 từ panel (Proposal 4.4).

Đầu vào : data/processed/d4_panel_hose.csv.gz
Đầu ra  : data/processed/d5_bien_do_theo_thang.csv, data/processed/d5_kiem_dinh.txt
Cách làm: chỉ lấy dòng có trần/sàn từ HOSE (band_source = 'hose') và không phải ngày GDKHQ/niêm yết đầu (ex_right_flag = 0);
          biên độ ngầm định = trần / giá tham chiếu − 1 và 1 − sàn / giá tham chiếu; lấy trung vị theo ngày và theo tháng.
          Do làm tròn theo bước giá, biên độ ngầm định thấp hơn mức danh nghĩa một chút.
Tiêu chí: mốc đổi ±5% -> ±7% là ngày đầu tiên có trung vị biên độ > 6%; phải đúng 15/01/2013 (Proposal 4.4).
          18/08–31/12/2008 nằm ngoài panel (panel bắt đầu 02/01/2009), ghi theo nguồn web trong Proposal 4.4.
"""
import os
import pandas as pd

GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # thư mục gốc repo
OUT = os.path.join(GOC, 'data', 'processed')


def bien_do_theo_ngay(p):
    x = p[(p['band_source'] == 'hose') & (p['ex_right_flag'] == 0) & (p['ref'] > 0)].copy()
    x['tran'] = x['ceiling'] / x['ref'] - 1
    x['san'] = 1 - x['floor'] / x['ref']
    return x.groupby('date').agg(tran=('tran', 'median'), san=('san', 'median'), n=('symbol', 'size'))


def main():
    log = []
    p = pd.read_csv(os.path.join(OUT, 'd4_panel_hose.csv.gz'), parse_dates=['date'],
                    usecols=['date', 'symbol', 'ref', 'ceiling', 'floor', 'band_source', 'ex_right_flag'])
    d = bien_do_theo_ngay(p)
    th = d.groupby(d.index.to_period('M')).agg(tran=('tran', 'median'), san=('san', 'median'), n_ngay=('n', 'size'))
    moc = d.index[d['tran'] > 0.06].min()
    log.append(f'Ngày đầu tiên có trung vị biên độ trần > 6%: {moc.date()} (Proposal 4.4: 15/01/2013) -> '
               f'{"KHỚP" if moc == pd.Timestamp("2013-01-15") else "KHÔNG KHỚP"}')
    sau = d[d.index >= '2013-01-15']
    truoc = d[d.index < '2013-01-15']
    log.append(f'Trước 15/01/2013: trung vị trần {truoc.tran.median():.4f}, sàn {truoc.san.median():.4f}; '
               f'ngày có trung vị > 6%: {int((truoc.tran > 0.06).sum())}')
    log.append(f'Từ 15/01/2013: trung vị trần {sau.tran.median():.4f}, sàn {sau.san.median():.4f}; '
               f'ngày có trung vị < 6%: {int((sau.tran < 0.06).sum())}')
    log.append('Theo tháng 2009–2013 (trần | sàn):')
    for k, v in th[(th.index >= pd.Period('2009-01', 'M')) & (th.index <= pd.Period('2013-12', 'M'))].iterrows():
        log.append(f'  {k}: {v.tran:.4f} | {v.san:.4f}')
    log.append('18/08–31/12/2008: ngoài panel; ghi theo nguồn web (Proposal 4.4).')
    th.to_csv(os.path.join(OUT, 'd5_bien_do_theo_thang.csv'))
    open(os.path.join(OUT, 'd5_kiem_dinh.txt'), 'w', encoding='utf-8').write('\n'.join(log) + '\n')
    print('\n'.join(log[:3]))


if __name__ == '__main__':
    main()
