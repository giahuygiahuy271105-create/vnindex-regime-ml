"""
D1 - Tải VN-Index 2005–2008 từ CafeF (bản gốc, chưa xử lý).

Nguồn : https://cafef.vn/du-lieu/Ajax/PageNew/DataHistory/PriceHistory.ashx
        (API của trang "Lịch sử giao dịch VNINDEX"; ngày theo dạng MM/DD/YYYY; mỗi trang tối đa 30 dòng)
Đầu ra: data/raw/cafef_vnindex_2005_2008.json.gz  (nguyên văn từng trang trả về, theo năm và số trang)
Chạy  : python scripts/d1_tai_cafef_2005_2008.py   (chỉ dùng thư viện chuẩn)
Kiểm tra trong script: số dòng mỗi năm = TotalCount; không trùng ngày; mọi ngày nằm trong 2005–2008.
"""
import gzip, json, os, time, urllib.request
from datetime import datetime, timezone

URL = ('https://cafef.vn/du-lieu/Ajax/PageNew/DataHistory/PriceHistory.ashx'
       '?Symbol=VNINDEX&StartDate=01/01/{y}&EndDate=12/31/{y}&PageIndex={p}&PageSize=30')
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'raw', 'cafef_vnindex_2005_2008.json.gz')


def lay(y, p):
    req = urllib.request.Request(URL.format(y=y, p=p), headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode('utf-8'))


def main():
    ket_qua = {'nguon': URL, 'thoi_diem_tai_utc': datetime.now(timezone.utc).isoformat(), 'nam': {}}
    for y in range(2005, 2009):
        trang, dong, p = [], [], 1
        while True:
            j = lay(y, p)
            d = j['Data']['Data']
            trang.append({'PageIndex': p, 'raw': j})
            dong += d
            if not d or len(dong) >= j['Data']['TotalCount']:
                break
            p += 1
            time.sleep(0.5)
        tong = trang[0]['raw']['Data']['TotalCount']
        ngay = [x['Ngay'] for x in dong]
        assert len(dong) == tong, (y, len(dong), tong)
        assert len(set(ngay)) == len(ngay), f'trùng ngày năm {y}'
        assert all(n.endswith(str(y)) for n in ngay), f'ngày ngoài năm {y}'
        ket_qua['nam'][str(y)] = trang
        print(y, 'số phiên', tong, 'từ', ngay[-1], 'đến', ngay[0], 'số trang', len(trang))
    with gzip.open(OUT, 'wt', encoding='utf-8') as f:
        json.dump(ket_qua, f, ensure_ascii=False)
    print('Đã ghi', OUT)


if __name__ == '__main__':
    main()
