"""
D3 - Tải biến vĩ mô gốc (chỉ dùng thư viện chuẩn).

Nguồn:
  FRED (fredgraph.csv): DGS2 (lợi suất TPCP Mỹ 2 năm), T10Y2Y (10 năm trừ 2 năm), VIXCLS (VIX)
  Yahoo Finance (API chart v8, không chính thức): VND=X (USD/VND), ^HSI (Hang Seng)
Khoảng: 01/07/2004 -> 31/12/2025 (từ 2004 để có đoạn khởi động cho EWMA halflife 63 phiên)
Đầu ra: data/raw/fred_<mã>.csv (nguyên văn), data/raw/yahoo_<mã>.json (nguyên văn)
Chạy  : python scripts/d3_tai_vi_mo.py
"""
import os, time, urllib.request
from datetime import datetime, timezone

GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # thư mục gốc repo
RAW = os.path.join(GOC, 'data', 'raw')
FRED = ['DGS2', 'T10Y2Y', 'VIXCLS']
YAHOO = {'VND=X': 'yahoo_VND_X.json', '^HSI': 'yahoo_HSI.json'}
P1 = int(datetime(2004, 7, 1, tzinfo=timezone.utc).timestamp())
P2 = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp())   # đến hết 31/12/2025; phần dư bị cắt khi ghép


def tai(url, ua, lan=5):
    for k in range(lan):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': ua})
            with urllib.request.urlopen(req, timeout=90) as r:
                return r.read()
        except Exception as e:
            if k == lan - 1:
                raise
            print('  thử lại sau lỗi:', type(e).__name__)
            time.sleep(5 * (k + 1))


def main():
    os.makedirs(RAW, exist_ok=True)
    for s in FRED:
        url = f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}&cosd=2004-07-01&coed=2025-12-31'
        b = tai(url, 'thesis-data-script/1.0')   # FRED từ chối User-Agent dạng trình duyệt
        open(os.path.join(RAW, f'fred_{s}.csv'), 'wb').write(b)
        print(s, len(b), 'byte', url)
        time.sleep(1)
    for s, f in YAHOO.items():
        url = (f'https://query1.finance.yahoo.com/v8/finance/chart/{urllib.request.quote(s)}'
               f'?period1={P1}&period2={P2}&interval=1d&events=history')
        b = tai(url, 'Mozilla/5.0')
        open(os.path.join(RAW, f), 'wb').write(b)
        print(s, len(b), 'byte', url)
        time.sleep(1)


if __name__ == '__main__':
    main()
