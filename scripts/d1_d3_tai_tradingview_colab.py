"""
D1/D3 - Tải nguồn đối chiếu từ TradingView (chạy trên Google Colab, cùng cách đã dùng cho VN01Y).

Mục đích:
  - HOSE:VNINDEX  -> nguồn thứ hai cho VN-Index (đối chiếu 2005–2008, phân xử 20 phiên CafeF/HOSE lệch nhau)
  - FX_IDC:USDVND -> nguồn thay thế USD/VND (chuỗi Yahoo VND=X không đạt chất lượng)
Thư viện: tvdatafeed (không chính thức): pip install git+https://github.com/rongardF/tvdatafeed.git
Lưu ý:
  - Giữ NGUYÊN VĂN dữ liệu trả về (chỉ đổi tên cột, không lọc, không lấp). Xử lý làm trong d1_vnindex.py / d3_vi_mo.py.
  - Nhãn thời gian của tvdatafeed là giờ UTC lúc mở phiên; ghi cả cột thời gian gốc để kiểm tra lại việc dời ngày.
  - Điều khoản TradingView hạn chế phân phối lại: KHÔNG đưa file lên GitHub (data/ đã nằm trong .gitignore).
Đầu ra: tradingview_VNINDEX.csv, tradingview_USDVND.csv -> chép vào data/raw/
"""
# !pip install -q --no-cache-dir git+https://github.com/rongardF/tvdatafeed.git
import pandas as pd
from tvDatafeed import TvDatafeed, Interval

tv = TvDatafeed()
for symbol, exchange, out in [('VNINDEX', 'HOSE', 'tradingview_VNINDEX.csv'),
                              ('USDVND', 'FX_IDC', 'tradingview_USDVND.csv')]:
    df = tv.get_hist(symbol=symbol, exchange=exchange, interval=Interval.in_daily, n_bars=6000)
    if df is None or df.empty:
        print('Không có dữ liệu:', exchange, symbol)
        continue
    df = df.reset_index().rename(columns={'datetime': 'thoi_gian_goc'})
    df.to_csv(out, index=False)
    print(exchange, symbol, len(df), 'dòng:', df['thoi_gian_goc'].min(), '->', df['thoi_gian_goc'].max())

try:
    from google.colab import files
    files.download('tradingview_VNINDEX.csv')
    files.download('tradingview_USDVND.csv')
except ImportError:
    pass
