import pandas as pd
from datetime import datetime

df = pd.read_csv('test_data/AAPL.csv', sep='\t')

print("原始列名:", df.columns.tolist())

df.columns = df.columns.str.strip()

print("清理后列名:", df.columns.tolist())

df['date'] = df['date'].apply(lambda x: datetime.strptime(x, '%m-%d-%Y').strftime('%Y-%m-%d'))

price_columns = ['close', 'open', 'high', 'low']
for col in price_columns:
    df[col] = df[col].str.replace('$', '').str.strip().astype(float)

df = df.rename(columns={
    'date': 'Date',
    'open': 'Open',
    'high': 'High',
    'low': 'Low',
    'close': 'Close',
    'volumn': 'Volume'
})

df['Adj Close'] = df['Close']

df = df[['Date', 'Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']]

df = df.sort_values('Date')

df.to_csv('test_data/AAPL.csv', index=False)

print(f"转换完成! 共处理 {len(df)} 行数据")
print(f"日期范围: {df['Date'].min()} 到 {df['Date'].max()}")
print(f"\n前5行数据:")
print(df.head())
