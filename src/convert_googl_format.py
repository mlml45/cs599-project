import pandas as pd
from datetime import datetime

df = pd.read_csv('test_data/GOOGL.csv')

print("原始列名:", df.columns.tolist())

df = df.rename(columns={
    'Close/Last': 'Close'
})

price_columns = ['Close', 'Open', 'High', 'Low']
for col in price_columns:
    df[col] = df[col].str.replace('$', '').str.strip().astype(float)

df['Date'] = df['Date'].apply(lambda x: datetime.strptime(x, '%m/%d/%Y').strftime('%Y-%m-%d'))

df['Adj Close'] = df['Close']

df = df[['Date', 'Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']]

df = df.sort_values('Date')

df.to_csv('test_data/GOOGL.csv', index=False)

print(f"转换完成! 共处理 {len(df)} 行数据")
print(f"日期范围: {df['Date'].min()} 到 {df['Date'].max()}")
print(f"\n前5行数据:")
print(df.head())
