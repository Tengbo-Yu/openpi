import glob, os
import pandas as pd
import pyarrow.parquet as pq

paths = sorted(glob.glob('/data0/tengbo/openpi/data/json_test_1125/data/chunk-000/episode_000000.parquet'))
if not paths:
    print('No parquet files found at /home/tengbo/openpi/data/tube_1111/data/chunk-000')
else:
    for p in paths[:3]:
        print('File:', p)
        try:
            # Read schema
            schema = pq.read_schema(p)
            print('Schema fields:', schema.names)
            
            # Read data with pandas to show head
            df = pd.read_parquet(p)
            print(f'\nDataFrame shape: {df.shape}')
            print(f'\nColumn names: {df.columns.tolist()}')
            print(f'\nData types:\n{df.dtypes}')
            print(f'\nFirst 5 rows:\n{df.head()}')
            
            # Show unique episode_index if exists
            if 'episode_index' in df.columns:
                print(f'\nUnique episode_index values: {sorted(df["episode_index"].unique())}')
                print(f'Total episodes: {df["episode_index"].nunique()}')
                
        except Exception as e:
            print('Error reading parquet:', e)
        print('-'*60)