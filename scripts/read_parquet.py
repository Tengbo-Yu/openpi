import glob, os
import pyarrow as pa
import pyarrow.parquet as pq

paths = sorted(glob.glob('/home/tengbo/openpi/data/yellow_and_blue_merge/data/chunk-000/episode_000143.parquet'))
if not paths:
    print('No parquet files found at /home/tengbo/openpi/data/tube_1111/data/chunk-000')
else:
    for p in paths[:3]:
        print('File:', p)
        try:
            schema = pq.read_schema(p)
            print('Schema fields:', schema.names)
            has_idx = 'episode_index' in schema.names
            print('episode_index present:', has_idx)
            if has_idx:
                tbl = pq.read_table(p, columns=['episode_index'])
                arr = tbl['episode_index'].combine_chunks()
                vals = arr.to_pylist()
                uniq = sorted(set(vals))
                print('unique episode_index values (first up to 10):', uniq[:10])
                print('first 10 values:', vals[:10])
        except Exception as e:
            print('Error reading parquet:', e)
        print('-'*60)