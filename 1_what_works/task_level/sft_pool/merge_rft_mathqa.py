"""Merge the RFT shards of sample_rft_mathqa.py into sft/mathqa/{train,test}.parquet (train capped at 60,000 rows, test 1,000).

Usage: merge_rft_mathqa.py RFT_DIR DATA_DIR
"""

import glob, os, sys, pandas as pd

O, DATA_DIR = sys.argv[1], sys.argv[2]
c = ["system", "prompt", "response", "answer"]
df = pd.concat(
    [pd.read_parquet(f) for f in sorted(glob.glob(f"{O}/train_shard*.parquet"))], ignore_index=True
)
os.makedirs(f"{DATA_DIR}/sft/mathqa", exist_ok=True)
df.sample(min(60000, len(df)), random_state=42)[c].to_parquet(
    f"{DATA_DIR}/sft/mathqa/train.parquet", index=False
)
pd.read_parquet(f"{O}/test.parquet")[c].sample(1000, random_state=42).to_parquet(
    f"{DATA_DIR}/sft/mathqa/test.parquet", index=False
)
print("rows kept", len(df))
