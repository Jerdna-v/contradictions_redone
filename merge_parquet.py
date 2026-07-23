# merge_parquet.py
import pandas as pd
import os
import glob

def merge_category_files(category_key, output_dir="unarxive_parquet"):
    """Merge all batch files for a category into one"""
    pattern = os.path.join(output_dir, f"{category_key}_*.parquet")
    files = glob.glob(pattern)
    
    if not files:
        print(f"No files found for {category_key}")
        return
    
    print(f"Merging {len(files)} files for {category_key}...")
    dfs = []
    for file in files:
        df = pd.read_parquet(file)
        dfs.append(df)
    
    merged_df = pd.concat(dfs, ignore_index=True)
    output_file = os.path.join(output_dir, f"{category_key}_merged.parquet")
    merged_df.to_parquet(output_file, index=False, compression='snappy')
    print(f"✅ Merged {len(merged_df):,} papers to {output_file}")
    
    # Optionally delete batch files
    # for file in files:
    #     if 'final' not in file and 'merged' not in file:
    #         os.remove(file)

if __name__ == "__main__":
    for category in ['cs_AI', 'cs_CL', 'cs_CV', 'cs_ET', 'cs_IR', 
                     'cs_LG', 'cs_MA', 'cs_NE', 'cs_RO']:
        merge_category_files(category)