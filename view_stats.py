# view_stats.py
import pandas as pd
import os
import glob

def view_stats():
    """View statistics of processed data"""
    parquet_files = glob.glob("unarxive_parquet/*.parquet")
    
    print("📊 DATASET STATISTICS")
    print("="*60)
    
    total_papers = 0
    for file in parquet_files:
        df = pd.read_parquet(file)
        category = os.path.basename(file).replace('.parquet', '').replace('_final', '').replace('_merged', '')
        count = len(df)
        total_papers += count
        years = df['year'].value_counts().sort_index()
        print(f"\n📁 {category}:")
        print(f"   Papers: {count:,}")
        print(f"   Year range: {years.index.min()} - {years.index.max()}")
        print(f"   Avg abstract length: {df['abstract'].str.len().mean():.0f} chars")
    
    print(f"\n{'='*60}")
    print(f"📈 TOTAL PAPERS: {total_papers:,}")

if __name__ == "__main__":
    view_stats()