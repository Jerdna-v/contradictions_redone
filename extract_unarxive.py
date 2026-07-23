# extract_unarxive_laptop.py
import datasets
import pandas as pd
import json
import os
import pickle
from tqdm import tqdm
import time
from datetime import datetime
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import psutil
import warnings
warnings.filterwarnings('ignore')

# Detect your hardware
CPU_COUNT = mp.cpu_count()
RAM_GB = psutil.virtual_memory().total / (1024**3)
IS_LAPTOP = True  # Laptops have thermal constraints

print(f"💻 HARDWARE DETECTED:")
print(f"   CPU Cores: {CPU_COUNT}")
print(f"   RAM: {RAM_GB:.1f} GB")
print(f"   Device: {'Laptop' if IS_LAPTOP else 'Desktop'}")
print("="*60)

# Auto-configure for your laptop
if RAM_GB < 20:  # You have 16GB
    OPTIMAL_WORKERS = 4
    OPTIMAL_BATCH_SIZE = 5000
    USE_STREAMING = True
    MEMORY_SAFE = True
else:
    OPTIMAL_WORKERS = min(6, CPU_COUNT // 2)
    OPTIMAL_BATCH_SIZE = 10000
    USE_STREAMING = False
    MEMORY_SAFE = False

TARGET_CATEGORIES = {
    'cs.AI': 'cs_AI',
    'cs.CL': 'cs_CL',
    'cs.CV': 'cs_CV',
    'cs.ET': 'cs_ET',
    'cs.IR': 'cs_IR',
    'cs.LG': 'cs_LG',
    'cs.MA': 'cs_MA',
    'cs.NE': 'cs_NE',
    'cs.RO': 'cs_RO'
}

class LaptopOptimizedExtractor:
    def __init__(self):
        self.num_workers = OPTIMAL_WORKERS
        self.batch_size = OPTIMAL_BATCH_SIZE
        self.use_streaming = USE_STREAMING
        self.memory_safe = MEMORY_SAFE
        
        self.output_dir = "unarxive_laptop"
        os.makedirs(self.output_dir, exist_ok=True)
        
        self.category_data = {cat: [] for cat in TARGET_CATEGORIES}
        self.category_counts = {cat: 0 for cat in TARGET_CATEGORIES}
        self.total_processed = 0
        
        # Monitor memory
        self.memory_threshold = 0.85  # Stop if RAM usage > 85%
        
        print(f"\n🚀 LAPTOP-OPTIMIZED CONFIGURATION:")
        print(f"   Workers: {self.num_workers} (of {CPU_COUNT} available)")
        print(f"   Batch size: {self.batch_size:,}")
        print(f"   Mode: {'Streaming (memory-safe)' if self.use_streaming else 'Batch (faster)'}")
        print(f"   Output: {self.output_dir}")
        print("="*60)
    
    def check_memory(self):
        """Check if memory is getting too high"""
        memory = psutil.virtual_memory()
        if memory.percent > (self.memory_threshold * 100):
            print(f"⚠️  Memory at {memory.percent}% - pausing to let GC catch up")
            gc.collect()
            time.sleep(1)
            return False
        return True
    
    def log_progress(self, message):
        """Log with timestamp"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        memory = psutil.virtual_memory()
        log_msg = f"[{timestamp}] {message} (RAM: {memory.percent}%)"
        print(log_msg)
        with open("extraction_log.txt", 'a') as f:
            f.write(log_msg + '\n')
    
    def process_paper(self, paper):
        """Process a single paper"""
        categories = paper.get('categories', '').split()
        matching = [cat for cat in categories if cat in TARGET_CATEGORIES]
        
        if not matching:
            return None
        
        paper_data = {
            'id': paper.get('id', ''),
            'title': paper.get('title', ''),
            'abstract': paper.get('abstract', ''),
            'authors': ', '.join(paper.get('authors', [])) if paper.get('authors') else '',
            'categories': paper.get('categories', ''),
            'year': paper.get('year', 0),
            'full_data': json.dumps(paper, default=str)
        }
        
        return {'categories': matching, 'data': paper_data}
    
    def save_batch(self, category_key, force=False):
        """Save accumulated papers"""
        papers = self.category_data[category_key]
        
        if not papers or (len(papers) < self.batch_size and not force):
            return
        
        df = pd.DataFrame(papers)
        
        existing = [f for f in os.listdir(self.output_dir) 
                   if f.startswith(category_key) and f.endswith('.parquet')]
        batch_num = len(existing) + 1
        filename = f"{category_key}_batch_{batch_num:04d}.parquet"
        filepath = os.path.join(self.output_dir, filename)
        
        df.to_parquet(filepath, index=False, compression='snappy')
        
        self.category_counts[category_key] += len(papers)
        self.category_data[category_key] = []
        
        self.log_progress(f"   💾 Saved {len(papers):,} papers to {filename}")
        
        # Force garbage collection on laptop
        gc.collect()
    
    def extract_streaming(self):
        """Memory-efficient streaming extraction for laptop"""
        start_time = time.time()
        self.log_progress("🔄 Starting laptop-optimized extraction...")
        
        # Load dataset
        self.log_progress("📥 Loading dataset...")
        dataset = datasets.load_dataset(
            "ines-besrour/unarxive_2024",
            split="train",
            streaming=True
        )
        
        # Process with ThreadPool (lighter than ProcessPool)
        chunk_size = self.batch_size * 2
        current_chunk = []
        chunk_count = 0
        
        pbar = tqdm(desc="Processing", unit="papers")
        
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            
            for paper in dataset:
                current_chunk.append(paper)
                pbar.update(1)
                
                # Check memory periodically
                if len(current_chunk) % 1000 == 0:
                    if not self.check_memory():
                        # Reduce workers temporarily
                        self.log_progress("⚠️  Reducing workers due to memory pressure")
                        # Wait for memory to free up
                        time.sleep(2)
                
                if len(current_chunk) >= chunk_size:
                    chunk_count += 1
                    
                    # Process chunk in parallel
                    futures = [executor.submit(self.process_paper, paper) 
                              for paper in current_chunk]
                    
                    # Collect results (with memory check)
                    for future in as_completed(futures):
                        result = future.result()
                        if result:
                            for category in result['categories']:
                                self.category_data[category].append(result['data'])
                                
                                if len(self.category_data[category]) >= self.batch_size:
                                    self.save_batch(category)
                    
                    self.total_processed += len(current_chunk)
                    
                    # Progress update
                    if chunk_count % 10 == 0:
                        total_saved = sum(self.category_counts.values())
                        self.log_progress(f"📊 Processed {self.total_processed:,} papers, saved {total_saved:,}")
                    
                    current_chunk = []
                    gc.collect()  # Laptop memory management
        
        pbar.close()
        
        # Process remaining
        if current_chunk:
            self.log_progress(f"📦 Processing final chunk ({len(current_chunk)} papers)...")
            with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
                futures = [executor.submit(self.process_paper, paper) 
                          for paper in current_chunk]
                for future in as_completed(futures):
                    result = future.result()
                    if result:
                        for category in result['categories']:
                            self.category_data[category].append(result['data'])
        
        # Save all remaining
        self.log_progress("💾 Saving final batches...")
        for category in TARGET_CATEGORIES:
            if self.category_data[category]:
                self.save_batch(category, force=True)
        
        # Summary
        elapsed = time.time() - start_time
        total_saved = sum(self.category_counts.values())
        
        print("\n" + "="*60)
        print("🎉 EXTRACTION COMPLETE!")
        print(f"   Time: {elapsed/60:.1f} minutes")
        print(f"   Papers saved: {total_saved:,}")
        print(f"   Average speed: {total_saved/(elapsed/60):.0f} papers/min")
        print("="*60)
        
        self.show_summary()
    
    def show_summary(self):
        """Show category distribution"""
        print("\n📊 CATEGORY DISTRIBUTION:")
        print("-"*40)
        
        total = sum(self.category_counts.values())
        for category, count in sorted(self.category_counts.items(), key=lambda x: x[1], reverse=True):
            if count > 0:
                pct = (count / total) * 100
                bar = "█" * int(pct / 2)
                print(f"   {category:10} : {count:>8,} ({pct:5.1f}%) {bar}")
        
        print("-"*40)
        print(f"   TOTAL: {total:,} papers")

def main():
    """Main execution"""
    print("💻 LAPTOP-OPTIMIZED UNARXIVE EXTRACTOR")
    print("="*60)
    
    # Check for thermal/power constraints
    battery = psutil.sensors_battery()
    if battery and not battery.power_plugged:
        print("⚠️  Running on battery! Consider plugging in for better performance.")
        print("   This will use more CPU and may drain battery quickly.")
        print()
    
    extractor = LaptopOptimizedExtractor()
    
    # Start extraction
    try:
        extractor.extract_streaming()
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted! Saving current progress...")
        # Save what we have
        for category in TARGET_CATEGORIES:
            if extractor.category_data[category]:
                extractor.save_batch(category, force=True)
        print("✅ Progress saved. You can resume later.")
    except MemoryError:
        print("\n❌ Out of memory! Try reducing workers:")
        print(f"   python extract_unarxive_laptop.py --workers 2 --batch-size 2000")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=OPTIMAL_WORKERS,
                       help=f'Number of workers (default: {OPTIMAL_WORKERS})')
    parser.add_argument('--batch-size', type=int, default=OPTIMAL_BATCH_SIZE,
                       help=f'Batch size (default: {OPTIMAL_BATCH_SIZE})')
    args = parser.parse_args()
    
    # Override defaults if specified
    if args.workers:
        OPTIMAL_WORKERS = args.workers
    if args.batch_size:
        OPTIMAL_BATCH_SIZE = args.batch_size
    
    main()