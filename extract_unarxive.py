import datasets
import pandas as pd
import json
import os
import pickle
from tqdm import tqdm
import time
from datetime import datetime
import signal
import sys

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

CHECKPOINT_FILE = "unarxive_checkpoint.pkl"
OUTPUT_DIR = "unarxive_parquet"
PROGRESS_LOG = "processing_log.txt"

class UnarxiveProcessor:
    def __init__(self):
        self.checkpoint = self.load_checkpoint()
        self.output_dir = OUTPUT_DIR
        os.makedirs(self.output_dir, exist_ok=True)
        self.log_file = PROGRESS_LOG
        self.category_data = {cat: [] for cat in TARGET_CATEGORIES}
        self.processed_count = 0
        self.total_matching = 0
        self.batch_size = 5000
        self.dataset = None
        self.category_stats = {}
        
    def load_checkpoint(self):
        """Load previous progress if available"""
        if os.path.exists(CHECKPOINT_FILE):
            try:
                with open(CHECKPOINT_FILE, 'rb') as f:
                    checkpoint = pickle.load(f)
                print(f"✅ Found checkpoint from {checkpoint.get('timestamp', 'unknown time')}")
                print(f"   Processed: {checkpoint.get('processed_count', 0)} papers")
                print(f"   Completed categories: {checkpoint.get('completed_categories', [])}")
                return checkpoint
            except:
                return {}
        return {}
    
    def save_checkpoint(self):
        """Save current progress"""
        checkpoint = {
            'timestamp': datetime.now().isoformat(),
            'processed_count': self.processed_count,
            'completed_categories': [cat for cat, stats in self.category_stats.items() 
                                   if stats.get('completed', False)],
            'category_stats': self.category_stats,
            'total_matching': self.total_matching
        }
        with open(CHECKPOINT_FILE, 'wb') as f:
            pickle.dump(checkpoint, f)
        self.log_progress(f"Checkpoint saved: {self.processed_count} papers processed")
    
    def log_progress(self, message):
        """Log progress to file and print"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_entry = f"[{timestamp}] {message}"
        print(log_entry)
        with open(self.log_file, 'a') as f:
            f.write(log_entry + '\n')
    
    def load_dataset(self):
        """Load dataset with streaming"""
        self.log_progress("🔄 Loading dataset from HuggingFace...")
        self.dataset = datasets.load_dataset(
            "ines-besrour/unarxive_2024",
            split="train",
            streaming=True
        )
        self.log_progress("✅ Dataset loaded successfully")
        
    def process_category(self, category, category_key):
        """Process a single category"""
        print(f"\n{'='*60}")
        print(f"📂 PROCESSING CATEGORY: {category}")
        print(f"{'='*60}")
        
        # Check if already completed
        if category in self.checkpoint.get('completed_categories', []):
            print(f"⏭️  Category {category} already completed. Skipping...")
            return True
        
        # Reset data for this category
        self.category_data[category_key] = []
        papers_found = 0
        papers_processed = 0
        
        # Show progress bar
        progress_bar = tqdm(desc=f"Scanning for {category}", unit="papers")
        
        # Count total papers first (approximate)
        self.dataset = self.dataset.shuffle()  # Reshuffle to get fresh iterator
        
        for paper in self.dataset:
            progress_bar.update(1)
            
            # Check if paper has target category
            paper_categories = paper.get('categories', '').split()
            
            if category in paper_categories:
                papers_found += 1
                # Process and store
                paper_simple = self.simplify_paper(paper)
                self.category_data[category_key].append(paper_simple)
                papers_processed += 1
                
                # Save batch if threshold reached
                if len(self.category_data[category_key]) >= self.batch_size:
                    self.save_category_batch(category_key, is_final=False)
            
            # Check if we've processed enough for this category (optional limit)
            # Remove this if you want ALL papers for the category
            if papers_found >= 100000:  # Adjust or remove this limit
                break
        
        progress_bar.close()
        
        # Save final batch for this category
        if self.category_data[category_key]:
            self.save_category_batch(category_key, is_final=True)
        
        # Update stats
        self.category_stats[category] = {
            'completed': True,
            'papers_found': papers_found,
            'papers_saved': papers_processed,
            'timestamp': datetime.now().isoformat()
        }
        
        self.log_progress(f"✅ Category {category} completed: {papers_processed} papers saved")
        self.save_checkpoint()
        
        return True
    
    def simplify_paper(self, paper):
        """Convert paper to simplified dictionary"""
        return {
            'id': paper.get('id', ''),
            'title': paper.get('title', ''),
            'abstract': paper.get('abstract', ''),
            'authors': ', '.join(paper.get('authors', [])) if paper.get('authors') else '',
            'categories': paper.get('categories', ''),
            'year': paper.get('year', 0),
            'full_data': json.dumps(paper, default=str)
        }
    
    def save_category_batch(self, category_key, is_final=False):
        """Save batch of papers for a category"""
        if not self.category_data[category_key]:
            return
        
        df = pd.DataFrame(self.category_data[category_key])
        
        # Determine filename
        if is_final:
            filename = f"{category_key}_final.parquet"
        else:
            batch_num = len([f for f in os.listdir(self.output_dir) 
                           if f.startswith(category_key) and f.endswith('.parquet')]) + 1
            filename = f"{category_key}_batch_{batch_num:04d}.parquet"
        
        filepath = os.path.join(self.output_dir, filename)
        df.to_parquet(filepath, index=False, compression='snappy')
        
        self.log_progress(f"   💾 Saved {len(self.category_data[category_key])} papers to {filename}")
        
        # Clear the batch
        self.category_data[category_key] = []
        
        # Update stats
        if category_key not in self.category_stats:
            self.category_stats[category_key] = {'saved_batches': 0, 'total_saved': 0}
        self.category_stats[category_key]['saved_batches'] += 1
        self.category_stats[category_key]['total_saved'] = len(df)
    
    def show_summary(self):
        """Display summary of all processed categories"""
        print("\n" + "="*60)
        print("📊 PROCESSING SUMMARY")
        print("="*60)
        
        total_papers = 0
        for category, key in TARGET_CATEGORIES.items():
            stats = self.category_stats.get(category, {})
            if stats.get('completed', False):
                count = stats.get('papers_saved', 0)
                total_papers += count
                print(f"✅ {category:10} : {count:>8,} papers")
            else:
                print(f"⏳ {category:10} : Not processed yet")
        
        print("="*60)
        print(f"📈 Total papers processed: {total_papers:,}")
        print(f"📁 Output directory: {self.output_dir}")
        print(f"📝 Log file: {self.log_file}")
        print("="*60)
    
    def interactive_process(self):
        """Process categories interactively with user confirmation"""
        self.load_dataset()
        
        # Get all papers first to know what's available
        self.log_progress("🔍 Scanning dataset to find matching papers...")
        
        # Count papers per category
        category_counts = {cat: 0 for cat in TARGET_CATEGORIES}
        sample_papers = {cat: None for cat in TARGET_CATEGORIES}
        
        print("📊 Scanning dataset (this may take a moment)...")
        for paper in tqdm(self.dataset, desc="Counting papers by category", unit="papers"):
            paper_categories = paper.get('categories', '').split()
            for cat in TARGET_CATEGORIES:
                if cat in paper_categories:
                    category_counts[cat] += 1
                    if sample_papers[cat] is None:
                        sample_papers[cat] = paper
        
        self.total_matching = sum(category_counts.values())
        self.log_progress(f"📊 Found {self.total_matching} total matching papers across all categories")
        
        # Display counts
        print("\n📊 Available papers per category:")
        for cat, count in category_counts.items():
            print(f"   {cat:10} : {count:>8,} papers")
        
        # Process each category
        for category, category_key in TARGET_CATEGORIES.items():
            # Check if already completed
            if category in self.checkpoint.get('completed_categories', []):
                print(f"\n⏭️  Category {category} already completed!")
                continue
            
            if category_counts[category] == 0:
                print(f"\n⚠️  No papers found for category {category}")
                continue
            
            print(f"\n{'#'*60}")
            print(f"📋 CATEGORY: {category}")
            print(f"   Papers available: {category_counts[category]:,}")
            if sample_papers[category]:
                sample_title = sample_papers[category].get('title', 'N/A')[:100]
                print(f"   Sample paper: {sample_title}...")
            print(f"{'#'*60}")
            
            # Ask user for confirmation
            while True:
                response = input(f"\n🔄 Process category '{category}'? (y/n/skip/stop/auto): ").lower()
                if response in ['y', 'yes', '']:
                    self.process_category(category, category_key)
                    break
                elif response in ['n', 'no']:
                    print(f"⏭️  Skipping category {category}")
                    break
                elif response in ['skip']:
                    print(f"⏭️  Skipping category {category}")
                    break
                elif response in ['stop']:
                    print("🛑 Stopping processing")
                    self.save_checkpoint()
                    self.show_summary()
                    return
                elif response in ['auto']:
                    print("🤖 Auto-processing all remaining categories...")
                    # Process remaining categories automatically
                    remaining_cats = [(c, k) for c, k in TARGET_CATEGORIES.items() 
                                    if c not in self.checkpoint.get('completed_categories', [])]
                    for rem_cat, rem_key in remaining_cats:
                        if category_counts[rem_cat] > 0:
                            self.process_category(rem_cat, rem_key)
                    self.show_summary()
                    return
        
        self.show_summary()
    
    def signal_handler(self, sig, frame):
        """Handle Ctrl+C gracefully"""
        print("\n\n⚠️  Interrupt received! Saving checkpoint...")
        self.save_checkpoint()
        print("✅ Checkpoint saved. You can resume later.")
        sys.exit(0)

def main():
    """Main execution"""
    print("🚀 UNARXIVE 2024 DATA EXTRACTOR")
    print("="*60)
    print(f"📂 Output directory: {OUTPUT_DIR}")
    print(f"📝 Checkpoint file: {CHECKPOINT_FILE}")
    print(f"📊 Target categories: {len(TARGET_CATEGORIES)}")
    print("="*60)
    
    processor = UnarxiveProcessor()
    
    # Set up signal handler for graceful shutdown
    signal.signal(signal.SIGINT, processor.signal_handler)
    
    try:
        processor.interactive_process()
    except KeyboardInterrupt:
        print("\n\n⚠️  Process interrupted by user")
        processor.save_checkpoint()
        processor.show_summary()
    except Exception as e:
        print(f"\n❌ Error occurred: {e}")
        processor.save_checkpoint()
        raise

if __name__ == "__main__":
    main()