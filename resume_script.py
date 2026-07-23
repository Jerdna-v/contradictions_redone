# resume_unarxive.py
import pickle
import os

def show_checkpoint():
    if os.path.exists("unarxive_checkpoint.pkl"):
        with open("unarxive_checkpoint.pkl", 'rb') as f:
            checkpoint = pickle.load(f)
        print("📊 CHECKPOINT STATUS")
        print("="*50)
        print(f"Timestamp: {checkpoint.get('timestamp', 'N/A')}")
        print(f"Total processed: {checkpoint.get('processed_count', 0):,}")
        completed = checkpoint.get('completed_categories', [])
        print(f"Completed categories: {len(completed)}")
        for cat in completed:
            print(f"  ✅ {cat}")
        pending = [cat for cat in ['cs.AI', 'cs.CL', 'cs.CV', 'cs.ET', 'cs.IR', 
                                   'cs.LG', 'cs.MA', 'cs.NE', 'cs.RO'] 
                  if cat not in completed]
        if pending:
            print(f"Pending categories: {len(pending)}")
            for cat in pending:
                print(f"  ⏳ {cat}")
    else:
        print("❌ No checkpoint found")

if __name__ == "__main__":
    show_checkpoint()