"""
Helper script to manually download the HuggingFace embeddings model.
Use this if you're experiencing SSL connection errors.

Run: python download_model.py
"""

import os
import sys

def download_model():
    print("="*70)
    print("HuggingFace Model Download Helper")
    print("="*70)
    print("\nThis script will attempt to download the embeddings model.")
    print("If SSL errors occur, you'll need to download manually.\n")
    
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    os.makedirs(cache_dir, exist_ok=True)
    
    print(f"Model: {model_name}")
    print(f"Cache directory: {cache_dir}\n")
    
    try:
        from huggingface_hub import snapshot_download
        print("Attempting to download model...")
        print("This may take several minutes depending on your connection.\n")
        
        snapshot_download(
            repo_id=model_name,
            cache_dir=cache_dir,
            local_files_only=False,
            resume_download=True
        )
        
        print("\n✓ Model downloaded successfully!")
        print("You can now run: python main.py")
        
    except Exception as e:
        error_str = str(e)
        if "SSL" in error_str or "SSLError" in error_str:
            print("\n" + "="*70)
            print("❌ SSL ERROR - Manual Download Required")
            print("="*70)
            print("\nYour network is blocking SSL connections to HuggingFace.")
            print("\nMANUAL DOWNLOAD INSTRUCTIONS:")
            print("\n1. Open your web browser and go to:")
            print(f"   https://huggingface.co/{model_name}/tree/main")
            print("\n2. Download these files:")
            print("   - config.json")
            print("   - modules.json")
            print("   - pytorch_model.bin (or model.safetensors)")
            print("   - tokenizer.json")
            print("   - vocab.txt")
            print("\n3. Create the directory structure:")
            model_cache_path = os.path.join(cache_dir, "hub", "models--sentence-transformers--all-MiniLM-L6-v2", "snapshots", "main")
            print(f"   {model_cache_path}")
            print("\n4. Place all downloaded files in that directory")
            print("\n5. Run: python main.py")
            print("\n" + "="*70)
        else:
            print(f"\n❌ Error: {e}")
            print("\nPlease check your internet connection and try again.")
        
        sys.exit(1)

if __name__ == "__main__":
    download_model()

