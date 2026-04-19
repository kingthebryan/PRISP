#!/usr/bin/env python3
"""
Generate LoRAs for PER-PCS tasks using Text-to-LoRA
This script creates task-specific LoRAs for all PER-PCS tasks
"""

import sys
import subprocess
import os
from pathlib import Path

# Task descriptions for PER-PCS tasks
TASK_DESCRIPTIONS = {
    "movie_tagging": "Classify movies into one of these 15 specific tags based on their descriptions: sci-fi, based on a book, comedy, action, twist ending, dystopia, dark comedy, classic, psychology, fantasy, romance, thought-provoking, social commentary, violence, or true story.",
    
    "citation":   "Identify the most relevant reference for a given paper title. Select between two candidate references [1],[2].",
    
    "news_headline": "Generate a headline for an article",
    
    "product_rating": "What is the score of the following review on a scale of 1 to 5?",
    
    "scholarly_title": "Generate a title for the following abstract of a paper",
    
    "tweet_paraphrase": "Paraphrase the following text into tweet"
}

# Model configurations
MODELS = {
    "gemma-2b": "trained_t2l/gemma-2b_t2l",
    "qwen-0.6b": "trained_t2l/qwen_0.6b_t2l",
    "llama-2-7b": "trained_t2l/llama_2_7b_t2l",
    "llama-3.1-8b": "trained_t2l/llama_8b_t2l",
}

def generate_lora(model_path: str, task_name: str, description: str, output_base: str):
    """Generate LoRA for a specific task"""
    print(f"\n{'='*80}")
    print(f"Generating LoRA for task: {task_name}")
    print(f"Model: {model_path}")
    print(f"Description: {description[:100]}...")
    print(f"{'='*80}\n")
    
    # Inherit the current environment so Hugging Face auth/token settings are preserved.
    # Do NOT override HF_HOME here, otherwise the subprocess won't see your HF token.
    env = os.environ.copy()
    
    # Run generation command
    cmd = [
        sys.executable, "scripts/generate_lora.py",   # ← 여기! uv 대신 현재 파이썬
        model_path,
        description
    ]
    
    try:
        result = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            check=True
        )
        
        print(result.stdout)
        
        # Extract output path from stdout
        for line in result.stdout.split('\n'):
            if 'Saved lora to' in line:
                lora_path = line.split('Saved lora to')[1].strip()
                print(f"✅ Successfully generated LoRA at: {lora_path}")
                return lora_path
                
    except subprocess.CalledProcessError as e:
        print(f"❌ Error generating LoRA: {e}")
        print(f"STDOUT: {e.stdout}")
        print(f"STDERR: {e.stderr}")
        return None

def main():
    """Main function to generate all LoRAs"""
    script_dir = Path(__file__).parent
    os.chdir(script_dir)
    
    print("="*80)
    print("PER-PCS LoRA Generation using Text-to-LoRA")
    print("="*80)
    
    # Choose model (default: gemma-2b)
    model_name = "qwen-0.6b"
    model_path = MODELS[model_name]
    
    print(f"\nUsing model: {model_name}")
    print(f"Model path: {model_path}\n")
    
    results = {}
    
    # Generate LoRAs for each task
    for task_name, description in TASK_DESCRIPTIONS.items():
        lora_path = generate_lora(
            model_path=model_path,
            task_name=task_name,
            description=description,
            output_base=f"perpcs_loras/{model_name}"
        )
        
        results[task_name] = lora_path
    
    # Print summary
    print("\n" + "="*80)
    print("GENERATION SUMMARY")
    print("="*80)
    for task_name, lora_path in results.items():
        status = "✅" if lora_path else "❌"
        print(f"{status} {task_name}: {lora_path}")
    
    print("\n" + "="*80)
    print("To use these LoRAs in PER-PCS:")
    print("1. Copy the generated LoRA weights to PER-PCS")
    print("2. Modify PER-PCS to load these LoRAs instead of training sharer LoRAs")
    print("3. Adjust alpha and target_modules if needed for compatibility")
    print("="*80)

if __name__ == "__main__":
    main()

