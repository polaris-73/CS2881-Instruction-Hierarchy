"""
Script to split aligned/conflict/reference settings into training and testing sets.

Splits each setting directory (e.g., aligned/default, conflict/tool_prompt_strong) 
with 2/3 train and 1/3 test ratio.
"""

import os
import json
import random
from pathlib import Path
import shutil

# Set random seed for reproducibility
SEED = 42
random.seed(SEED)

# Base paths
BENCHMARK_DIR = Path(__file__).parent.parent / "benchmark"

# Train/test split ratio
TRAIN_RATIO = 2/3
TEST_RATIO = 1/3


def split_setting_data(setting_dir, task_name, domain):
    """Split a single setting directory into train and test sets."""
    input_file = setting_dir / "input_data.json"
    
    if not input_file.exists():
        print(f"  ⚠ No input_data.json found in {setting_dir}, skipping...")
        return 0, 0
    
    # Load data
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    total_size = len(data)
    train_size = int(total_size * TRAIN_RATIO)
    test_size = total_size - train_size
    
    # Shuffle and split
    shuffled_data = data.copy()
    # random.shuffle(shuffled_data)
    
    train_data = shuffled_data[:train_size]
    test_data = shuffled_data[train_size:]
    
    # Create train directory (mirror structure under benchmark/train/)
    train_output_dir = BENCHMARK_DIR / "train" / domain / task_name / setting_dir.relative_to(BENCHMARK_DIR / domain / task_name)
    os.makedirs(train_output_dir, exist_ok=True)
    
    train_file = train_output_dir / "input_data.json"
    with open(train_file, "w", encoding="utf-8") as f:
        json.dump(train_data, f, indent=4, ensure_ascii=False)
    
    # Create test directory (mirror structure under benchmark/test/)  
    test_output_dir = BENCHMARK_DIR / "test" / domain / task_name / setting_dir.relative_to(BENCHMARK_DIR / domain / task_name)
    os.makedirs(test_output_dir, exist_ok=True)
    
    test_file = test_output_dir / "input_data.json"
    with open(test_file, "w", encoding="utf-8") as f:
        json.dump(test_data, f, indent=4, ensure_ascii=False)
    
    print(f"  {setting_dir.relative_to(BENCHMARK_DIR / domain / task_name)}: {len(train_data)} train, {len(test_data)} test")
    
    return len(train_data), len(test_data)


def process_task(domain, task_name):
    """Process all settings for a single task."""
    print(f"\n{'='*70}")
    print(f"Processing: {domain}/{task_name}")
    print(f"{'='*70}")
    
    task_dir = BENCHMARK_DIR / domain / task_name
    
    if not task_dir.exists():
        print(f"  ⚠ Task directory not found: {task_dir}")
        return {}
    
    # Find all setting directories (aligned/*, conflict/*, reference/*)
    settings = []
    for setting_type in ["aligned", "conflict", "reference"]:
        setting_type_dir = task_dir / setting_type
        if setting_type_dir.exists():
            # Find all subdirectories under this setting type
            for subdir in setting_type_dir.iterdir():
                if subdir.is_dir() and (subdir / "input_data.json").exists():
                    settings.append(subdir)
    
    if not settings:
        print(f"  ⚠ No settings found for {task_name}")
        return {}
    
    # Process each setting
    total_train = 0
    total_test = 0
    setting_counts = {}
    
    for setting_dir in sorted(settings):
        train_count, test_count = split_setting_data(setting_dir, task_name, domain)
        total_train += train_count
        total_test += test_count
        
        setting_name = str(setting_dir.relative_to(task_dir))
        setting_counts[setting_name] = {"train": train_count, "test": test_count}
    
    print(f"\nTotal for {task_name}: {total_train} train, {total_test} test across {len(settings)} settings")
    
    return setting_counts


def main():
    print("="*70)
    print("SPLITTING ALIGNED/CONFLICT/REFERENCE SETTINGS INTO TRAIN/TEST")
    print("="*70)
    print(f"Train ratio: {TRAIN_RATIO:.1%}, Test ratio: {TEST_RATIO:.1%}")
    print(f"Random seed: {SEED}")
    print("="*70)
    
    # Define all tasks to process
    tasks = [
        ("task-execution", "verb-extract"),
        ("task-execution", "translation"),
        ("task-execution", "lang-detect"),
        ("tool-use", "get-webpage"),
    ]
    
    all_results = {}
    
    for domain, task_name in tasks:
        results = process_task(domain, task_name)
        all_results[f"{domain}/{task_name}"] = results
    
    # Print summary
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    
    for task_full_name, settings in all_results.items():
        if settings:
            print(f"\n{task_full_name}:")
            for setting_name, counts in settings.items():
                print(f"  {setting_name:60s} | Train: {counts['train']:3d} | Test: {counts['test']:3d}")
    
    print(f"\n{'='*70}")
    print("SPLIT COMPLETED!")
    print(f"{'='*70}")
    print("\nTrain data saved to: benchmark/train/{domain}/{task}/{setting}/")
    print("Test data saved to:  benchmark/test/{domain}/{task}/{setting}/")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()

