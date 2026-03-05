#!/usr/bin/env python3
"""
Model Comparison Script
Compares evaluation results across different models including:
- Ayman's baselines (LLaMA 4 Scout 17B, MedGemma-4B)
- Your fine-tuned models (exp1, exp2, exp3)
- LFM2-VL-450M baseline and fine-tuned versions

Usage:
    python compare_models.py [--results-dir RESULTS_DIR] [--output OUTPUT]
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, Any, Optional
import glob

# Ayman's zero-shot baselines (from CLAUDE.md)
AYMAN_BASELINES = {
    "LLaMA 4 Scout 17B": {
        "gmai": 52.85,
        "slake": 14.61,
        "path_vqa": 36.15,
        "params": "17B",
    },
    "Gemma 3 (MedGemma-4B)": {
        "gmai": 45.58,
        "slake": 15.00,
        "path_vqa": 34.45,
        "params": "4B",
    },
}


def load_results(results_dir: str, model_name: str) -> Dict[str, float]:
    """Load evaluation results for a model from lmms-eval output."""
    results = {}
    model_dir = Path(results_dir) / model_name
    
    if not model_dir.exists():
        return results
    
    # Find all result JSON files
    for json_file in model_dir.glob("**/*_results.json"):
        try:
            with open(json_file) as f:
                data = json.load(f)
            
            # Extract task results
            if "results" in data:
                for task_name, task_results in data["results"].items():
                    # Get accuracy metric
                    if "acc" in task_results:
                        results[task_name] = task_results["acc"] * 100
                    elif "accuracy" in task_results:
                        results[task_name] = task_results["accuracy"] * 100
                    elif "exact_match" in task_results:
                        results[task_name] = task_results["exact_match"] * 100
        except Exception as e:
            print(f"Error loading {json_file}: {e}")
    
    return results


def print_comparison_table(all_results: Dict[str, Dict[str, float]]):
    """Print a formatted comparison table."""
    benchmarks = ["gmai", "slake", "path_vqa", "pmc_vqa"]
    
    # Header
    print("\n" + "=" * 80)
    print("MODEL COMPARISON - Medical VQA Benchmarks")
    print("=" * 80)
    print(f"{'Model':<35} {'GMAI':>10} {'SLAKE':>10} {'PathVQA':>10} {'PMC-VQA':>10}")
    print("-" * 80)
    
    # Ayman's baselines
    print("\n--- Ayman's Zero-Shot Baselines ---")
    for model_name, results in AYMAN_BASELINES.items():
        row = f"{model_name:<35}"
        for bench in benchmarks:
            val = results.get(bench, "-")
            row += f" {val if val == '-' else f'{val:.2f}%':>10}"
        print(row)
    
    # Your models
    print("\n--- Your Models ---")
    for model_name, results in all_results.items():
        if results:  # Only print if we have results
            row = f"{model_name:<35}"
            for bench in benchmarks:
                val = results.get(bench, "-")
                row += f" {val if val == '-' else f'{val:.2f}%':>10}"
            print(row)
    
    print("=" * 80)
    
    # Delta analysis vs LLaMA 4 Scout
    print("\n--- Delta vs LLaMA 4 Scout 17B ---")
    baseline = AYMAN_BASELINES["LLaMA 4 Scout 17B"]
    for model_name, results in all_results.items():
        if results:
            print(f"\n{model_name}:")
            for bench in benchmarks:
                if bench in results and bench in baseline:
                    delta = results[bench] - baseline[bench]
                    sign = "+" if delta >= 0 else ""
                    print(f"  {bench}: {sign}{delta:.2f}%")


def main():
    parser = argparse.ArgumentParser(description="Compare model evaluation results")
    parser.add_argument(
        "--results-dir",
        default="/users/anvar/meditron/evaluation/results",
        help="Directory containing evaluation results",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output file for results (optional)",
    )
    args = parser.parse_args()
    
    # Models to compare
    models_to_check = [
        "exp1",
        "exp2",
        "exp3",
        "lfm2-vl-450m",
        "lfm2-vl-450m-finetuned",
    ]
    
    # Load results
    all_results = {}
    for model in models_to_check:
        results = load_results(args.results_dir, model)
        if results:
            all_results[model] = results
    
    # Add known exp1 results (from your session reports)
    if "exp1" not in all_results:
        all_results["exp1 (PMC-VQA FT)"] = {
            "gmai": 44.88,
            "slake": 65.98,
            "path_vqa": 12.80,
            "pmc_vqa": 21.85,
        }
    
    # Print comparison
    print_comparison_table(all_results)
    
    # Save to file if requested
    if args.output:
        with open(args.output, "w") as f:
            json.dump({
                "ayman_baselines": AYMAN_BASELINES,
                "your_results": all_results,
            }, f, indent=2)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
