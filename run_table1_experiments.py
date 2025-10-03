#!/usr/bin/env python3
"""
Batch experiment runner for SMM paper Table 1 reproduction.
Runs experiments across all datasets and model configurations.

Usage:
    python run_table1_experiments.py [--datasets all] [--networks all] [--seeds 0,1,2]
"""

import argparse
import subprocess
import sys
import os
from itertools import product
import time

def run_command(cmd, timeout=3600):
    """Run a command with timeout and error handling."""
    print(f"Running: {' '.join(cmd)}")
    try:
        result = subprocess.run(cmd, timeout=timeout, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✓ Success")
            return True
        else:
            print(f"✗ Failed with return code {result.returncode}")
            print(f"Error: {result.stderr}")
            return False
    except subprocess.TimeoutExpired:
        print(f"✗ Timeout after {timeout} seconds")
        return False
    except Exception as e:
        print(f"✗ Error: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description="Run Table 1 experiments for SMM paper")
    parser.add_argument("--datasets", type=str, default="ready",
                       choices=["all", "ready", "torchvision"],
                       help="Which datasets to run experiments on")
    parser.add_argument("--networks", type=str, default="all", 
                       choices=["all", "cnn", "vit"],
                       help="Which networks to use")
    parser.add_argument("--seeds", type=str, default="0,1,2",
                       help="Comma-separated list of seeds")
    parser.add_argument("--mapping_methods", type=str, default="ilm",
                       choices=["ilm", "rlm", "flm", "all"],
                       help="Label mapping methods to use")
    parser.add_argument("--timeout", type=int, default=3600,
                       help="Timeout per experiment in seconds")
    parser.add_argument("--dry_run", action="store_true",
                       help="Print commands without running them")
    
    args = parser.parse_args()
    
    # Define dataset groups
    ready_datasets = ["cifar10", "cifar100", "svhn", "gtsrb"]
    torchvision_datasets = ["cifar10", "cifar100", "svhn", "gtsrb", "flowers102", "food101", "oxfordpets"]
    all_datasets = ["cifar10", "cifar100", "svhn", "gtsrb", "dtd", "flowers102", "food101", "oxfordpets"]
    
    dataset_map = {
        "ready": ready_datasets,
        "torchvision": torchvision_datasets, 
        "all": all_datasets
    }
    
    # Define network groups
    cnn_networks = ["resnet18", "resnet50"]
    vit_networks = ["ViT_B32"]
    all_networks = cnn_networks + vit_networks
    
    network_map = {
        "cnn": cnn_networks,
        "vit": vit_networks,
        "all": all_networks
    }
    
    # Define mapping methods
    if args.mapping_methods == "all":
        mapping_methods = ["ilm", "rlm", "flm"]
    else:
        mapping_methods = [args.mapping_methods]
    
    # Parse seeds
    seeds = [int(s.strip()) for s in args.seeds.split(",")]
    
    # Get selected datasets and networks
    datasets = dataset_map[args.datasets]
    networks = network_map[args.networks]
    
    print(f"SMM Table 1 Experiment Runner")
    print(f"Datasets: {datasets}")
    print(f"Networks: {networks}")
    print(f"Seeds: {seeds}")
    print(f"Mapping methods: {mapping_methods}")
    print(f"Timeout: {args.timeout}s per experiment")
    if args.dry_run:
        print("DRY RUN MODE - No experiments will be executed")
    print("-" * 80)
    
    # Generate all experiment combinations
    experiments = list(product(datasets, networks, seeds, mapping_methods))
    total_experiments = len(experiments)
    
    print(f"Total experiments to run: {total_experiments}")
    print("-" * 80)
    
    successful = 0
    failed = 0
    start_time = time.time()
    
    for i, (dataset, network, seed, mapping_method) in enumerate(experiments, 1):
        print(f"\n[{i}/{total_experiments}] Dataset: {dataset}, Network: {network}, Seed: {seed}, Mapping: {mapping_method}")
        
        cmd = [
            "python", "instancewise_vp.py",
            "--dataset", dataset,
            "--network", network,
            "--seed", str(seed),
            "--mapping_method", mapping_method
        ]
        
        if args.dry_run:
            print(f"Would run: {' '.join(cmd)}")
            continue
        
        success = run_command(cmd, args.timeout)
        if success:
            successful += 1
        else:
            failed += 1
            
        # Print progress
        elapsed = time.time() - start_time
        avg_time = elapsed / i
        estimated_remaining = avg_time * (total_experiments - i)
        
        print(f"Progress: {i}/{total_experiments} ({i/total_experiments*100:.1f}%)")
        print(f"Success: {successful}, Failed: {failed}")
        print(f"Elapsed: {elapsed/3600:.1f}h, Est. remaining: {estimated_remaining/3600:.1f}h")
    
    if not args.dry_run:
        total_time = time.time() - start_time
        print("\n" + "=" * 80)
        print(f"Experiment Summary:")
        print(f"Total experiments: {total_experiments}")
        print(f"Successful: {successful}")
        print(f"Failed: {failed}")
        print(f"Success rate: {successful/total_experiments*100:.1f}%")
        print(f"Total time: {total_time/3600:.1f} hours")
        
        # Create results summary
        results_summary = f"""# SMM Table 1 Experiment Results
        
## Experiment Configuration
- Datasets: {args.datasets} ({len(datasets)} datasets)
- Networks: {args.networks} ({len(networks)} networks)  
- Seeds: {len(seeds)} seeds
- Mapping methods: {len(mapping_methods)} methods
- Total experiments: {total_experiments}

## Results Summary
- Successful: {successful}/{total_experiments} ({successful/total_experiments*100:.1f}%)
- Failed: {failed}/{total_experiments} ({failed/total_experiments*100:.1f}%)
- Total time: {total_time/3600:.1f} hours

## Individual Results
Check the results directories for detailed logs and model checkpoints.

Generated on: {time.strftime('%Y-%m-%d %H:%M:%S')}
"""
        
        with open("TABLE1_EXPERIMENT_RESULTS.md", "w") as f:
            f.write(results_summary)
        
        print(f"\nResults summary saved to: TABLE1_EXPERIMENT_RESULTS.md")

if __name__ == "__main__":
    main()