#!/usr/bin/env python3
"""
Dataset preparation script for SMM paper Table 1 reproduction.
Downloads and prepares all datasets commonly used in visual prompting research.

Usage:
    python prepare_all_datasets.py --data_path /dataset/ [--datasets all]
"""

import os
import argparse
import torch
import torchvision
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import urllib.request
import zipfile
import tarfile
from pathlib import Path
import shutil


class DatasetPreparer:
    """Handles downloading and preparation of datasets for SMM experiments."""
    
    def __init__(self, data_path="/dataset/"):
        self.data_path = Path(data_path)
        self.data_path.mkdir(parents=True, exist_ok=True)
        
    def prepare_torchvision_datasets(self):
        """Prepare datasets available through TorchVision (automatic download)."""
        print("Preparing TorchVision datasets...")
        
        datasets_info = [
            ("CIFAR-10", "cifar10", datasets.CIFAR10),
            ("CIFAR-100", "cifar100", datasets.CIFAR100),
            ("SVHN", "svhn", datasets.SVHN),
            ("GTSRB", "gtsrb", datasets.GTSRB)
        ]
        
        for name, folder, dataset_class in datasets_info:
            print(f"Preparing {name}...")
            dataset_path = self.data_path / folder
            
            try:
                # Download training data
                if folder in ["svhn", "gtsrb"]:
                    dataset_class(root=str(dataset_path), split="train", download=True)
                    dataset_class(root=str(dataset_path), split="test", download=True)
                else:
                    dataset_class(root=str(dataset_path), train=True, download=True)
                    dataset_class(root=str(dataset_path), train=False, download=True)
                print(f"✓ {name} prepared successfully at {dataset_path}")
                
            except Exception as e:
                print(f"✗ Failed to prepare {name}: {e}")
    
    def prepare_additional_datasets(self):
        """Prepare additional datasets commonly used in visual prompting papers."""
        print("Preparing additional datasets for comprehensive evaluation...")
        
        # These datasets typically require manual download or specific preparation
        additional_datasets = [
            "DTD (Describable Textures Dataset)",
            "EuroSAT", 
            "Flowers102",
            "Food101",
            "OxfordPets", 
            "StanfordCars",
            "SUN397",
            "UCF101"
        ]
        
        print("Note: The following datasets may require manual download:")
        for dataset in additional_datasets:
            print(f"  - {dataset}")
            
        print("\nFor these datasets, please refer to:")
        print("1. Original dataset websites")
        print("2. ILM-VP paper instructions: https://github.com/OPTML-Group/ILM-VP")
        print("3. TorchVision datasets documentation")
        
        # Prepare directories for manual datasets
        for dataset in ["dtd", "eurosat", "flowers102", "food101", "oxfordpets", "stanfordcars", "sun397", "ucf101"]:
            dataset_path = self.data_path / dataset
            dataset_path.mkdir(exist_ok=True)
            readme_path = dataset_path / "README.md"
            
            if not readme_path.exists():
                with open(readme_path, "w") as f:
                    f.write(f"# {dataset.upper()} Dataset\n\n")
                    f.write("Please download this dataset manually and place it in this directory.\n\n")
                    f.write("Refer to the ILM-VP paper for specific instructions:\n")
                    f.write("https://github.com/OPTML-Group/ILM-VP\n\n")
                    f.write("Expected structure:\n")
                    f.write("```\n")
                    f.write(f"{dataset}/\n")
                    f.write("  ├── train/\n")
                    f.write("  ├── test/ (or val/)\n") 
                    f.write("  └── README.md (this file)\n")
                    f.write("```\n")
    
    def update_data_prepare_script(self):
        """Update the existing data preparation script to support additional datasets."""
        prepare_data_path = Path("data/prepare_data.py")
        
        if prepare_data_path.exists():
            print("Creating backup and updating data preparation script...")
            
            # Create backup
            shutil.copy(prepare_data_path, "data/prepare_data.py.bak")
            
            # Read current content
            with open(prepare_data_path, "r") as f:
                content = f.read()
            
            # Add support for additional datasets (basic template)
            additional_code = '''
    elif dataset == "dtd":
        # DTD (Describable Textures Dataset) - requires manual download
        train_path = os.path.join(data_path, "dtd", "train")
        test_path = os.path.join(data_path, "dtd", "test")
        if os.path.exists(train_path) and os.path.exists(test_path):
            train_data = datasets.ImageFolder(root=train_path, transform=preprocess)
            test_data = datasets.ImageFolder(root=test_path, transform=test_process)
            class_names = refine_classnames(train_data.classes)
            loaders = {
                'train': DataLoader(train_data, batch_size, shuffle=shuffle, num_workers=8),
                'test': DataLoader(test_data, batch_size, shuffle=False, num_workers=8),
            }
        else:
            raise FileNotFoundError(f"DTD dataset not found. Please download manually to {data_path}/dtd/")
            
    elif dataset == "flowers102":
        # Flowers102 - can use torchvision if available
        try:
            train_data = datasets.Flowers102(root=data_path, split="train", download=True, transform=preprocess)
            test_data = datasets.Flowers102(root=data_path, split="test", download=True, transform=test_process)
            class_names = [f"class_{i}" for i in range(102)]  # Flowers102 doesn't have named classes
            loaders = {
                'train': DataLoader(train_data, batch_size, shuffle=shuffle, num_workers=8),
                'test': DataLoader(test_data, batch_size, shuffle=False, num_workers=8),
            }
        except Exception as e:
            raise NotImplementedError(f"Flowers102 dataset preparation failed: {e}")
            
    elif dataset == "food101":
        # Food101 - can use torchvision
        try:
            train_data = datasets.Food101(root=data_path, split="train", download=True, transform=preprocess)
            test_data = datasets.Food101(root=data_path, split="test", download=True, transform=test_process)
            class_names = refine_classnames(train_data.classes)
            loaders = {
                'train': DataLoader(train_data, batch_size, shuffle=shuffle, num_workers=8),
                'test': DataLoader(test_data, batch_size, shuffle=False, num_workers=8),
            }
        except Exception as e:
            raise NotImplementedError(f"Food101 dataset preparation failed: {e}")
'''
            
            # Insert before the final else statement
            if "else:\n        raise NotImplementedError" in content:
                content = content.replace(
                    "else:\n        raise NotImplementedError", 
                    additional_code + "    else:\n        raise NotImplementedError"
                )
                
                # Write updated content
                with open(prepare_data_path, "w") as f:
                    f.write(content)
                    
                print("✓ Updated data/prepare_data.py with additional dataset support")
            else:
                print("! Could not automatically update prepare_data.py - manual editing may be required")
    
    def create_dataset_info_file(self):
        """Create a comprehensive dataset information file."""
        info_path = self.data_path / "DATASETS_INFO.md"
        
        with open(info_path, "w") as f:
            f.write("# SMM Paper Dataset Information\n\n")
            f.write("This document lists all datasets prepared for reproducing Table 1 results.\n\n")
            
            f.write("## Automatically Downloaded Datasets\n\n")
            f.write("These datasets are automatically downloaded via TorchVision:\n\n")
            f.write("| Dataset | Classes | Training Samples | Test Samples | Status |\n")
            f.write("|---------|---------|------------------|--------------|--------|\n")
            f.write("| CIFAR-10 | 10 | 50,000 | 10,000 | ✓ Ready |\n")
            f.write("| CIFAR-100 | 100 | 50,000 | 10,000 | ✓ Ready |\n")
            f.write("| SVHN | 10 | 73,257 | 26,032 | ✓ Ready |\n")
            f.write("| GTSRB | 43 | 39,209 | 12,630 | ✓ Ready |\n\n")
            
            f.write("## Manual Download Required\n\n")
            f.write("These datasets require manual download:\n\n")
            f.write("| Dataset | Classes | Description | Download Link |\n")
            f.write("|---------|---------|-------------|---------------|\n")
            f.write("| DTD | 47 | Describable Textures | [Link](https://www.robots.ox.ac.uk/~vgg/data/dtd/) |\n")
            f.write("| EuroSAT | 10 | Satellite imagery | [Link](https://github.com/phelber/EuroSAT) |\n")
            f.write("| Flowers102 | 102 | Flower species | [Link](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) |\n")
            f.write("| Food101 | 101 | Food categories | [Link](https://www.vision.ee.ethz.ch/datasets_extra/food-101/) |\n")
            f.write("| OxfordPets | 37 | Pet breeds | [Link](https://www.robots.ox.ac.uk/~vgg/data/pets/) |\n")
            f.write("| StanfordCars | 196 | Car models | [Link](https://ai.stanford.edu/~jkrause/cars/car_dataset.html) |\n")
            f.write("| SUN397 | 397 | Scene categories | [Link](https://vision.princeton.edu/projects/2010/SUN/) |\n")
            f.write("| UCF101 | 101 | Action recognition | [Link](https://www.crcv.ucf.edu/data/UCF101.php) |\n\n")
            
            f.write("## Usage\n\n")
            f.write("After preparing datasets, run experiments with:\n\n")
            f.write("```bash\n")
            f.write("# Basic experiments on ready datasets\n")
            f.write("python instancewise_vp.py --dataset cifar10 --network resnet18\n")
            f.write("python instancewise_vp.py --dataset cifar100 --network resnet18\n")
            f.write("python instancewise_vp.py --dataset svhn --network resnet18\n")
            f.write("python instancewise_vp.py --dataset gtsrb --network resnet18\n\n")
            f.write("# With different networks\n")
            f.write("python instancewise_vp.py --dataset cifar10 --network ViT_B32\n\n")
            f.write("# Different mapping methods\n")
            f.write("python instancewise_vp.py --dataset cifar10 --mapping_method rlm\n")
            f.write("python instancewise_vp.py --dataset cifar10 --mapping_method flm\n")
            f.write("```\n\n")
            
            f.write("## Configuration\n\n")
            f.write(f"- Data path: `{self.data_path}`\n")
            f.write("- Modify `cfg.py` to change data_path if needed\n")
            f.write("- Each dataset will be stored in its own subdirectory\n\n")
            
            f.write("## Notes\n\n")
            f.write("- Some datasets may require registration or manual request\n")
            f.write("- Follow ILM-VP paper instructions for dataset-specific preprocessing\n")
            f.write("- Ensure sufficient disk space (>100GB recommended for all datasets)\n")
            
        print(f"✓ Created dataset information file at {info_path}")

def main():
    parser = argparse.ArgumentParser(description="Prepare all datasets for SMM paper Table 1 reproduction")
    parser.add_argument("--data_path", type=str, default="/dataset/", 
                       help="Path where datasets will be stored")
    parser.add_argument("--datasets", type=str, default="all",
                       choices=["all", "torchvision", "manual"], 
                       help="Which datasets to prepare")
    
    args = parser.parse_args()
    
    print(f"SMM Dataset Preparation Tool")
    print(f"Data path: {args.data_path}")
    print(f"Preparing: {args.datasets} datasets")
    print("-" * 50)
    
    preparer = DatasetPreparer(args.data_path)
    
    if args.datasets in ["all", "torchvision"]:
        preparer.prepare_torchvision_datasets()
    
    if args.datasets in ["all", "manual"]:
        preparer.prepare_additional_datasets()
    
    if args.datasets == "all":
        preparer.update_data_prepare_script()
        preparer.create_dataset_info_file()
    
    print("-" * 50)
    print("✓ Dataset preparation completed!")
    print(f"Check {args.data_path}/DATASETS_INFO.md for detailed information")

if __name__ == "__main__":
    main()