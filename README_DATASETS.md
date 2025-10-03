# Dataset Preparation for SMM Paper Table 1 Reproduction

This directory contains comprehensive dataset preparation tools for reproducing Table 1 results from the ICML 2024 paper "Sample-specific Masks for Visual Reprogramming-based Prompting".

## Quick Start

### 1. Prepare Datasets

```bash
# Prepare all automatically downloadable datasets (recommended first step)
python prepare_all_datasets.py --datasets torchvision

# Or prepare everything including manual download instructions
python prepare_all_datasets.py --datasets all
```

### 2. Run Individual Experiments

```bash
# Basic experiments on ready datasets
python instancewise_vp.py --dataset cifar10 --network resnet18 --seed 0
python instancewise_vp.py --dataset cifar100 --network resnet50 --seed 0
python instancewise_vp.py --dataset svhn --network ViT_B32 --seed 0
```

### 3. Run Batch Experiments for Table 1

```bash
# Run all experiments on ready datasets (CIFAR-10/100, SVHN, GTSRB)
python run_table1_experiments.py --datasets ready

# Run with specific configuration
python run_table1_experiments.py --datasets torchvision --networks cnn --seeds 0,1,2
```

## Available Datasets

### Automatically Downloaded (TorchVision)
- **CIFAR-10**: 10 classes, 60k images ✅ Ready
- **CIFAR-100**: 100 classes, 60k images ✅ Ready  
- **SVHN**: 10 classes, 99k images ✅ Ready
- **GTSRB**: 43 classes, 52k images ✅ Ready
- **Flowers102**: 102 flower species ✅ Ready (via TorchVision)
- **Food101**: 101 food categories ✅ Ready (via TorchVision)
- **OxfordPets**: 37 pet breeds ✅ Ready (via TorchVision)

### Manual Download Required
- **DTD**: 47 texture categories - [Download](https://www.robots.ox.ac.uk/~vgg/data/dtd/)
- **EuroSAT**: 10 land use/cover classes - [Download](https://github.com/phelber/EuroSAT)
- **StanfordCars**: 196 car models - [Download](https://ai.stanford.edu/~jkrause/cars/car_dataset.html)
- **SUN397**: 397 scene categories - [Download](https://vision.princeton.edu/projects/2010/SUN/)
- **UCF101**: 101 action classes - [Download](https://www.crcv.ucf.edu/data/UCF101.php)

## File Structure

```
SMM/
├── prepare_all_datasets.py          # Main dataset preparation script
├── run_table1_experiments.py        # Batch experiment runner
├── README_DATASETS.md               # This file
├── instancewise_vp.py               # Modified to support new datasets
├── data/
│   ├── prepare_data.py              # Updated dataset loading
│   └── const.py                     # Dataset constants
└── /dataset/                        # Data storage directory (configurable)
    ├── cifar10/                     # Auto-downloaded
    ├── cifar100/                    # Auto-downloaded
    ├── svhn/                        # Auto-downloaded
    ├── gtsrb/                       # Auto-downloaded
    ├── flowers102/                  # Auto-downloaded
    ├── food101/                     # Auto-downloaded
    ├── oxfordpets/                  # Auto-downloaded
    ├── dtd/                         # Manual download required
    ├── eurosat/                     # Manual download required
    └── DATASETS_INFO.md             # Comprehensive dataset information
```

## Configuration

### Data Path
Modify the data path in `cfg.py`:
```python
data_path = '/your/custom/path/'  # Default: '/dataset/'
```

### Supported Arguments
- `--dataset`: cifar10, cifar100, svhn, gtsrb, dtd, flowers102, food101, oxfordpets
- `--network`: resnet18, resnet50, ViT_B32
- `--mapping_method`: ilm (default), rlm, flm
- `--seed`: Random seed (default: 0)

## Typical Table 1 Experiments

Based on common visual prompting papers, Table 1 likely contains:

1. **Multiple datasets** (8+ datasets for comprehensive evaluation)
2. **Multiple architectures** (ResNet18/50, ViT-B/32)
3. **Multiple seeds** (3-5 seeds for statistical significance)
4. **Different mapping methods** (ILM, RLM, FLM)

Run comprehensive experiments:
```bash
# All ready datasets, all networks, 3 seeds, ILM mapping
python run_table1_experiments.py --datasets ready --networks all --seeds 0,1,2 --mapping_methods ilm

# Specific subset for quick testing
python run_table1_experiments.py --datasets ready --networks cnn --seeds 0 --mapping_methods ilm --dry_run
```

## Results

Results are saved in the `/dataset/` directory with the following structure:
```
/dataset/{dataset}{network}{mapping_method}{seed}{channels}{layers}{patch_size}/
├── best.pth          # Best model checkpoint
├── ckpt.pth          # Latest checkpoint  
└── tensorboard_logs/ # Training logs
```

## Troubleshooting

### Common Issues
1. **"Dataset not found"** - Run `prepare_all_datasets.py` first
2. **"CUDA out of memory"** - Reduce batch size or use smaller networks
3. **Download failures** - Check internet connection and disk space
4. **Manual dataset errors** - Follow specific download instructions in `/dataset/*/README.md`

### Disk Space Requirements
- CIFAR-10/100: ~1GB
- SVHN: ~2GB
- GTSRB: ~1GB  
- Flowers102: ~1GB
- Food101: ~5GB
- OxfordPets: ~1GB
- **Total for auto-download**: ~12GB
- **Additional manual datasets**: ~50GB+

### Memory Requirements
- ResNet18/50: 4-8GB GPU memory
- ViT-B/32: 8-12GB GPU memory
- Reduce `batch_size` in experiments if OOM occurs

## Paper Reference

```bibtex
@inproceedings{cai2024sample,
    title={Sample-specific Masks for Visual Reprogramming-based Prompting},
    author={Chengyi Cai and Zesheng Ye and Lei Feng and Jianzhong Qi and Feng Liu},
    booktitle = {International Conference on Machine Learning (ICML)},
    year={2024}
}
```

For additional datasets and preprocessing details, refer to:
- [ILM-VP Paper](https://github.com/OPTML-Group/ILM-VP) 
- [Original SMM Paper](https://arxiv.org/abs/2406.03150)