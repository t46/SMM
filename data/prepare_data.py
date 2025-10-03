import os
from torch.utils.data import DataLoader
from torchvision import datasets

from .const import GTSRB_LABEL_MAP


def refine_classnames(class_names):
    for i, class_name in enumerate(class_names):
        class_names[i] = class_name.lower().replace('_', ' ').replace('-', ' ')
    return class_names

def prepare_additive_data(dataset, data_path, preprocess, test_process=None, batch_size=256, shuffle=True):
    data_path = os.path.join(data_path, dataset)
    if not test_process:
        test_process = preprocess
    if dataset == "cifar10":
        train_data = datasets.CIFAR10(root = data_path, train = True, download = False, transform = preprocess)
        test_data = datasets.CIFAR10(root = data_path, train = False, download = False, transform = test_process)
        class_names = refine_classnames(test_data.classes)
        loaders = {
            'train': DataLoader(train_data, batch_size, shuffle = shuffle, num_workers=8),
            'test': DataLoader(test_data, batch_size, shuffle = False, num_workers=8),
        }
    elif dataset == "cifar100":
        train_data = datasets.CIFAR100(root = data_path, train = True, download = False, transform = preprocess)
        test_data = datasets.CIFAR100(root = data_path, train = False, download = False, transform = test_process)
        class_names = refine_classnames(test_data.classes)
        loaders = {
            'train': DataLoader(train_data, batch_size, shuffle = shuffle, num_workers=8),
            'test': DataLoader(test_data, batch_size, shuffle = False, num_workers=8),
        }
    elif dataset == "svhn":
        train_data = datasets.SVHN(root = data_path, split="train", download = False, transform = preprocess)
        test_data = datasets.SVHN(root = data_path, split="test", download = False, transform = test_process)
        class_names = [f'{i}' for i in range(10)]
        loaders = {
            'train': DataLoader(train_data, batch_size, shuffle = shuffle, num_workers=8),
            'test': DataLoader(test_data, batch_size, shuffle = False, num_workers=8),
        }
    elif dataset == "gtsrb":
        train_data = datasets.GTSRB(root = data_path, split="train", download = True, transform = preprocess)
        test_data = datasets.GTSRB(root = data_path, split="test", download = True, transform = test_process)
        class_names = refine_classnames(list(GTSRB_LABEL_MAP.values()))
        loaders = {
            'train': DataLoader(train_data, batch_size, shuffle = shuffle, num_workers=8),
            'test': DataLoader(test_data, batch_size, shuffle = False, num_workers=8),
        }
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
            
    elif dataset == "oxfordpets":
        # Oxford-IIIT Pet Dataset
        try:
            train_data = datasets.OxfordIIITPet(root=data_path, split="trainval", download=True, transform=preprocess)
            test_data = datasets.OxfordIIITPet(root=data_path, split="test", download=True, transform=test_process)
            class_names = refine_classnames([cls.replace('_', ' ') for cls in train_data.classes])
            loaders = {
                'train': DataLoader(train_data, batch_size, shuffle=shuffle, num_workers=8),
                'test': DataLoader(test_data, batch_size, shuffle=False, num_workers=8),
            }
        except Exception as e:
            raise NotImplementedError(f"OxfordPets dataset preparation failed: {e}")
    else:
        raise NotImplementedError(f"{dataset} not supported")

    return loaders, class_names
