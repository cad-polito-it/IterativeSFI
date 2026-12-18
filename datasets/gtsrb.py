import torch
import torchvision
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

def get_gtsrb(root="data",
              num_workers=8,
              train_batch_size=128,
              eval_batch_size=256,
              val_split=0.2,
              seed=42):
    
    gtsrb_mean = (0.3403, 0.3121, 0.3214)
    gtsrb_std = (0.2724, 0.2608, 0.2669)

    transform_train = transforms.Compose([
        transforms.Resize([50, 50]), 
        transforms.RandomRotation(15), 
        transforms.ToTensor(),
        transforms.Normalize(gtsrb_mean, gtsrb_std)
    ])
    
    transform_test = transforms.Compose([
        transforms.Resize([50, 50]),
        transforms.ToTensor(),
        transforms.Normalize(gtsrb_mean, gtsrb_std)
    ])

    full_train_dataset = datasets.GTSRB(root=root, split='train', download=True, transform=transform_train)
    full_val_dataset = datasets.GTSRB(root=root, split='train', download=True, transform=transform_test)
    
    num_train_total = len(full_train_dataset)
    val_size = int(val_split * num_train_total)
    train_size = num_train_total - val_size

    
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    indices = torch.randperm(num_train_total, generator=generator).tolist()
    
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    train_dataset = Subset(full_train_dataset, train_indices)
    val_dataset = Subset(full_val_dataset, val_indices)

    test_dataset = datasets.GTSRB(root=root, split='test', download=True, transform=transform_test)
    
    train_loader = DataLoader(train_dataset, batch_size=train_batch_size, shuffle=True, num_workers=num_workers)
    
    val_loader = DataLoader(val_dataset, batch_size=eval_batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=eval_batch_size, shuffle=False, num_workers=num_workers)
    
    return train_loader, val_loader, test_loader