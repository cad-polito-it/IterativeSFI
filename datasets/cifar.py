import torch
import torchvision
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from transformers import ViTImageProcessor

def get_cifar10(root="data",
                num_workers=8,
                train_batch_size=128,
                eval_batch_size=256,
                val_split=0.2,
                test_image_per_class=None,
                seed=42,
                vit = False):     
    if not vit:
        train_split = 1 - val_split
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),                                       # Crop the image to 32x32
            transforms.RandomHorizontalFlip(),                                          # Data Augmentation
            transforms.ToTensor(),                                                      # Transform from image to pytorch tensor
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),   # Normalize the data (stability for training)
        ])
        transform_test = transforms.Compose([
            transforms.CenterCrop(32),                                                  # Crop the image to 32x32
            transforms.ToTensor(),                                                      # Transform from image to pytorch tensor
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),   # Normalize the data (stability for training)
        ])

        train_dataset = CIFAR10(root,
                                train=True,
                                transform=transform_train,
                                download=True)
        test_dataset = CIFAR10(root,
                            train=False,
                            transform=transform_test,
                            download=True)

        if test_image_per_class is not None:
            selected_test_list = []
            image_class_counter = [0] * 10
            for test_image in test_dataset:
                if image_class_counter[test_image[1]] < test_image_per_class:
                    selected_test_list.append(test_image)
                    image_class_counter[test_image[1]] += 1
            test_dataset = selected_test_list

        train_split_length = int(len(train_dataset) * train_split)
        val_split_length = len(train_dataset) - train_split_length
        train_subset, val_subset = torch.utils.data.random_split(train_dataset,
                                                                lengths=[train_split_length, val_split_length],
                                                                generator=torch.Generator().manual_seed(1234))

        train_loader = torch.utils.data.DataLoader(dataset=train_subset,
                                                batch_size=train_batch_size,
                                                shuffle=True)
        val_loader = torch.utils.data.DataLoader(dataset=val_subset,
                                                batch_size=train_batch_size,
                                                #  shuffle=True)
                                                shuffle=False)

        test_loader = torch.utils.data.DataLoader(dataset=test_dataset,
                                                batch_size=eval_batch_size,
                                                shuffle=False)

        print('CIFAR10 Dataset loaded')

        return train_loader, val_loader, test_loader
    else:
        model_id = 'verypro/vit-base-patch16-224-cifar10'
        image_processor = ViTImageProcessor.from_pretrained(model_id)
        # 3. Definizione delle trasformazioni coerenti con ViTImageProcessor
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=image_processor.image_mean,
                std=image_processor.image_std
            )
        ])
    
        # 4. Caricamento del Test Set CIFAR-10 e DataLoader
        test_dataset = datasets.CIFAR10(
            root=root,
            train=False,
            download=True,
            transform=transform
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=64,
            shuffle=False,
            num_workers=2
        )
        return None, None, test_loader