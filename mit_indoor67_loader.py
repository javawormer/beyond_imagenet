import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

def get_indoor67_dataloaders(data_root, batch_size=32, img_size=512):
    train_dir = data_root+"/train"
    test_dir = data_root+"/test"

    norm_mean = (0.485, 0.456, 0.406)
    norm_std = (0.229, 0.224, 0.22)
    
    train_transform = transforms.Compose([
        #transforms.RandomCrop(32, padding=4), #better
        transforms.RandomResizedCrop(img_size, scale=(0.9, 1.1), ratio=(1.0, 1.0)), #less performant

        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandAugment(num_ops=2, magnitude=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.3, saturation=0.3, hue=0.2),
        
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std)
    ])

    test_transform = transforms.Compose([
        transforms.Resize(img_size),         # Resize shorter edge to 224
        transforms.CenterCrop(img_size),     # Center crop to 224x224

        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std)
    ])

    
    # Load datasets
    train_dataset = datasets.ImageFolder(root=train_dir, transform=train_transform)
    test_dataset = datasets.ImageFolder(root=test_dir, transform=test_transform)
    
    # Data loaders
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

  
    return train_loader, test_loader

if __name__ == "__main__":

    train_loader, test_loader = get_indoor67_dataloaders("data/MIT_Indoor_67",batch_size=32)
    
    images, labels = next(iter(train_loader))
    print(f"Batch images shape: {images.shape}")  # Expect [64, 3, 64, 64]
    print(f"Batch labels shape: {labels.shape}")  # Expect [64] 
 