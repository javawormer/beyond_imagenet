import os
import tarfile
import shutil
import urllib.request
import torch

from torchvision import datasets, transforms
from torch.utils.data import DataLoader


# ==========================================================
# Download and Extract
# ==========================================================

def download_and_extract_cub(dest_folder="data/CUB_200_2011"):
    url = "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz"
    tgz_path = os.path.join(dest_folder, "CUB_200_2011.tgz")
    os.makedirs(dest_folder, exist_ok=True)

    if not os.path.exists(tgz_path):
        print("Downloading CUB-200-2011...")
        urllib.request.urlretrieve(url, tgz_path)
        print("Download complete.")

    extracted = os.path.join(dest_folder, "CUB_200_2011")

    if not os.path.exists(extracted):
        print("Extracting...")
        with tarfile.open(tgz_path, "r:gz") as tar:
            tar.extractall(dest_folder)
        print("Extraction complete.")

    return extracted


# ==========================================================
# Create train/test folders
# ==========================================================

def create_train_test_split(root):

    train_dir = os.path.join(root, "train")
    test_dir = os.path.join(root, "test")

    if os.path.exists(train_dir) and os.path.exists(test_dir):
        print("Train/Test folders already exist.")
        return

    print("Creating train/test folders...")

    images_file = os.path.join(root, "images.txt")
    split_file = os.path.join(root, "train_test_split.txt")

    with open(images_file) as f:
        images = dict(line.strip().split(" ", 1) for line in f)

    with open(split_file) as f:
        split = dict(line.strip().split() for line in f)

    for image_id, rel_path in images.items():

        src = os.path.join(root, "images", rel_path)

        if split[image_id] == "1":
            dst = os.path.join(train_dir, rel_path)
        else:
            dst = os.path.join(test_dir, rel_path)

        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)

    print("Done.")


# ==========================================================
# Dataloaders
# ==========================================================

def get_dataloaders(data_root, batch_size, img_size=500):

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0), ratio=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        #transforms.RandomVerticalFlip(p=0.5),
        
        transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.0)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),    
        transforms.RandAugment(num_ops=2, magnitude=7),
    
        transforms.ToTensor(),    
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.15), ratio=(0.3, 3.3)),
    
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225])
    ])

    test_transform = transforms.Compose([
        transforms.Resize(img_size), #resize to square will drop perf
        transforms.CenterCrop(img_size),#No cropping may contain more good info
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225])
    ])

    train_dataset = datasets.ImageFolder(
        root=os.path.join(data_root, "train"),
        transform=train_transform)

    test_dataset = datasets.ImageFolder(
        root=os.path.join(data_root, "test"),
        transform=test_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True)

    test_loader = DataLoader(
        test_dataset,
        batch_size=64,
        shuffle=False,
        num_workers=4,
        pin_memory=True)

    print(f"Training images : {len(train_dataset)}")
    print(f"Testing images  : {len(test_dataset)}")
    print(f"Classes         : {len(train_dataset.classes)}")

    return train_loader, test_loader


# ==========================================================
# Main
# ==========================================================

if __name__ == "__main__":

    #root = download_and_extract_cub()
    #print(root)
    #create_train_test_split(root)

    train_loader, test_loader = get_dataloaders(data_root="data/CUB_200_2011/CUB_200_2011",  batch_size=64)
    images, labels = next(iter(train_loader))

    print(images.shape)
    print(labels.shape)