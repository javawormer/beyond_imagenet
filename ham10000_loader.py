import numpy as np
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from data_loader import *

# Download the HAM10000 dataset
#kaggle datasets download -d kmader/skin-cancer-mnist-ham10000
    
import pandas as pd
import os
import shutil
from sklearn.model_selection import train_test_split
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torch
from torchvision import transforms

class HAM10000Dataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform
        self.classes = sorted(self.df['dx'].unique())
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = self.df.iloc[idx]['image_path']
        label = self.class_to_idx[self.df.iloc[idx]['dx']]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        return image, label



def load_ham10000_dataset(root_dir, test_size=0.10, seed=42):
    # Metadata
    metadata_path = os.path.join(root_dir, "HAM10000_metadata.csv")
    df = pd.read_csv(metadata_path)

    # Combine image paths
    img_dir1 = os.path.join(root_dir, "HAM10000_images_part_1")
    img_dir2 = os.path.join(root_dir, "HAM10000_images_part_2")

    def get_path(img_id):
        fname = img_id + ".jpg"
        if os.path.exists(os.path.join(img_dir1, fname)):
            return os.path.join(img_dir1, fname)
        else:
            return os.path.join(img_dir2, fname)

    df['image_path'] = df['image_id'].apply(get_path)

    # 90% Train / 10% Test
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df['dx'],
        random_state=seed
    )

    return train_df, test_df

def get_class_weights(labels, num_classes=7):

    labels = np.asarray(labels)

    class_counts = np.bincount(
        labels,
        minlength=num_classes
    )

    # Inverse-frequency weighting
    weights = 1.0 / class_counts

    # Normalize so average weight = 1
    weights = weights / weights.mean()

    print("\nHAM10000 class distribution:")
    for i, count in enumerate(class_counts):
        print(f"Class {i}: {count:5d} images")

    print("\nHAM10000 class weights:")
    for i, weight in enumerate(weights):
        print(f"Class {i}: {weight:.4f}")

    return torch.tensor(weights, dtype=torch.float32)

def create_ham10000_loaders(data_root, batch_size=32, img_size=512):
    train_df, test_df = load_ham10000_dataset(data_root)

    # --------------------------------------------------------
    # Class weights -- TRAINING SET ONLY
    # --------------------------------------------------------
    label_map = {
        "akiec": 0,
        "bcc": 1,
        "bkl": 2,
        "df": 3,
        "mel": 4,
        "nv": 5,
        "vasc": 6
    }
    
    train_labels = train_df["dx"].map(label_map).values
    
    class_weights = get_class_weights(train_labels, num_classes=7)
    
    transform_train = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.9, 1.0), ratio=(0.9, 1.0)),
    
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),    
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.98, 1.02)),
    
        #transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),   
        #transforms.RandAugment(num_ops=2, magnitude=5),
        
        transforms.ToTensor(),
    
        transforms.RandomErasing(p=0.20, scale=(0.02, 0.15), ratio=(0.3, 3.3)),
        transforms.Normalize(
            mean=[0.763, 0.546, 0.570],
            std=[0.141, 0.153, 0.170]),    
    ])
    

    transform_eval = transforms.Compose([
        transforms.Resize(img_size+20),
        transforms.CenterCrop(img_size),#No cropping may contain more good info

        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.763, 0.546, 0.570],
            std=[0.141, 0.153, 0.170])
    ])
    
    train_dataset = HAM10000Dataset(train_df, transform=transform_train)
    test_dataset = HAM10000Dataset(test_df, transform=transform_eval)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=100,
        shuffle=False
    )

    return train_loader, test_loader, class_weights

if __name__ == "__main__":

    train_loader, test_loader, class_weights = create_ham10000_loaders("data/ham10000")
    
    images, labels = next(iter(train_loader))
    print(f"Batch images shape: {images.shape}")  # Expect [64, 3, 64, 64]
    print(f"Batch labels shape: {labels.shape}")  # Expect [64]  