import os
import torch
import numpy as np
import scipy.io as sio
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
class PA100KDataset(Dataset):
    def __init__(self, root_dir, split='test', transform=None):
        self.root_dir = root_dir
        self.split = split
        self.img_dir = os.path.join(root_dir, 'data', 'release_data', 'release_data')
        mat_path = os.path.join(root_dir, 'annotation', 'annotation.mat')
        if not os.path.exists(mat_path):
            raise FileNotFoundError(f"Không tìm thấy {mat_path}")
        mat = sio.loadmat(mat_path)
        self.attributes = [attr[0][0] for attr in mat['attributes']]
        self.num_classes = len(self.attributes)
        if split == 'train':
            self.img_names = [name[0][0] for name in mat['train_images_name']]
            self.labels = mat['train_label']
        elif split == 'val':
            self.img_names = [name[0][0] for name in mat['val_images_name']]
            self.labels = mat['val_label']
        else: 
            self.img_names = [name[0][0] for name in mat['test_images_name']]
            self.labels = mat['test_label']
        if transform:
            self.transform = transform
        else:
            self.transform = transforms.Compose([
                transforms.Resize((256, 128)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
    def __len__(self):
        return len(self.img_names)
    def __getitem__(self, idx):
        img_name = self.img_names[idx]
        img_path = os.path.join(self.img_dir, img_name)
        try:
            image = Image.open(img_path).convert('RGB')
        except FileNotFoundError:
            image = Image.new('RGB', (128, 256))
        if self.transform:
            image = self.transform(image)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return image, label
class PETADataset(Dataset):
    def __init__(self, root_dir, split='test', transform=None):
        self.root_dir = root_dir
        self.split = split
        self.img_dir = os.path.join(root_dir, 'images')
        mat_path = os.path.join(root_dir, 'PETA.mat')
        if not os.path.exists(mat_path):
            raise FileNotFoundError(f"Không tìm thấy {mat_path}")
        mat = sio.loadmat(mat_path)
        peta = mat['peta'][0, 0]
        all_attributes = [attr[0][0] for attr in peta['attribute']]
        self.attributes = all_attributes
        self.num_classes = len(self.attributes)
        partition = peta['partion_attribute'][0, 0]
        if split == 'train':
            indices = partition['train'][0, 0] - 1 
        elif split == 'val':
            indices = partition['val'][0, 0] - 1
        else: 
            indices = partition['test'][0, 0] - 1
        indices = indices.flatten()
        self.img_names = [f"{(idx + 1):05d}.png" for idx in indices]
        self.labels = peta['data'][indices, 4:].astype(np.float32)
        if transform:
            self.transform = transform
        else:
            self.transform = transforms.Compose([
                transforms.Resize((256, 128)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
    def __len__(self):
        return len(self.img_names)
    def __getitem__(self, idx):
        img_name = self.img_names[idx]
        img_path = os.path.join(self.img_dir, 'images', img_name)
        try:
            image = Image.open(img_path).convert('RGB')
        except FileNotFoundError:
            image = Image.new('RGB', (128, 256))
        if self.transform:
            image = self.transform(image)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return image, label