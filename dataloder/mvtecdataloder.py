import torch
from torch.utils.data import Dataset, DataLoader
import os
from PIL import Image
import numpy as np
import torchvision.transforms as transforms
from pathlib import Path
import logging
import random

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MVTecDataset(Dataset):
    def __init__(self, data_dir, split='train', transform=None, debug=False):
        """
        Args:
            data_dir: MVTec AD 数据集的根目录.
            split: 'train' 或 'test'.
            transform: 图像变换.
            debug: 是否开启调试模式.
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        self.debug = debug
        
        # 自动发现类别
        self.categories = {}
        try:
            category_folders = sorted([d for d in self.data_dir.iterdir() if d.is_dir()])
            for i, folder in enumerate(category_folders):
                self.categories[i + 1] = folder.name  # 类别ID从1开始
        except FileNotFoundError:
            logger.error(f"Data directory not found: {self.data_dir}")
            category_folders = []

        self.num_classes = len(self.categories)
        logger.info(f"MVTec - Found {self.num_classes} categories: {list(self.categories.values())}")

        all_image_files = []
        all_label_files = []
        all_category_ids = []
        
        image_patterns = ['*.png', '*.jpg', '*.jpeg', '*.bmp']

        # 1. 收集所有test文件夹下的数据
        logger.info("Collecting all images from 'test' directories...")
        for cat_id, cat_name in self.categories.items():
            category_path = self.data_dir / cat_name
            test_img_dir = category_path / 'test'
            
            if not test_img_dir.is_dir():
                logger.warning(f"Test directory not found for category '{cat_name}', skipping.")
                continue
                
            for sub_folder in test_img_dir.iterdir():
                if not sub_folder.is_dir():
                    continue
                defect_type = sub_folder.name
                for pattern in image_patterns:
                    for img_file in sub_folder.glob(pattern):
                        all_image_files.append(img_file)
                        all_category_ids.append(cat_id)
                        
                        if defect_type == 'good':
                            all_label_files.append(None)
                        else:
                            mask_file = category_path / 'ground_truth' / defect_type / f"{img_file.stem}_mask.png"
                            if mask_file.exists():
                                all_label_files.append(mask_file)
                            else:
                                logger.warning(f"Mask file not found for {img_file}, treating as 'good'. Searched at: {mask_file}")
                                all_label_files.append(None)
        
        logger.info(f"MVTec - Collected a total of {len(all_image_files)} images from all 'test' folders.")

        # 2. 随机划分训练集和测试集
        if not all_image_files:
            logger.error("No images were found to create dataset splits.")
            self.image_files, self.label_files, self.category_ids = [], [], []
            return

        combined = list(zip(all_image_files, all_label_files, all_category_ids))
        random.seed(42)
        random.shuffle(combined)
        
        split_idx = int(0.8 * len(combined))
        
        if self.split == 'train':
            train_data = combined[:split_idx]
            if train_data:
                self.image_files, self.label_files, self.category_ids = zip(*train_data)
            else:
                 self.image_files, self.label_files, self.category_ids = [], [], []
        else: # test split
            test_data = combined[split_idx:]
            if test_data:
                self.image_files, self.label_files, self.category_ids = zip(*test_data)
            else:
                 self.image_files, self.label_files, self.category_ids = [], [], []
        
        logger.info(f"MVTec - Assigned {len(self.image_files)} images for the '{split}' split.")

        # 图像变换
        self.resize_transform = transforms.Resize((224, 224))
        self.normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self.mask_transform = transforms.Compose([
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        label_path = self.label_files[idx]
        category_id = self.category_ids[idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            logger.error(f"Error loading image: {e}, path: {img_path}")
            return self.__getitem__((idx + 1) % len(self)) if len(self) > 0 else None

        orig_w, orig_h = image.size

        if label_path:
            mask = Image.open(label_path).convert('L')
        else:
            # For 'good' samples, create an empty mask
            mask = Image.new('L', (orig_w, orig_h), 0)

        image = self.resize_transform(image)
        mask = self.resize_transform(mask)
        
        image = self.normalize(image)
        mask = self.mask_transform(mask)
        
        # 将mask的缺陷区域标记为对应的类别ID
        mask = (mask > 0.5).float() * category_id
        
        return {
            'image': image,
            'mask': mask,
            'category_id': category_id,
            'image_id': img_path.name,
            'ori_shape': (orig_h, orig_w),
        }

def create_dataloaders(data_dir, batch_size=8, num_workers=4, debug=False):
    """为 MVTec AD 数据集创建数据加载器"""
    train_dataset = MVTecDataset(data_dir=data_dir, split='train', debug=debug)
    test_dataset = MVTecDataset(data_dir=data_dir, split='test', debug=debug)
    
    if debug:
        logger.info(f"MVTec train set size: {len(train_dataset)}")
        logger.info(f"MVTec test set size: {len(test_dataset)}")
        if len(train_dataset) > 0:
            logger.info("Debugging first train sample...")
            sample = train_dataset[0]
            logger.info(f"Sample keys: {list(sample.keys())}")
            logger.info(f"Image shape: {sample['image'].shape}")
            logger.info(f"Mask shape: {sample['mask'].shape}, Unique values: {torch.unique(sample['mask'])}")
            logger.info(f"Category ID: {sample['category_id']}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )
    
    return train_loader, test_loader
