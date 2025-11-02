import torch 
from torch.utils.data import Dataset, DataLoader
import os
from PIL import Image
import numpy as np
import torchvision.transforms as transforms
from pathlib import Path
import logging
import random
from torchvision.transforms import functional as F
from  misc.utils import detect_line_position, detect_object_position, generate_position_description

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MTDataset(Dataset):
    def __init__(self, data_dir, split='train', transform=None, debug=False):
        """
        Args:
            data_dir: 数据根目录, 包含 MT_Blowhole, MT_Break 等文件夹
            split: 'train' 或 'test'
            transform: 图像变换
            debug: 是否开启调试模式
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        self.debug = debug
        
        # 从子目录自动发现缺陷类别
        self.categories = {}
        try:
            defect_folders = sorted([d for d in self.data_dir.iterdir() if d.is_dir() and d.name.startswith('MT_')])
            for i, folder in enumerate(defect_folders):
                category_name = folder.name.replace('MT_', '').lower()
                self.categories[i + 1] = category_name  # 类别ID从1开始
        except FileNotFoundError:
            logger.error(f"Data directory not found: {self.data_dir}")
            defect_folders = []

        self.num_classes = len(self.categories)
        logger.info(f"发现了 {self.num_classes} 个类别: {list(self.categories.values())}")

        # 收集所有图像、标签文件和类别ID
        self.image_files = []
        self.label_files = []
        self.category_ids = []
        
        defect_count = 0
        total_count = 0
        
        for cat_id, cat_name in self.categories.items():
            folder_name = f"MT_{cat_name.capitalize()}"
            folder_path = self.data_dir / folder_name
            imgs_path = folder_path / 'Imgs'
            
            if not imgs_path.is_dir():
                logger.warning(f"图片文件夹不存在: {imgs_path}")
                continue

            for img_file in imgs_path.glob('*.jpg'):
                total_count += 1
                label_file = img_file.with_suffix('.png')
                if label_file.exists():
                    try:
                        mask = Image.open(label_file).convert('L')
                        mask_np = np.array(mask)
                        if np.any(mask_np > 0):  # 确认掩码中存在缺陷
                            self.image_files.append(img_file)
                            self.label_files.append(label_file)
                            self.category_ids.append(cat_id)
                            defect_count += 1
                    except Exception as e:
                        logger.warning(f"无法读取或处理掩码文件 {label_file}: {e}")
        
        logger.info(f"总共找到 {total_count} 张图片，其中 {defect_count} 张包含有效缺陷")
        
        # 划分训练集和测试集
        if not self.image_files:
            logger.warning("没有加载到任何有效数据，无法进行划分")
            return

        combined = list(zip(self.image_files, self.label_files, self.category_ids))
        random.seed(42)  # 固定随机种子
        random.shuffle(combined)
        
        total_files = len(combined)
        split_idx = int(0.8 * total_files)  # 80%用于训练
        
        if split == 'train':
            train_data = combined[:split_idx]
            if train_data:
                self.image_files, self.label_files, self.category_ids = zip(*train_data)
            else:
                self.image_files, self.label_files, self.category_ids = [], [], []
        else:
            test_data = combined[split_idx:]
            if test_data:
                self.image_files, self.label_files, self.category_ids = zip(*test_data)
            else:
                self.image_files, self.label_files, self.category_ids = [], [], []
        
        logger.info(f"为 {split} 集分配了 {len(self.image_files)} 张有缺陷的图片")
        
        # 基础图像变换
        self.resize_transform = transforms.Resize((224, 224))
        
        # 数据增强
        self.train_augmentation = None
        if split == 'train':
            self.train_augmentation = transforms.Compose([
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1)
            ])

        # 标准化
        self.normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # 为MT数据集定义描述模板
        self.defect_templates = {
            'blowhole': 'a blowhole defect {}',
            'break': 'a break defect {}',
            'crack': 'a crack defect {}',
            'fray': 'a fray defect {}',
            'uneven': 'an uneven defect {}'
        }
        self.position_templates = {
            'center-middle': 'in the center of the surface',
            'left-middle': 'on the left side of the surface',
            'right-middle': 'on the right side of the surface',
            'center-top': 'at the top center of the surface',
            'center-bottom': 'at the bottom center of the surface',
            'left-top': 'in the top left area of the surface',
            'right-top': 'in the top right area of the surface',
            'left-bottom': 'in the bottom left area of the surface',
            'right-bottom': 'in the bottom right area of the surface'
        }

    def generate_defect_description(self, category_name, position_dict):
        """为缺陷生成位置描述"""
        base_template = self.defect_templates.get(category_name, "a defect {}")
        
        if position_dict is None:
            return base_template.format('on the surface')
        
        position_key = f"{position_dict['x']}-{position_dict['y']}"
        position_desc = self.position_templates.get(position_key, f"in the {position_dict['x']} {position_dict['y']} area")
        
        return base_template.format(position_desc)

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        label_path = self.label_files[idx]
        category_id = self.category_ids[idx]
        category_name = self.categories[category_id]
        
        try:
            image = Image.open(img_path).convert('RGB')
            mask = Image.open(label_path).convert('L')
        except Exception as e:
            logger.error(f"加载图片或掩码时出错: {e}, path: {img_path}")
            # 返回一个有效的空数据
            return self.__getitem__((idx + 1) % len(self)) if len(self) > 0 else None

        orig_w, orig_h = image.size
        
        if self.train_augmentation and self.split == 'train':
            image = self.train_augmentation(image)
        
        image_np = np.array(image)
        mask_np = np.array(mask)
        
        try:
            position_info, _ = detect_object_position(image_np, mask_np)
            description = self.generate_defect_description(category_name, position_info)
        except Exception as e:
            description = self.generate_defect_description(category_name, None)
        
        image = self.resize_transform(image)
        mask = self.resize_transform(mask)
        
        image = self.normalize(image)
        mask = transforms.ToTensor()(mask)
        mask = (mask > 0.5).float() * category_id
        
        bbox = torch.tensor([0.5, 0.5, 1.0, 1.0], dtype=torch.float32)
        label = torch.tensor([category_id], dtype=torch.float32)
        
        w_scale = 224 / orig_w if orig_w > 0 else 1
        h_scale = 224 / orig_h if orig_h > 0 else 1
        scale_factor = torch.tensor([w_scale, h_scale, w_scale, h_scale], dtype=torch.float32)
        
        return {
            'image': image,
            'bbox': bbox,
            'label': label,
            'mask': mask,
            'image_id': img_path.name,
            'category_id': category_id,
            'scale_factor': scale_factor,
            'img_shape': (224, 224),
            'ori_shape': (orig_h, orig_w),
            'description': description
        }

def create_dataloaders(data_dir, batch_size=8, num_workers=4, debug=False):
    """为MT数据集创建训练和测试数据加载器"""
    train_dataset = MTDataset(data_dir=data_dir, split='train', debug=debug)
    test_dataset = MTDataset(data_dir=data_dir, split='test', debug=debug)
    
    if debug:
        logger.info(f"训练集样本数: {len(train_dataset)}")
        logger.info(f"测试集样本数: {len(test_dataset)}")
        if len(train_dataset) > 0:
            logger.info("获取训练集第一个样本进行调试...")
            sample = train_dataset[0]
            logger.info(f"样本键: {list(sample.keys())}")
            logger.info(f"图像形状: {sample['image'].shape}")
            logger.info(f"掩码形状: {sample['mask'].shape}")
            logger.info(f"描述: {sample['description']}")
            logger.info(f"类别ID: {sample['category_id']}")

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
