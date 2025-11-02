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

class KolektorDataset(Dataset):
    def __init__(self, data_dir, split='train', transform=None, debug=False):
        """
        Args:
            data_dir: 数据根目录，包含kos01-kos50文件夹
            split: 'train' 或 'test'
            transform: 图像变换
            debug: 是否开启调试模式
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        self.debug = debug
        
        # 收集所有文件夹
        self.folders = [f for f in os.listdir(self.data_dir) if f.startswith('kos')]
        self.folders.sort()  # 确保顺序一致
        
        # 收集所有图像和标签文件
        self.image_files = []
        self.label_files = []
        
        defect_count = 0
        total_count = 0
        
        for folder in self.folders:
            folder_path = self.data_dir / folder
            if not folder_path.is_dir():
                continue
                
            # 收集所有.jpg文件和对应的label.bmp文件
            for img_file in folder_path.glob('*.jpg'):
                total_count += 1
                label_file = img_file.parent / f"{img_file.stem}_label.bmp"
                if label_file.exists():
                    # 检查掩码是否包含缺陷
                    try:
                        mask = Image.open(label_file).convert('L')
                        mask_np = np.array(mask)
                        if np.any(mask_np > 0):  # 如果掩码中有任何非零像素
                            self.image_files.append(img_file)
                            self.label_files.append(label_file)
                            defect_count += 1
                    except Exception as e:
                        logger.warning(f"无法读取掩码文件 {label_file}: {e}")
        
        logger.info(f"总共找到 {total_count} 张图片，其中 {defect_count} 张包含缺陷")
        
        # 划分训练集和测试集
        total_files = len(self.image_files)
        indices = list(range(total_files))
        random.seed(42)  # 固定随机种子
        random.shuffle(indices)
        
        split_idx = int(0.8 * total_files)  # 80%用于训练
        if split == 'train':
            self.image_files = [self.image_files[i] for i in indices[:split_idx]]
            self.label_files = [self.label_files[i] for i in indices[:split_idx]]
        else:
            self.image_files = [self.image_files[i] for i in indices[split_idx:]]
            self.label_files = [self.label_files[i] for i in indices[split_idx:]]
        
        logger.info(f"为 {split} 集分配了 {len(self.image_files)} 张有缺陷的图片")
        
        # 基础图像变换（调整大小到224x224）
        self.resize_transform = transforms.Resize((224, 224))
        
        # 数据增强变换
        self.train_augmentation = None
        if split == 'train':
            self.train_augmentation = transforms.Compose([
                transforms.ColorJitter(
                    brightness=0.1,    
                    contrast=0.1,      
                    saturation=0.1,    
                    hue=0.1           
                )
            ])
        # 类别信息
        self.categories = {
            1: "defect"  # 只有一个类别
        }
        self.num_classes = len(self.categories)

        # 标准化变换
        self.normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225])
        ])
        
        # 为Kolektor数据集添加位置描述模板
        self.defect_templates = {
            'center-middle': 'surface defect in the center of the commutator',
            'left-middle': 'surface defect on the left side of the commutator',
            'right-middle': 'surface defect on the right side of the commutator',
            'center-top': 'surface defect at the top center of the commutator',
            'center-bottom': 'surface defect at the bottom center of the commutator',
            'left-top': 'surface defect in the top left area of the commutator',
            'right-top': 'surface defect in the top right area of the commutator',
            'left-bottom': 'surface defect in the bottom left area of the commutator',
            'right-bottom': 'surface defect in the bottom right area of the commutator'
        }

    def add_gaussian_noise(self, img):
        """添加高斯噪声"""
        if random.random() > 0.3:
            return img
            
        img_array = np.array(img)
        noise = np.random.normal(0., 0.01, img_array.shape)
        noisy_img = img_array + noise * 255
        noisy_img = np.clip(noisy_img, 0, 255).astype(np.uint8)
        return Image.fromarray(noisy_img)
        
    def generate_defect_description(self, position_dict):
        """为缺陷生成位置描述"""
        if position_dict is None:
            return "A surface defect on the commutator"
        
        position_key = f"{position_dict['x']}-{position_dict['y']}"
        return self.defect_templates.get(
            position_key, 
            f"surface defect in {position_dict['x']} {position_dict['y']} area of the commutator"
        )

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        # 获取图像和标签文件路径
        img_path = self.image_files[idx]
        label_path = self.label_files[idx]
        
        if self.debug and idx < 5:
           # logger.info(f"Loading image: {img_path}")
           # logger.info(f"Loading label: {label_path}")
            pass
        try:
            # 加载图像和标签
            image = Image.open(img_path).convert('RGB')
            mask = Image.open(label_path).convert('L')
            
            if self.debug and idx < 5:
               # logger.info(f"Original image size: {image.size}")
               # logger.info(f"Original mask size: {mask.size}")
                pass
        except Exception as e:
            logger.error(f"Error loading image or mask: {e}")
            if idx > 0:
                return self[idx-1]
            else:
                # 创建空的数据项
                return {
                    'image': torch.zeros(3, 224, 224),
                    'bbox': torch.tensor([0.5, 0.5, 1.0, 1.0], dtype=torch.float32),
                    'label': torch.tensor([1.0], dtype=torch.float32),
                    'mask': torch.zeros(1, 224, 224),
                    'image_id': 'error',
                    'category_id': 1,
                    'scale_factor': torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float32),
                    'img_shape': (224, 224),
                    'ori_shape': (224, 224),
                    'description': "Error loading image"
                }
        
        orig_w, orig_h = image.size
        
        # 应用训练时的数据增强
        if self.train_augmentation is not None and self.split == 'train':
            image = self.train_augmentation(image)
        
        # 检测缺陷位置
        image_np = np.array(image)
        mask_np = np.array(mask)
        
        try:
            # 使用目标位置检测
            position_info, _ = detect_object_position(image_np, mask_np)
            description = self.generate_defect_description(position_info)
            
            if self.debug and idx < 5:
              #  logger.info(f"Position info: {position_info}")
              #  logger.info(f"Generated description: {description}")
              pass
        except Exception as e:
          #  logger.warning(f"位置检测出错: {e}")
            description = "A surface defect on the commutator"
        
        # 调整图像和掩码大小
        image = self.resize_transform(image)
        mask = self.resize_transform(mask)
        
        # 转换为张量并标准化
        image = self.normalize(image)
        mask = transforms.ToTensor()(mask)
        
        # 将mask的缺陷区域标记为对应的类别ID
        category_id = 1
        mask = (mask > 0.5).float() * category_id
        
        # 创建边界框 (整个图像)
        bbox = torch.tensor([0.5, 0.5, 1.0, 1.0], dtype=torch.float32)
        
        # 创建类别标签（只有一个缺陷类别，设为1）
        label = torch.tensor([1.0], dtype=torch.float32)
        
        # 计算缩放因子
        w_scale = 224 / orig_w
        h_scale = 224 / orig_h
        scale_factor = torch.tensor([w_scale, h_scale, w_scale, h_scale], dtype=torch.float32)
        
        # 返回数据
        return {
            'image': image,
            'bbox': bbox,
            'label': label,
            'mask': mask,
            'image_id': img_path.name,
            'category_id': category_id,  # 缺陷类别ID为1
            'scale_factor': scale_factor,
            'img_shape': (224, 224),
            'ori_shape': (orig_h, orig_w),
            'description': description
        }

def create_dataloaders(data_dir, batch_size=8, num_workers=4, debug=False):
    """创建训练和测试数据加载器"""
    logger = logging.getLogger(__name__)
    
    # 创建训练集
    train_dataset = KolektorDataset(
        data_dir=data_dir,
        split='train',
        debug=debug
    )
    
    # 创建测试集
    test_dataset = KolektorDataset(
        data_dir=data_dir,
        split='test',
        debug=debug
    )
    
    # 打印数据集信息
  #  logger.info(f"训练集样本数: {len(train_dataset)}")
  #  logger.info(f"测试集样本数: {len(test_dataset)}")
    
    # 如果调试模式开启，尝试获取并检查第一个样本
    if debug and len(train_dataset) > 0:
     #   logger.info("获取训练集第一个样本进行调试...")
        sample = train_dataset[0]
      #  logger.info(f"样本键: {list(sample.keys())}")
      #  logger.info(f"图像形状: {sample['image'].shape}")
       # logger.info(f"掩码形状: {sample['mask'].shape}")
       # logger.info(f"描述: {sample['description']}")
    
    # 创建数据加载器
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
