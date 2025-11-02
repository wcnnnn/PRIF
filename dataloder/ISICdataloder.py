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
from misc.utils import detect_line_position, detect_object_position, generate_position_description

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ISICDataset(Dataset):
    def __init__(self, data_dir, split='train', transform=None, debug=False):
        """
        Args:
            data_dir: 数据根目录，包含test和train文件夹
            split: 'train' 或 'test'
            transform: 图像变换
            debug: 是否开启调试模式
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        self.debug = debug
        
        # 图像和掩码目录
        split_dir = self.data_dir / split
        self.img_dir = split_dir / 'images'
        self.mask_dir = split_dir / 'masks'
        
        # 收集所有的图像文件
        self.image_files = [f for f in os.listdir(self.img_dir) if f.endswith(('.jpg', '.png'))]
            
        logger.info(f"Found {len(self.image_files)} images for {split} in {self.img_dir}")
        
        # 打印前几个图像文件名（调试用）
        if debug and len(self.image_files) > 0:
            logger.info(f"Sample image files: {self.image_files[:5]}")
        
        # 基础图像变换（调整大小到224x224）
        self.resize_transform = transforms.Resize((224, 224))
        
        # 数据增强变换
        self.train_augmentation = None
        if split == 'train':
            self.train_augmentation = transforms.Compose([
                transforms.ColorJitter(
                    brightness=0.01,    
                    contrast=0.01,      
                    saturation=0.01,    
                    hue=0.01           
                )
            ])
        
        # 标准化变换
        self.normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225])
        ])
        
        # 为ISIC数据集添加位置描述模板
        self.isic_templates = {
            'center-middle': 'skin lesion in the center of the image',
            'left-middle': 'skin lesion on the left side of the image',
            'right-middle': 'skin lesion on the right side of the image',
            'center-top': 'skin lesion at the top center of the image',
            'center-bottom': 'skin lesion at the bottom center of the image',
            'left-top': 'skin lesion in the top left corner of the image',
            'right-top': 'skin lesion in the top right corner of the image',
            'left-bottom': 'skin lesion in the bottom left corner of the image',
            'right-bottom': 'skin lesion in the bottom right corner of the image'
        }
        
        # 类别信息
        self.categories = {
            1: "skin lesion"  # 只有一个病变类别
        }
        self.num_classes = len(self.categories)
        
        # 验证路径上的图像和掩码是否配对正确
        if debug:
            self._validate_image_mask_pairs()

    def _validate_image_mask_pairs(self):
        """验证图像和掩码文件对是否完整配对"""
        logger.info("Validating image-mask pairs...")
        
        missing_masks = []
        for img_file in self.image_files[:min(20, len(self.image_files))]:
            mask_file = img_file.replace('.jpg', '.png')  # 将.jpg替换为.png
            mask_path = self.mask_dir / mask_file
            
            if not mask_path.exists():
                missing_masks.append(mask_file)
        
        if missing_masks:
            logger.warning(f"Missing {len(missing_masks)} masks out of {len(self.image_files)} images")
            logger.warning(f"Examples of missing masks: {missing_masks[:5]}")
        else:
            logger.info("All checked image-mask pairs are complete.")

    def add_gaussian_noise(self, img):
        """添加高斯噪声
        
        Args:
            img: PIL Image
        """
        if random.random() > 0.3:
            return img
            
        img_array = np.array(img)
        noise = np.random.normal(0., 0.01, img_array.shape)
        noisy_img = img_array + noise * 255
        noisy_img = np.clip(noisy_img, 0, 255).astype(np.uint8)
        return Image.fromarray(noisy_img)
        
    def generate_isic_description(self, position_dict):
        """为皮肤病变生成位置描述
        
        Args:
            position_dict: 位置信息字典
        Returns:
            str: 描述文本
        """
        if position_dict is None:
            return "Unable to detect the precise location of the skin lesion"
        
        position_key = f"{position_dict['x']}-{position_dict['y']}"
        return self.isic_templates.get(position_key, f"skin lesion in {position_dict['x']} {position_dict['y']} area of the image")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        # 获取图像文件名
        img_filename = self.image_files[idx]
        
        # 构建图像和掩码路径
        img_path = self.img_dir / img_filename
        mask_filename = img_filename.replace('.jpg', '.png')  # 将.jpg替换为.png
        mask_path = self.mask_dir / mask_filename
        
        if self.debug and idx < 5:
            logger.info(f"Loading image: {img_path}")
            logger.info(f"Loading mask: {mask_path}")
        
        # 加载图像和掩码
        try:
            image = Image.open(img_path).convert('RGB')
            mask = Image.open(mask_path).convert('L')
            
            if self.debug and idx < 5:
                logger.info(f"Original image size: {image.size}")
                logger.info(f"Original mask size: {mask.size}")
                
                # 检查掩码中的值分布
                mask_array = np.array(mask)
                unique_values = np.unique(mask_array)
                logger.info(f"Unique values in mask before binarization: {unique_values}")
                
                # 计算掩码中非零像素的比例
                non_zero_ratio = np.sum(mask_array > 0) / (mask_array.shape[0] * mask_array.shape[1])
                logger.info(f"Non-zero pixel ratio in mask: {non_zero_ratio:.4f}")
            
            # 将掩码二值化：所有非零值转换为255
            mask_array = np.array(mask)
            mask_array = (mask_array > 0).astype(np.uint8) * 255
            mask = Image.fromarray(mask_array)
            
            if self.debug and idx < 5:
                # 检查二值化后的掩码值分布
                mask_array = np.array(mask)
                unique_values = np.unique(mask_array)
                logger.info(f"Unique values in mask after binarization: {unique_values}")
                
        except Exception as e:
            logger.error(f"Error loading image or mask: {e}")
            # 返回一个默认的数据项
            if idx > 0:
                return self[idx-1]
            else:
                empty_image = torch.zeros(3, 224, 224)
                empty_mask = torch.zeros(1, 224, 224)
                empty_bbox = torch.tensor([0.5, 0.5, 1.0, 1.0], dtype=torch.float32)
                empty_label = torch.tensor([1.0], dtype=torch.float32)
                return {
                    'image': empty_image,
                    'bbox': empty_bbox,
                    'label': empty_label,
                    'mask': empty_mask,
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
        
        # 生成描述文本前先检测位置
        image_np = np.array(image)
        mask_np = np.array(mask)
        
        try:
            # 对于皮肤病变，使用目标位置检测
            position_info, _ = detect_object_position(image_np, mask_np)
            description = self.generate_isic_description(position_info)
            
            if self.debug and idx < 5:
                logger.info(f"Position info: {position_info}")
                logger.info(f"Generated description: {description}")
                
        except Exception as e:
            logger.warning(f"位置检测出错: {e}")
            description = "A skin lesion in the image"
        
        # 调整图像和掩码大小
        image = self.resize_transform(image)
        mask = self.resize_transform(mask)
        
        # 转换为张量并标准化
        image = self.normalize(image)
        # 先转换为张量
        mask = transforms.ToTensor()(mask)
        # 将mask的缺陷区域标记为对应的类别ID
        category_id = 1
        mask = (mask > 0.5).float() * category_id
        
        # 创建边界框 (整个图像)
        bbox = [0.5, 0.5, 1.0, 1.0]  # [x_center, y_center, width, height] 归一化格式
        bbox = torch.tensor(bbox, dtype=torch.float32)
        
        # 创建类别标签
        label = torch.tensor([1.0], dtype=torch.float32)
        
        # 计算缩放因子
        w_scale = 224 / orig_w
        h_scale = 224 / orig_h
        scale_factor = torch.tensor([w_scale, h_scale, w_scale, h_scale], dtype=torch.float32)
        
        # 返回数据
        data = {
            'image': image,  # [3, 224, 224] 范围在[-1,1]之间
            'bbox': bbox,    # [4] 归一化的边界框坐标
            'label': label,  # [1] 类别标签
            'mask': mask,    # [1, 224, 224] 二值掩码，值为0或1
            'image_id': img_filename,
            'category_id': category_id,
            'scale_factor': scale_factor,  # [4] 图像缩放因子
            'img_shape': (224, 224),
            'ori_shape': (orig_h, orig_w),
            'description': description  # 位置描述文本
        }
        
        return data

def create_dataloaders(data_dir, batch_size=8, num_workers=4, debug=False):
    """创建训练和测试数据加载器
    
    Args:
        data_dir: 数据根目录，包含test和train文件夹
        batch_size: 批次大小
        num_workers: 数据加载线程数
        debug: 是否开启调试模式
    """
    logger = logging.getLogger(__name__)
    
    # 创建训练集
    train_dataset = ISICDataset(
        data_dir=data_dir,
        split='train',
        debug=debug
    )
    
    # 创建测试集
    test_dataset = ISICDataset(
        data_dir=data_dir,
        split='test',
        debug=debug
    )
    
    # 打印数据集信息
    logger.info(f"训练集样本数: {len(train_dataset)}")
    logger.info(f"测试集样本数: {len(test_dataset)}")
    
    # 如果调试模式开启，尝试获取并检查第一个样本
    if debug and len(train_dataset) > 0:
        logger.info("获取训练集第一个样本进行调试...")
        sample = train_dataset[0]
        logger.info(f"样本键: {list(sample.keys())}")
        logger.info(f"图像形状: {sample['image'].shape}")
        logger.info(f"掩码形状: {sample['mask'].shape}")
        logger.info(f"描述: {sample['description']}")
    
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
