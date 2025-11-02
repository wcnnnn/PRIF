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

class Crack500Dataset(Dataset):
    def __init__(self, data_dir, split='train', transform=None, debug=False):
        """
        Args:
            data_dir: 数据根目录，包含traincrop和testcrop文件夹
            split: 'train' 或 'test'
            transform: 图像变换
            debug: 是否开启调试模式
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        self.debug = debug
        
        # 添加类别信息
        self.categories = {
            1: "crack"  # 只有一个裂缝类别
        }
        self.num_classes = len(self.categories)
        
        # 根据split选择训练或测试文件夹
        if split == 'train':
            self.img_dir = self.data_dir / 'traincrop'
        else:
            self.img_dir = self.data_dir / 'testcrop'
        
        # 收集所有的jpg文件（图像）
        self.image_files = [f for f in os.listdir(self.img_dir) if f.endswith('.jpg')]
        logger.info(f"Found {len(self.image_files)} images in {self.img_dir}")
        
        # 打印前几个图像文件名（调试用）
        if debug and len(self.image_files) > 0:
            logger.info(f"Sample image files: {self.image_files[:5]}")
        
        # 基础图像变换（调整大小到224x224）
        self.resize_transform_img = transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR)
        self.resize_transform_mask = transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.NEAREST)
        
        # 数据增强变换
        self.train_augmentation = None
        if split == 'train':
            self.train_augmentation = transforms.Compose([
                # 颜色相关增强
                transforms.ColorJitter(
                    brightness=0.001,    
                    contrast=0.001,      
                    saturation=0.001,    
                    hue=0.001           
                )
            ])
        
        # 标准化变换
        self.normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225])
        ])
        
        # 为Crack数据集添加位置描述模板
        self.crack_templates = {
            'center-middle': 'crack defect in the center of the pavement',
            'left-middle': 'crack defect on the left side of the pavement',
            'right-middle': 'crack defect on the right side of the pavement',
            'center-top': 'crack defect at the top center of the pavement',
            'center-bottom': 'crack defect at the bottom center of the pavement',
            'left-top': 'crack defect in the top left corner of the pavement',
            'right-top': 'crack defect in the top right corner of the pavement',
            'left-bottom': 'crack defect in the bottom left corner of the pavement',
            'right-bottom': 'crack defect in the bottom right corner of the pavement'
        }
        
        # 验证路径上的图像和掩码是否配对正确
        if debug:
            self._validate_image_mask_pairs()

    def _validate_image_mask_pairs(self):
        """验证图像和掩码文件对是否完整配对"""
        logger.info("Validating image-mask pairs...")
        
        missing_masks = []
        for img_file in self.image_files[:min(20, len(self.image_files))]:  # 只检查前20个避免日志过多
            mask_file = img_file.replace('.jpg', '.png')
            mask_path = self.img_dir / mask_file
            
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
        if random.random() > 0.3:  # 使用固定的概率0.3
            return img
            
        img_array = np.array(img)
        noise = np.random.normal(0., 0.01, img_array.shape)
        noisy_img = img_array + noise * 255
        noisy_img = np.clip(noisy_img, 0, 255).astype(np.uint8)
        return Image.fromarray(noisy_img)
        
    def generate_crack_description(self, position_dict):
        """为裂缝生成位置描述
        
        Args:
            position_dict: 位置信息字典
        Returns:
            str: 描述文本
        """
        if position_dict is None:
            return "Unable to detect the precise location of the crack on the pavement"
        
        position_key = f"{position_dict['x']}-{position_dict['y']}"
        
        # 获取对应位置的模板
        return self.crack_templates.get(position_key, f"crack defect in {position_dict['x']} {position_dict['y']} area of the pavement")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        # 获取图像文件名
        img_filename = self.image_files[idx]
        
        # 构建图像路径
        img_path = self.img_dir / img_filename
        
        # 构建对应的掩码路径（将.jpg替换为.png）
        mask_filename = img_filename.replace('.jpg', '.png')
        mask_path = self.img_dir / mask_filename
        
        # 加载图像和掩码
        try:
            image = Image.open(img_path).convert('RGB')
            mask = Image.open(mask_path).convert('L')  # 灰度模式
            
            if self.debug and idx < 5:
  
                
                # 检查掩码中的值分布
                mask_array = np.array(mask)
                unique_values = np.unique(mask_array)

                
                # 计算掩码中非零像素的比例
                non_zero_ratio = np.sum(mask_array > 0) / (mask_array.shape[0] * mask_array.shape[1])

                
        except Exception as e:
            logger.error(f"Error loading image or mask: {e}")
            # 返回一个默认的数据项
            if idx > 0:
                return self[idx-1]  # 尝试返回上一个有效项
            else:
                # 创建一个空的数据项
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
            # 对图像应用颜色增强
            image = self.train_augmentation(image)
        
        # 生成描述文本前先检测位置
        # 转换为numpy数组以用于位置检测
        image_np = np.array(image)
        mask_np = np.array(mask)
        
        # 检测裂缝位置
        try:
            # 对于线型裂缝，尝试使用线条检测
            position_info, _, _ = detect_line_position(image_np)
            
            # 如果线条检测失败，尝试使用目标位置检测
            if position_info is None:
                position_info, _ = detect_object_position(image_np, mask_np)
            
            # 生成描述文本
            description = self.generate_crack_description(position_info)
             
        except Exception as e:
            logger.warning(f"位置检测出错: {e}")
            description = "A crack defect on the pavement surface. This defect appears as a linear pattern on the pavement."
        
        # 调整图像和掩码大小
        image = self.resize_transform_img(image)
        mask = self.resize_transform_mask(mask)

        if self.debug and idx < 5:
            mask_array_after_resize = np.array(mask)
            unique_vals_after_resize = np.unique(mask_array_after_resize)
            logger.info(f"DEBUG dataloader idx={idx}: unique mask values AFTER resize: {unique_vals_after_resize}")

        # 转换为张量并标准化
        image = self.normalize(image)
        mask = transforms.ToTensor()(mask)
        
        # 将mask的缺陷区域标记为对应的类别ID
        category_id = 1
        mask = (mask > 0.5).float() * category_id
        
        # 创建边界框 (整个图像)
        bbox = [0.5, 0.5, 1.0, 1.0]  # [x_center, y_center, width, height] 归一化格式
        bbox = torch.tensor(bbox, dtype=torch.float32)
        
        # 创建类别标签（只有一个裂缝类别，设为1）
        label = torch.tensor([1.0], dtype=torch.float32)
        
        # 计算缩放因子
        w_scale = 224 / orig_w
        h_scale = 224 / orig_h
        scale_factor = torch.tensor([w_scale, h_scale, w_scale, h_scale], dtype=torch.float32)
        
        # 返回数据
        data = {
            'image': image,
            'bbox': bbox,  
            'label': label,
            'mask': mask,
            'image_id': img_filename,
            'category_id': category_id,  # 裂缝类别ID为1
            'scale_factor': scale_factor,
            'img_shape': (224, 224),
            'ori_shape': (orig_h, orig_w),
            'description': description
        }
        
        return data

def create_dataloaders(data_dir, batch_size=8, num_workers=4, debug=False):
    """创建训练和测试数据加载器
    
    Args:
        data_dir: 数据根目录，包含traincrop和testcrop文件夹
        batch_size: 批次大小
        num_workers: 数据加载线程数
        debug: 是否开启调试模式
    """
    logger = logging.getLogger(__name__)
    
    # 创建训练集
    train_dataset = Crack500Dataset(
        data_dir=data_dir,
        split='train',
        debug=debug
    )
    
    # 创建测试集
    test_dataset = Crack500Dataset(
        data_dir=data_dir,
        split='test',
        debug=debug
    )
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True  # 丢弃不完整的最后一个批次
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False  # 保留所有测试样本
    )
    
    return train_loader, test_loader
