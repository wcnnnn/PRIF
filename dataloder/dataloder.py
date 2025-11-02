import torch 
from torch.utils.data import Dataset
import json
import os
from PIL import Image, ImageDraw
import numpy as np
import torchvision.transforms as transforms
from pathlib import Path
import logging
import random
from torchvision.transforms import functional as F

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DefectDataset(Dataset):
    def __init__(self, image_dir, annotation_file, transform=None, split='train', test_mode=False):
        """
        Args:
            image_dir: 图像根目录
            annotation_file: COCO格式标注文件路径
            transform: 图像变换
            split: 'train' 或 'val'
            test_mode: 是否为测试模式
        """
        self.image_dir = Path(image_dir)
        self.transform = None  # 不再使用外部transform
        self.test_mode = test_mode
        self.split = split
        self.logger = logging.getLogger(__name__)
        
        # 基础图像变换（调整大小）
        self.resize_transform = transforms.Resize((224, 224))
        
        # 数据增强变换
        self.train_augmentation = None
        if split == 'train':
            self.train_augmentation = transforms.Compose([
                # 1. 颜色相关增强
                transforms.ColorJitter(
                    brightness=0.1,    # 亮度变化范围增大
                    contrast=0.1,      # 对比度变化范围增大
                    saturation=0.1,    # 饱和度变化范围增大
                    hue=0.1           # 色调保持小范围变化
                ),
                # 2. 随机调整图像锐度
                #transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.5),
                # 3. 随机调整自动对比度
                #transforms.RandomAutocontrast(p=0.3),
                # 4. 随机调整图像亮度均衡
                #transforms.RandomEqualize(p=0.3),
                # 5. 随机调整伽马值
                #self.adjust_gamma,
                # 6. 随机应用高斯噪声
                #self.add_gaussian_noise,
                # 7. 随机调整图像模糊度
                #transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.5)),
            ])
        
        # 标准化变换
        self.normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225])
        ])
        
        # 加载标注文件
        self.logger.info(f"Loading annotations from {annotation_file}")
        with open(annotation_file, 'r', encoding='utf-8') as f:
            self.annotations = json.load(f)
        
        # 获取类别信息
        self.original_categories = {
            cat['id']: cat['name']  # Keep original categories for file path lookup
            for cat in self.annotations['categories']
        }
        self.logger.info(f"Found {len(self.original_categories)} original categories: {list(self.original_categories.values())}")

        # Reconfigure for binary segmentation: 1 class (defect) + background
        self.logger.info("Reconfiguring for binary segmentation (background vs defect).")
        self.categories = {1: 'defect'}
        self.num_classes = 1  # Defect class. The trainer will infer 2 classes (defect + background).
        self.logger.info(f"Set num_classes to {self.num_classes} for defect class.")
        
        # 创建图像ID到图像信息的映射
        self.image_info = {}
        for img in self.annotations['images']:
            self.image_info[img['id']] = {
                'file_name': img['file_name'],
                'width': img['width'],
                'height': img['height']
            }
        
        # 创建图像ID到标注的映射
        self.image_annotations = {}
        for ann in self.annotations['annotations']:
            image_id = ann['image_id']
            if image_id not in self.image_annotations:
                self.image_annotations[image_id] = []
            self.image_annotations[image_id].append(ann)
        
        # 收集有标注的图像ID列表
        self.image_ids = list(self.image_annotations.keys())
        self.logger.info(f"Loaded {len(self.image_ids)} annotated images")
        
        # This is not used by the segmentation trainer, so we can remove it.
        # # 创建类别ID到one-hot编码的映射
        # self.category_to_onehot = {}
        # for cat_id in self.categories.keys():
        #     onehot = torch.zeros(self.num_classes)
        #     onehot[cat_id - 1] = 1  # 类别ID从1开始
        #     self.category_to_onehot[cat_id] = onehot

    def convert_bbox_format(self, bbox, orig_w, orig_h):
        """将[x1, y1, width, height]格式的边界框转换为[x_center, y_center, width, height]格式并归一化
        
        Args:
            bbox: [x1, y1, width, height] 格式的边界框
            orig_w: 原始图像宽度
            orig_h: 原始图像高度
        """
        x1, y1, w, h = bbox
        
        # 确保边界框不超出图像范围
        x1 = max(0, min(x1, orig_w - 1))
        y1 = max(0, min(y1, orig_h - 1))
        w = min(w, orig_w - x1)
        h = min(h, orig_h - y1)
        
        # 计算中心点
        x_center = x1 + w/2
        y_center = y1 + h/2
        
        # 归一化
        x_center /= orig_w
        y_center /= orig_h
        w /= orig_w
        h /= orig_h
        
        # self.logger.debug(f"Converting bbox: [{x1}, {y1}, {w}, {h}] -> [{x_center}, {y_center}, {w}, {h}]")
        return [x_center, y_center, w, h]

    def create_binary_mask(self, segmentation, height, width):
        """从分割点创建二值掩码
        
        Args:
            segmentation: 多边形点列表的列表，每个子列表是一个多边形的点坐标
            height: 图像高度
            width: 图像宽度
        """
        mask = Image.new('L', (width, height), 0)
        draw = ImageDraw.Draw(mask)
        
        # 处理分割点列表
        if isinstance(segmentation, list) and len(segmentation) > 0:
            for polygon_points in segmentation:
                # 将连续的x,y坐标转换为点对
                polygon = []
                for i in range(0, len(polygon_points), 2):
                    if i + 1 < len(polygon_points):
                        x, y = polygon_points[i], polygon_points[i+1]
                        polygon.append((float(x), float(y)))
                
                # 确保多边形至少有3个点
                if len(polygon) >= 3:
                    draw.polygon(polygon, outline=255, fill=255)
                    # self.logger.debug(f"Drawing polygon with {len(polygon)} points")
        
        # 转换为numpy数组并归一化到[0,1]范围
        mask_array = np.array(mask, dtype=np.float32) / 255.0
        return torch.tensor(mask_array, dtype=torch.float32)

    def clean_description(self, text):
        """清理描述文本中的不需要的标记
        
        Args:
            text: 原始描述文本
        """
        # 需要移除的文本模式列表
        unwanted_patterns = [
            "以上翻译结果来自有道神经网络翻译（YNMT）· 通用场景",
            "重点词汇",
            r"\d+/\d+",  # 匹配类似 "39/5000" 的模式
            "通用场景"
        ]
        
        # 清理所有不需要的文本
        cleaned_text = text
        for pattern in unwanted_patterns:
            cleaned_text = cleaned_text.replace(pattern, "")
        
        # 移除多余的空白字符并返回
        return cleaned_text.strip()

    def adjust_gamma(self, img):
        """随机调整图像的伽马值"""
        return F.adjust_gamma(img, random.uniform(0.8, 1.2))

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

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        # 获取图像ID和对应的标注
        image_id = self.image_ids[idx]
        img_info = self.image_info[image_id]
        annotations = self.image_annotations[image_id]
        ann = annotations[0]
        original_category_id = ann['category_id']
        category_name = self.original_categories[original_category_id]
        
        # 构建图像路径
        image_path = self.image_dir / category_name / img_info['file_name']
        
        # 加载图像
        image = Image.open(image_path).convert('RGB')
        orig_w, orig_h = image.size
        
        # 创建掩码
        mask = None
        if 'segmentation' in ann:
            mask = self.create_binary_mask(ann['segmentation'], orig_h, orig_w)
            mask = Image.fromarray((mask.numpy() * 255).astype(np.uint8))
        else:
            mask = Image.new('L', (orig_w, orig_h), 0)
        
        # 获取边界框
        if 'bbox' in ann:
            bbox = ann['bbox']  # [x1, y1, width, height]
        else:
            bbox = [0, 0, orig_w, orig_h]
        
        # 应用训练时的数据增强
        if self.train_augmentation is not None:
            # 只对图像应用颜色增强，不需要对mask和bbox进行变换
            image = self.train_augmentation(image)
        
        # 计算缩放因子
        target_size = (224, 224)  # 目标尺寸
        w_scale = target_size[0] / orig_w
        h_scale = target_size[1] / orig_h
        scale_factor = torch.tensor([w_scale, h_scale, w_scale, h_scale], dtype=torch.float32)
            
        # 调整图像和掩码大小
        image = self.resize_transform(image)
        mask = self.resize_transform(mask)
        
        # 转换边界框格式并归一化
        bbox = self.convert_bbox_format(bbox, orig_w, orig_h)
        bbox = torch.tensor(bbox, dtype=torch.float32)
        
        # 转换为张量并标准化
        image = self.normalize(image)
        mask = transforms.ToTensor()(mask)
        
        # 将mask的缺陷区域标记为1 (defect class)
        mask = (mask > 0.5).float()
        
        # 准备标签（one-hot编码） - not used by segmentation trainer
        label = torch.tensor([1.0]) # Dummy label
        
        # 返回数据
        data = {
            'image': image,
            'bbox': bbox,  
            'label': label,
            'mask': mask,
            'image_id': img_info['file_name'],
            'category_id': 1, # All defects are class 1
            'scale_factor': scale_factor,  # 现在是tensor
            'img_shape': (224, 224),  # 添加调整后的图像尺寸
            'ori_shape': (orig_h, orig_w)  # 添加原始图像尺寸
        }
        
        # 中英文类别映射
        category_mapping = {
            '线头': 'loose thread',
            '断经': 'warp breakage',
            '短纬': 'short weft',
            '并纬': 'double weft',
            '线头断经': 'thread and warp breakage'
        }
        
        # 获取描述文本
        if 'description' in ann:
            data['description'] = ann['description']
        else:
            category_name_en = category_mapping.get(category_name, category_name)
            data['description'] = f"A {category_name_en} defect in the fabric. This defect appears as a {category_name_en} pattern on the textile surface."
        
        return data

def create_dataloaders(train_dir, val_dir, train_annotation_file, val_annotation_file, batch_size=8, num_workers=4):
    """创建训练和验证数据加载器
    
    Args:
        train_dir: 训练集图像目录
        val_dir: 验证集图像目录
        train_annotation_file: 训练集标注文件路径
        val_annotation_file: 验证集标注文件路径
        batch_size: 批次大小
        num_workers: 数据加载线程数
    """
    logger = logging.getLogger(__name__)
    
    # 创建训练集
    train_dataset = DefectDataset(
        image_dir=train_dir,
        annotation_file=train_annotation_file,
        split='train',
        test_mode=False  # 训练时使用文本特征
    )
    
    # 创建验证集
    val_dataset = DefectDataset(
        image_dir=val_dir,
        annotation_file=val_annotation_file,
        split='val',
        test_mode=False  # 验证时不使用文本特征
    )
    
    # 统计类别分布
    train_class_dist = {}
    val_class_dist = {}
    
    # 统计训练集类别分布
    for idx in range(len(train_dataset)):
        sample = train_dataset[idx]
        category_id = sample['category_id']
        train_class_dist[category_id] = train_class_dist.get(category_id, 0) + 1
    
    # 统计验证集类别分布
    for idx in range(len(val_dataset)):
        sample = val_dataset[idx]
        category_id = sample['category_id']
        val_class_dist[category_id] = val_class_dist.get(category_id, 0) + 1
    
    # 打印类别分布统计
    logger.info("\n类别分布统计:")
    logger.info("训练集:")
    for cat_id, count in sorted(train_class_dist.items()):
        cat_name = train_dataset.categories[cat_id]
        logger.info(f"类别 {cat_id} ({cat_name}): {count} 个样本")
    
    logger.info("\n验证集:")
    for cat_id, count in sorted(val_class_dist.items()):
        cat_name = val_dataset.categories[cat_id]
        logger.info(f"类别 {cat_id} ({cat_name}): {count} 个样本")
    
    # 创建数据加载器
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True  # 丢弃不完整的最后一个批次
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False  # 保留所有验证样本
    )
    
    return train_loader, val_loader
