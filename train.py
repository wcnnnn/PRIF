import os
import torch
import torch.nn as nn
from torch.optim import Adam
from tqdm import tqdm
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PRIF import PRIF
from dataloder.crack500_dataloder import create_dataloaders as create_crack500_dataloaders
from dataloder.ISICdataloder import create_dataloaders as create_isic_dataloaders
from dataloder.dataloder import create_dataloaders 
from dataloder.gapsdataloder import create_dataloaders as create_gaps_dataloaders
from dataloder.keloktordataloder import create_dataloaders as create_kolektor_dataloaders
from dataloder.mt_dataloder import create_dataloaders as create_mt_dataloaders
from dataloder.mvtecdataloder import  create_dataloaders as create_mvtec_dataloaders
from dataloder.vocdataloder import create_dataloaders as create_voc_dataloaders
from copy import deepcopy
import random
import numpy as np
from misc.metric import SegmentationMetric
import transform as custom_transform
from PIL import Image

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

class ECEMetric:
    def __init__(self, n_bins=15, device='cuda'):
        self.n_bins = n_bins
        self.bin_boundaries = torch.linspace(0, 1, n_bins + 1, device=device)
        self.bin_lowers = self.bin_boundaries[:-1]
        self.bin_uppers = self.bin_boundaries[1:]
        self.reset()

    def reset(self):
        self.bin_accuracies = torch.zeros(self.n_bins, device=self.bin_lowers.device)
        self.bin_confidences = torch.zeros(self.n_bins, device=self.bin_lowers.device)
        self.bin_counts = torch.zeros(self.n_bins, device=self.bin_lowers.device)
        self.total_pixels = 0

    def update(self, probs, labels):
        if labels.dim() == 4 and labels.shape[1] == 1:
            labels = labels.squeeze(1)
        
        B, C, H, W = probs.shape
        flat_probs = probs.permute(0, 2, 3, 1).reshape(-1, C)
        flat_labels = labels.reshape(-1)

        confidences, predictions = torch.max(flat_probs, dim=1)
        accuracies = predictions.eq(flat_labels)
        
        self.total_pixels += len(flat_labels)

        for i in range(self.n_bins):
            in_bin = (confidences > self.bin_lowers[i]) & (confidences <= self.bin_uppers[i])
            bin_count = in_bin.sum().item()
            
            if bin_count > 0:
                self.bin_counts[i] += bin_count
                self.bin_accuracies[i] += accuracies[in_bin].sum().item()
                self.bin_confidences[i] += confidences[in_bin].sum().item()

    def get_ece(self):
        if self.total_pixels == 0:
            return 0.0
            
        ece = torch.tensor(0.0, device=self.bin_lowers.device)
        for i in range(self.n_bins):
            if self.bin_counts[i] > 0:
                prop_in_bin = self.bin_counts[i] / self.total_pixels
                accuracy_in_bin = self.bin_accuracies[i] / self.bin_counts[i]
                avg_confidence_in_bin = self.bin_confidences[i] / self.bin_counts[i]
                ece += torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
        
        return ece.item()

class UNetSeg(nn.Module):
    def __init__(self,
                 backbone_cfg,
                 train_cfg=None,
                 test_cfg=None,
                 pretrained=None):
        super(UNetSeg, self).__init__()

        self.backbone_type = 'PRIF'
        self.n_classes = backbone_cfg.get('n_classes', 2)
        
        self.use_decode_head = False
        
        prif_cfg = backbone_cfg.copy()
        prif_cfg.pop('type', None)
        prif_cfg['n_classes'] = self.n_classes
        
        if 'n_channels' in prif_cfg:
            prif_cfg['input_channel'] = prif_cfg.pop('n_channels')

        self.backbone = PRIF(**prif_cfg)
        
        if pretrained:
            self.backbone.init_weights(pretrained)

        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        
    def forward(self, x, label=None, return_loss=True, **kwargs):
        if return_loss:
            teacher_logits = kwargs.get('teacher_logits')
            outputs = self.backbone(x, teacher_logits=teacher_logits)
            return {
                'final_logits': outputs['final_logits'],
                'scout_logits': outputs['scout_logits']
            }
        else:
            outputs_dict = self.backbone(x, teacher_logits=None)
            outputs_dict['main_pred'] = outputs_dict['final_logits']
            return outputs_dict

    def evidential_loss_segmentation(self, evidence, target, epsilon=1e-10):
        alpha = evidence + 1
        
        target_one_hot = F.one_hot(target, num_classes=self.n_classes).permute(0, 3, 1, 2)
        
        S = torch.sum(alpha, dim=1, keepdim=True)

        log_likelihood_err = torch.sum(target_one_hot * (torch.log(S) - torch.log(alpha)), dim=1)
        
        return torch.mean(log_likelihood_err)


class SegTrainer:
    def __init__(self,
                 model_cfg,
                 data_cfg,
                 work_dir,
                 batch_size=4,
                 num_workers=4,
                 lr=0.001,
                 epochs=100,
                 eval_interval=1,
                 save_interval=10,
                 dataset_type='fabric',
                 unlabeled_ratio=0.5,
                 consistency_criterion='mse',
                 consistency_weight=10.0,
                 consistency_rampup=40.0,
                 ema_decay=0.99,
                 lambda_lr=1e-3,
                 use_scout_loss=True,
                 scout_loss_weight=0.4,
                 scout_loss_type='evidential'
                 ):
        
        self.work_dir = work_dir
        os.makedirs(work_dir, exist_ok=True)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.dataset_type = dataset_type
        self.unlabeled_ratio = unlabeled_ratio

        if consistency_criterion == 'mse':
            self.consistency_criterion = nn.MSELoss()
        elif consistency_criterion == 'kl':
            self.consistency_criterion = nn.KLDivLoss(reduction='batchmean')
        else:
            raise ValueError(f"Unknown consistency criterion: {consistency_criterion}")
        
        self.setup_logger()

        if dataset_type == 'fabric':
            self.train_loader, self.val_loader = create_dataloaders(
                train_dir=data_cfg['train_dir'],
                val_dir=data_cfg['val_dir'],
                train_annotation_file=data_cfg['train_annotation_file'],
                val_annotation_file=data_cfg['val_annotation_file'],
                batch_size=batch_size,
                num_workers=num_workers
            )
        elif dataset_type == 'crack500':
            self.train_loader, self.val_loader = create_crack500_dataloaders(
                data_dir=data_cfg['data_dir'],
                batch_size=batch_size,
                num_workers=num_workers,
                debug=data_cfg.get('debug', False)
            )
        elif dataset_type == 'kolektor':
            self.train_loader, self.val_loader = create_kolektor_dataloaders(
                data_dir=data_cfg['data_dir'],
                batch_size=batch_size,
                num_workers=num_workers,
                debug=data_cfg.get('debug', False)
            )
        elif dataset_type == 'gaps':
            self.train_loader, self.val_loader = create_gaps_dataloaders(
                data_dir=data_cfg['data_dir'],
                batch_size=batch_size,
                num_workers=num_workers,
                debug=data_cfg.get('debug', False)
            )
        elif dataset_type == 'isic':
            self.train_loader, self.val_loader = create_isic_dataloaders(
                data_dir=data_cfg['data_dir'],
                batch_size=batch_size,
                num_workers=num_workers,
                debug=data_cfg.get('debug', False)
            )
        elif dataset_type == 'mt':
            self.train_loader, self.val_loader = create_mt_dataloaders(
                data_dir=data_cfg['data_dir'],
                batch_size=batch_size,
                num_workers=num_workers,
                debug=data_cfg.get('debug', False)
            )
        elif dataset_type == 'mvtec':
            self.train_loader, self.val_loader = create_mvtec_dataloaders(
                data_dir=data_cfg['data_dir'],
                batch_size=batch_size,
                num_workers=num_workers,
                debug=data_cfg.get('debug', False)
            )
        elif dataset_type == 'voc':
            self.train_loader, self.val_loader = create_voc_dataloaders(
                data_dir=data_cfg['data_dir'],
                batch_size=batch_size,
                num_workers=num_workers,
                debug=data_cfg.get('debug', False)
            )
        else:
            raise ValueError(f"Unknown dataset type: {dataset_type}")

        if hasattr(self.train_loader.dataset, 'num_classes'):
            if self.dataset_type == 'voc':
                num_classes = self.train_loader.dataset.num_classes
                self.logger.info(f"Dataset 'voc' has {num_classes} classes (incl. background). Setting model n_classes to {num_classes}.")
            else:
                num_classes = self.train_loader.dataset.num_classes + 1
                self.logger.info(f"Dataset '{self.dataset_type}' has {self.train_loader.dataset.num_classes} defect categories. Setting model n_classes to {num_classes}.")
            model_cfg['backbone_cfg']['n_classes'] = num_classes
        else:
            num_classes = model_cfg['backbone_cfg'].get('n_classes', 2)
            self.logger.warning(f"Dataset '{dataset_type}' does not have a 'num_classes' attribute. Using n_classes = {num_classes} from config.")

        self.model = UNetSeg(**model_cfg).to(self.device)
        self.teacher_model = None
        if self.model.backbone_type == 'PRIF':
            self.teacher_model = deepcopy(self.model).to(self.device)
            for param in self.teacher_model.parameters():
                param.requires_grad = False
            
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.logger.info(f'\nStudent Model Parameters:')
        self.logger.info(f'  Total: {total_params:,}')
        self.logger.info(f'  Trainable: {trainable_params:,}')
        
        pud_params = list(self.model.backbone.pud_module.parameters())
        
        guidance_head_params = list(self.model.backbone.scout_head.parameters()) + \
                               list(self.model.backbone.structural_head.parameters())

        main_params = [
            p for name, p in self.model.backbone.named_parameters()
            if 'scout_head' not in name and 'structural_head' not in name and 'pud_module' not in name
        ]

        self.optimizer = Adam([
            {'params': main_params, 'lr': lr},
            {'params': guidance_head_params, 'lr': lr},
            {'params': pud_params, 'lr': lambda_lr}
        ])
        
        self.seg_criterion = nn.CrossEntropyLoss()

        self.epochs = epochs
        self.eval_interval = eval_interval
        self.save_interval = save_interval
        self.global_step = 0

        self.ema_decay = ema_decay
        self.consistency_weight = consistency_weight
        self.consistency_rampup_epochs = consistency_rampup
        self.use_scout_loss = use_scout_loss
        self.scout_loss_weight = scout_loss_weight
        self.scout_loss_type = scout_loss_type
        
        self.metric_final = SegmentationMetric(num_classes=num_classes)
        self.ece_metric_final = ECEMetric(n_bins=15)
        
    def setup_logger(self):
        self.logger = logging.getLogger('train')
        self.logger.setLevel(logging.INFO)
        
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        self.logger.addHandler(console_handler)
        
        file_handler = logging.FileHandler(os.path.join(self.work_dir, 'train.log'))
        file_handler.setLevel(logging.INFO)
        self.logger.addHandler(file_handler)

    def _update_teacher_model(self):
        for teacher_param, student_param in zip(self.teacher_model.parameters(), self.model.parameters()):
            teacher_param.data.mul_(self.ema_decay).add_(student_param.data, alpha=1 - self.ema_decay)

    def get_current_consistency_weight(self, epoch):
        if self.consistency_rampup_epochs == 0:
            return self.consistency_weight
        else:
            return self.consistency_weight * torch.sigmoid(torch.tensor(
                -5.0 * (1.0 - epoch / self.consistency_rampup_epochs))).item()

    def train_epoch(self, epoch):
        self.model.train()
        if self.teacher_model:
            self.teacher_model.train()

        inv_normalize = T.Normalize(
           mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
           std=[1/0.229, 1/0.224, 1/0.225]
        )
        to_pil = T.ToPILImage()

        total_loss, total_sup_loss, total_scout_loss, total_cons_loss = 0, 0, 0, 0
        
        with tqdm(total=len(self.train_loader), desc=f'Epoch {epoch}') as pbar:
            for batch_idx, data in enumerate(self.train_loader):
                imgs = data['image'].to(self.device)
                masks = data['mask'].to(self.device)
                is_labeled_flags = data.get('is_labeled', None)
                batch_size = imgs.shape[0]

                imgs_weak_list, masks_weak_list = [], []
                imgs_strong_list = []

                for i in range(batch_size):
                    img_tensor = imgs[i]
                    mask_tensor = masks[i]
                    
                    if batch_idx == 0 and i == 0:
                        print("\n--- Mask Debug Start (batch 0, item 0) ---")
                        print(f"[1] Initial mask_tensor from dataloader: shape={mask_tensor.shape}, dtype={mask_tensor.dtype}, unique={torch.unique(mask_tensor)}")

                    processed_mask_tensor = (mask_tensor > 0).to(mask_tensor.dtype)

                    if batch_idx == 0 and i == 0:
                        print(f"[2] Processed mask_tensor (>0): shape={processed_mask_tensor.shape}, dtype={processed_mask_tensor.dtype}, unique={torch.unique(processed_mask_tensor)}")

                    img_pil = to_pil(inv_normalize(img_tensor.cpu()).clamp(0, 1))
                    mask_pil = Image.fromarray(processed_mask_tensor.squeeze(0).cpu().numpy().astype(np.uint8), mode='L')
                    
                    img_weak_pil, mask_weak_pil = custom_transform.hflip(img_pil, mask_pil, p=0.5)

                    img_strong_pil = custom_transform.blur(img_weak_pil, p=0.5)

                    img_weak, mask_weak = custom_transform.normalize(img_weak_pil, mask_weak_pil)
                    img_strong, _ = custom_transform.normalize(img_strong_pil, mask_weak_pil)

                    if batch_idx == 0 and i == 0:
                        unique_vals = torch.unique(mask_weak.flatten())
                        print(f"[3] mask_weak after normalize: shape={mask_weak.shape}, dtype={mask_weak.dtype}, min={mask_weak.min():.6f}, max={mask_weak.max():.6f}, unique[:10]={unique_vals[:10]}")

                    mask_weak = (mask_weak > 0).long()

                    if batch_idx == 0 and i == 0:
                        print(f"[4] mask_weak after correction (>0).long(): shape={mask_weak.shape}, dtype={mask_weak.dtype}, unique={torch.unique(mask_weak)}")
                        print("-------------------------------------------------")

                    imgs_weak_list.append(img_weak)
                    masks_weak_list.append(mask_weak.unsqueeze(0))
                    imgs_strong_list.append(img_strong)

                imgs_weak = torch.stack(imgs_weak_list).to(self.device)
                masks_strong = torch.stack(masks_weak_list).to(self.device)
                imgs_strong = torch.stack(imgs_strong_list).to(self.device)

                if self.dataset_type == 'voc' and is_labeled_flags is not None:
                    labeled_indices = torch.where(is_labeled_flags)[0]
                    unlabeled_indices = torch.where(~is_labeled_flags)[0]
                    num_labeled = len(labeled_indices)
                    num_unlabeled = len(unlabeled_indices)
                else:
                    num_unlabeled = int(self.unlabeled_ratio * batch_size)
                    num_labeled = batch_size - num_unlabeled
                    indices = torch.randperm(batch_size)
                    labeled_indices = indices[:num_labeled]
                    unlabeled_indices = indices[num_labeled:]

                self.optimizer.zero_grad()
                
                total_batch_loss = torch.tensor(0.0, device=self.device)
                sup_loss_item, scout_loss_item, cons_loss_item = 0.0, 0.0, 0.0

                if num_labeled > 0:
                    labeled_imgs_weak = imgs_weak[labeled_indices]
                    labeled_imgs_strong = imgs_strong[labeled_indices]
                    labeled_masks_strong = masks_strong[labeled_indices]

                    with torch.no_grad():
                        teacher_outputs_sup = self.teacher_model(labeled_imgs_weak, return_loss=False)
                        teacher_logits_sup = teacher_outputs_sup['main_pred']
                    
                    student_outputs_sup = self.model(labeled_imgs_strong, return_loss=True, teacher_logits=teacher_logits_sup)
                    student_final_logits_sup = student_outputs_sup['final_logits']
                    
                    label_squeezed = labeled_masks_strong.squeeze(1).long()
                    
                    if batch_idx == 0:
                        print(f"\n[5] Final label_squeezed for loss (batch 0): shape={label_squeezed.shape}, dtype={label_squeezed.dtype}, unique={torch.unique(label_squeezed)}")
                        print(f"    logits shape for loss (batch 0): {student_final_logits_sup.shape}")
                        print("--- Mask Debug End ---")

                    loss_seg = self.seg_criterion(student_final_logits_sup, label_squeezed)
                    sup_loss_item = loss_seg.item()

                    loss_scout = torch.tensor(0.0, device=self.device)
                    if self.use_scout_loss and 'scout_logits' in student_outputs_sup:
                        scout_logits = student_outputs_sup['scout_logits']
                        _, _, h_scout, w_scout = scout_logits.shape
                        label_scout = F.interpolate(labeled_masks_strong.float(), size=(h_scout, w_scout), mode='nearest').squeeze(1).long()
                        if self.scout_loss_type == 'evidential':
                            scout_evidence = F.softplus(scout_logits)
                            loss_scout = self.model.evidential_loss_segmentation(scout_evidence, label_scout)
                        elif self.scout_loss_type == 'ce':
                            loss_scout = self.seg_criterion(scout_logits, label_scout)
                        scout_loss_item = loss_scout.item()

                    supervised_loss = loss_seg + self.scout_loss_weight * loss_scout
                    total_batch_loss += supervised_loss

                if num_unlabeled > 0:
                    unlabeled_imgs_weak = imgs_weak[unlabeled_indices]
                    unlabeled_imgs_strong = imgs_strong[unlabeled_indices]

                    with torch.no_grad():
                        teacher_outputs_unsup = self.teacher_model(unlabeled_imgs_weak, return_loss=False)
                        teacher_logits_unsup = teacher_outputs_unsup['main_pred']
                    
                    student_outputs_unsup = self.model(unlabeled_imgs_strong, return_loss=True, teacher_logits=teacher_logits_unsup)
                    student_final_logits_unsup = student_outputs_unsup['final_logits']
                    
                    student_probs = F.softmax(student_final_logits_unsup, dim=1)
                    teacher_probs = F.softmax(teacher_logits_unsup, dim=1)
                    
                    if isinstance(self.consistency_criterion, nn.KLDivLoss):
                        consistency_loss = self.consistency_criterion(F.log_softmax(student_final_logits_unsup, dim=1), teacher_probs.detach())
                    else:
                        consistency_loss = self.consistency_criterion(student_probs, teacher_probs.detach())
                    
                    cons_loss_item = consistency_loss.item()
                    
                    current_consistency_weight = self.get_current_consistency_weight(epoch)
                    total_batch_loss += current_consistency_weight * consistency_loss
                
                if total_batch_loss.item() > 1e-8:
                    total_batch_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
                    self.optimizer.step()
                
                if self.teacher_model:
                    self._update_teacher_model()
                
                self.global_step += 1
                
                total_loss += total_batch_loss.item()
                total_sup_loss += sup_loss_item
                total_scout_loss += scout_loss_item
                total_cons_loss += cons_loss_item

                avg_sup_loss = total_sup_loss / (batch_idx + 1)
                avg_scout_loss = total_scout_loss / (batch_idx + 1)
                avg_cons_loss = total_cons_loss / (batch_idx + 1)
                
                pbar_postfix = {}
                if num_labeled > 0:
                    pbar_postfix['sup_loss'] = f'{avg_sup_loss:.4f}'
                    if self.use_scout_loss:
                        pbar_postfix['scout_loss'] = f'{avg_scout_loss:.4f}'
                if num_unlabeled > 0:
                    pbar_postfix['cons_loss'] = f'{avg_cons_loss:.4f}'
                
                pbar.set_postfix(pbar_postfix)
                pbar.update(1)
        
        num_batches = len(self.train_loader)
        final_avg_loss = total_loss / num_batches
        self.logger.info(f"Epoch {epoch} finished. Average Total Loss: {final_avg_loss:.4f}")
        if num_labeled > 0:
            final_avg_sup_loss = total_sup_loss / num_batches
            self.logger.info(f"  - Average Supervised Loss: {final_avg_sup_loss:.4f}")
            if self.use_scout_loss:
                final_avg_scout_loss = total_scout_loss / num_batches
                self.logger.info(f"  - Average Scout Loss: {final_avg_scout_loss:.4f}")
        if num_unlabeled > 0:
            final_avg_cons_loss = total_cons_loss / num_batches
            self.logger.info(f"  - Average Consistency Loss: {final_avg_cons_loss:.4f}")

        return final_avg_loss

    @torch.no_grad()
    def evaluate(self):
        self.model.eval()
        self.metric_final.reset()
        self.ece_metric_final.reset()
        
        total_time = 0
        total_samples = 0
        
        for data in tqdm(self.val_loader, desc='Evaluating'):
            imgs = data['image'].to(self.device)
            masks = data['mask'].to(self.device)
            masks_for_ece = masks.squeeze(1) 
            batch_size = imgs.shape[0]
            
            start_time = torch.cuda.Event(enable_timing=True)
            end_time = torch.cuda.Event(enable_timing=True)
            
            start_time.record()
            outputs = self.model(imgs, return_loss=False)
            end_time.record()
            torch.cuda.synchronize()
            
            total_time += start_time.elapsed_time(end_time)
            total_samples += batch_size

            pred_final = outputs['main_pred']
            
            self.metric_final.update(pred_final, masks)

            pred_final_probs = torch.softmax(pred_final, dim=1)
            self.ece_metric_final.update(pred_final_probs, masks_for_ece)

        avg_time_per_sample = total_time / total_samples
        fps = 1000 / avg_time_per_sample
        final_ece = self.ece_metric_final.get_ece()

        eval_results = {
            'Final_mIoU': self.metric_final.mean_iou(),
            'Final_Dice': self.metric_final.dice_coefficient(),
            'Pixel_Acc': self.metric_final.pixel_accuracy(),
            'Final_ECE': final_ece,
            'Inference_Time_ms': avg_time_per_sample,
            'FPS': fps,
            'per_class_iou': self.metric_final.class_iou()
        }
        
        log_message_parts = [
            f'\nEvaluation Results:',
            f'  Final Metrics -> mIoU: {eval_results["Final_mIoU"]:.4f}, Dice: {eval_results["Final_Dice"]:.4f}, Pixel Acc: {eval_results["Pixel_Acc"]:.4f}, ECE: {eval_results["Final_ECE"]:.4f}'
        ]

        if 'per_class_iou' in eval_results:
            log_message_parts.append('  Per-class mIoU:')
            iou_values = eval_results['per_class_iou']
            if isinstance(iou_values, np.ndarray):
                iou_values = iou_values.tolist()

            class_names = {}
            if self.dataset_type == 'voc':
                from dataloder.vocdataloder import VOC_CLASSES
                class_names = {i: name for i, name in enumerate(VOC_CLASSES)}
            elif hasattr(self.val_loader.dataset, 'categories'):
                class_names = {0: 'background'}
                for cat_id, cat_name in self.val_loader.dataset.categories.items():
                    class_names[cat_id] = cat_name
            
            if class_names:
                for i, iou in enumerate(iou_values):
                    class_name = class_names.get(i, f'class_{i}')
                    log_message_parts.append(f'    - {class_name:<15}: {iou:.4f}')

        log_message_parts.extend([
            f'  Inference Time: {eval_results["Inference_Time_ms"]:.2f} ms/sample',
            f'  Throughput: {eval_results["FPS"]:.2f} FPS'
        ])
        
        self.logger.info('\n'.join(log_message_parts))
        
        return eval_results

    def save_checkpoint(self, epoch, eval_results=None):
        state_dict = {
            'epoch': epoch,
            'state_dict': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
        }
        if eval_results is not None:
            state_dict['eval_results'] = eval_results
            
        save_path = os.path.join(self.work_dir, f'epoch_{epoch}.pth')
        torch.save(state_dict, save_path)
        self.logger.info(f'Saved full checkpoint: {save_path}')
        
        backbone_state_dict = {
            'epoch': epoch,
            'backbone_state_dict': self.model.backbone.state_dict(),
        }
        if eval_results is not None:
            backbone_state_dict['eval_results'] = eval_results
            miou_val = eval_results.get("Final_mIoU", 0.0)
            backbone_save_name = f'backbone_epoch_{epoch}_miou_{miou_val:.4f}.pth'
        else:
            backbone_save_name = f'backbone_epoch_{epoch}.pth'
            
        backbone_save_path = os.path.join(self.work_dir, backbone_save_name)
        torch.save(backbone_state_dict, backbone_save_path)
        self.logger.info(f'Saved backbone weights: {backbone_save_path}')

    def train(self):
        best_miou = 0
        best_backbone_path = None
        
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.logger.info(f'\nStudent Model Parameters:')
        self.logger.info(f'  Total: {total_params:,}')
        self.logger.info(f'  Trainable: {trainable_params:,}')
        self.logger.info(f'  Non-trainable: {total_params - trainable_params:,}\n')
        self.logger.info(f'Dataset Type: {self.dataset_type}\n')
        if self.unlabeled_ratio > 0:
            self.logger.info(f'Semi-supervised mode enabled. Unlabeled Ratio: {self.unlabeled_ratio * 100}%\n')

        for epoch in range(1, self.epochs + 1):
            self.train_epoch(epoch)
            
            if epoch % self.eval_interval == 0:
                eval_results = self.evaluate()
                
                if eval_results['Final_mIoU'] > best_miou:
                    best_miou = eval_results['Final_mIoU']
                    self.save_checkpoint(epoch, eval_results)
                    self.logger.info(f'New best mIoU: {best_miou:.4f}')
                    backbone_save_name = f'backbone_epoch_{epoch}_miou_{eval_results["Final_mIoU"]:.4f}.pth'
                    best_backbone_path_new = os.path.join(self.work_dir, 'best_backbone.pth')
                    
                    if best_backbone_path and os.path.exists(best_backbone_path):
                        try:
                            os.remove(best_backbone_path)
                        except:
                            pass
                    
                    try:
                        os.symlink(backbone_save_name, best_backbone_path_new)
                        best_backbone_path = best_backbone_path_new
                        self.logger.info(f'Updated best backbone link: {best_backbone_path}')
                    except:
                        self.logger.warning('Failed to create symlink for best backbone weights')
            
            if epoch % self.save_interval == 0 and epoch != self.epochs:
                self.save_checkpoint(epoch)

if __name__ == '__main__':
    set_seed(3407)

    dataset_type = 'fabric'
    
    if dataset_type == 'fabric':
        data_cfg = {
            'train_dir': 'dataset/训练',
            'val_dir': 'dataset/测试',
            'train_annotation_file': 'processed_annotations/train_annotations_coco.json',
            'val_annotation_file': 'processed_annotations/test_annotations_coco.json'
        }
    elif dataset_type == 'crack500':
        data_cfg = {
            'data_dir': 'crack500',
            'debug': False
        }
    elif dataset_type == 'gaps':
        data_cfg = {
            'data_dir': 'Gaps',
            'debug': True
        }
    elif dataset_type == 'isic':
        data_cfg = {
            'data_dir': 'ISIC2018',
            'debug': False
        }
    elif dataset_type == 'mt':
        data_cfg = {
            'data_dir': 'MT',
            'debug': True
        }
    elif dataset_type == 'mvtec':
        data_cfg = {
            'data_dir': 'MVTEC',
            'debug': True
        }
    elif dataset_type == 'voc':
        data_cfg = {
            'data_dir': 'VOC2012',
            'debug': False
        }
    else:
        data_cfg = {
            'data_dir': 'kolektor',
            'debug': True
        }
    
    use_scout_loss = True
    scout_loss_type = 'ce' 

    model_cfg = dict(
        backbone_cfg=dict(
            type='PRIF',
            n_channels=3,
            n_classes=2,
            base_c=32,
        ),
        train_cfg=dict(
        ),
        pretrained=None
    )
    work_dir = f'./work_dirs/semiprif_mt_seg_{dataset_type}dcn'
    if use_scout_loss:
        work_dir += f'_{scout_loss_type}_loss'
    else:
        work_dir += '_no_scout_loss'

    trainer = SegTrainer(
        model_cfg=model_cfg,
        data_cfg=data_cfg,
        work_dir=work_dir,
        batch_size=4,
        num_workers=4,
        lr=0.0001,
        epochs=150,
        dataset_type=dataset_type,
        unlabeled_ratio=0.5,      
        consistency_criterion='mse', 
        consistency_weight=10.0,     
        consistency_rampup=40,      
        ema_decay=0.99,
        lambda_lr=1e-3,
        use_scout_loss=use_scout_loss,
        scout_loss_weight=0.4,
        scout_loss_type=scout_loss_type
    )
    
    trainer.train()
