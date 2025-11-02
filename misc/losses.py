import torch
import torch.nn as nn
import torch.nn.functional as F

class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-5):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probas = torch.sigmoid(logits)
        
        probas_flat = probas.view(-1)
        targets_flat = targets.view(-1)
        
        intersection = (probas_flat * targets_flat).sum()
        union = probas_flat.sum() + targets_flat.sum()
        
        dice_score = (2. * intersection + self.smooth) / (union + self.smooth)
        
        return 1 - dice_score 

class BCEWithLogitsLoss(nn.Module):
    def __init__(self):
        super(BCEWithLogitsLoss, self).__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        return self.bce(logits, targets) 