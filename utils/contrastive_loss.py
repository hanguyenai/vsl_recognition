"""
Contrastive Loss Implementation for VSL
Thêm vào project hiện tại để phân biệt similar signs

Đặt file này vào: utils/contrastive_loss.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SupervisedContrastiveLoss(nn.Module):
    """
    Supervised Contrastive Loss
    Kéo embeddings của cùng class lại gần, đẩy khác class ra xa
    
    Reference: https://arxiv.org/abs/2004.11362
    """
    
    def __init__(self, temperature: float = 0.07):
        """
        Args:
            temperature: Temperature parameter for scaling similarities
                        Thấp hơn = stricter, cao hơn = softer
                        Thường dùng: 0.05, 0.07, 0.1
        """
        super().__init__()
        self.temperature = temperature
    
    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: Normalized embeddings (batch_size, feature_dim)
            labels: Ground truth labels (batch_size,)
        
        Returns:
            Contrastive loss scalar
        """
        device = features.device
        batch_size = features.shape[0]
        
        # Normalize features to unit sphere
        features = F.normalize(features, dim=1)
        
        # Compute similarity matrix: (batch, batch)
        # similarity[i,j] = cosine similarity between sample i and j
        similarity_matrix = torch.matmul(features, features.T) / self.temperature
        
        # Create mask for positive pairs (same class)
        labels = labels.contiguous().view(-1, 1)
        mask_positive = torch.eq(labels, labels.T).float().to(device)
        
        # Remove diagonal (self-contrast)
        logits_mask = torch.scatter(
            torch.ones_like(mask_positive),
            1,
            torch.arange(batch_size).view(-1, 1).to(device),
            0
        )
        mask_positive = mask_positive * logits_mask
        
        # Compute log probabilities
        # exp_logits: sum of exp(similarity) for all negatives
        exp_logits = torch.exp(similarity_matrix) * logits_mask
        log_prob = similarity_matrix - torch.log(exp_logits.sum(1, keepdim=True) + 1e-8)
        
        # Mean log-likelihood over positive pairs
        # For each sample, average over all positive pairs
        mean_log_prob_pos = (mask_positive * log_prob).sum(1) / (mask_positive.sum(1) + 1e-8)
        
        # Loss is negative log-likelihood
        loss = -mean_log_prob_pos.mean()
        
        return loss


class CombinedLoss(nn.Module):
    """
    Combined Loss: CrossEntropy + Contrastive
    
    Total Loss = ce_weight × CrossEntropy + contrastive_weight × Contrastive
    """
    
    def __init__(self, 
                 temperature: float = 0.07,
                 ce_weight: float = 1.0,
                 contrastive_weight: float = 0.5):
        """
        Args:
            temperature: Temperature for contrastive loss
            ce_weight: Weight for CrossEntropy loss (thường = 1.0)
            contrastive_weight: Weight for Contrastive loss (thử: 0.3, 0.5, 0.7)
        """
        super().__init__()
        
        self.ce_loss = nn.CrossEntropyLoss()
        self.contrastive_loss = SupervisedContrastiveLoss(temperature)
        
        self.ce_weight = ce_weight
        self.contrastive_weight = contrastive_weight
    
    def forward(self, 
                logits: torch.Tensor, 
                features: torch.Tensor, 
                labels: torch.Tensor) -> tuple:
        """
        Args:
            logits: Classification logits (batch_size, num_classes)
            features: Feature embeddings (batch_size, feature_dim)
            labels: Ground truth labels (batch_size,)
        
        Returns:
            (total_loss, loss_dict)
        """
        # CrossEntropy loss
        ce_loss = self.ce_loss(logits, labels)
        
        # Contrastive loss
        cont_loss = self.contrastive_loss(features, labels)
        
        # Combined loss
        total_loss = self.ce_weight * ce_loss + self.contrastive_weight * cont_loss
        
        # Loss dict for logging
        loss_dict = {
            'ce_loss': ce_loss.item(),
            'contrastive_loss': cont_loss.item(),
            'total_loss': total_loss.item()
        }
        
        return total_loss, loss_dict


if __name__ == "__main__":
    # Test contrastive loss
    print("Testing Contrastive Loss...")
    
    batch_size = 16
    feature_dim = 256
    num_classes = 68
    
    # Dummy data
    features = torch.randn(batch_size, feature_dim)
    logits = torch.randn(batch_size, num_classes)
    labels = torch.randint(0, num_classes, (batch_size,))
    
    # Test SupervisedContrastiveLoss
    cont_loss_fn = SupervisedContrastiveLoss(temperature=0.07)
    cont_loss = cont_loss_fn(features, labels)
    print(f"✓ Supervised Contrastive Loss: {cont_loss.item():.4f}")
    
    # Test CombinedLoss
    combined_loss_fn = CombinedLoss(
        temperature=0.07,
        ce_weight=1.0,
        contrastive_weight=0.5
    )
    total_loss, loss_dict = combined_loss_fn(logits, features, labels)
    print(f"✓ Combined Loss: {total_loss.item():.4f}")
    print(f"  CE Loss: {loss_dict['ce_loss']:.4f}")
    print(f"  Contrastive Loss: {loss_dict['contrastive_loss']:.4f}")
    
    print("\n✓ All tests passed!")