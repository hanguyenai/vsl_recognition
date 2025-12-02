"""
Advanced Neural Network Models for Vietnamese Sign Language Recognition
Includes: 
- Baseline LSTM Attention (original)
- Enhanced Multi-Stream LSTM Attention (NEW - with hand focus)

Project VSL Learning - Sudo Code 2025
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, Dict
import numpy as np


# ============================================================================
# BASELINE MODEL (Original)
# ============================================================================

class LSTMWithAttention(nn.Module):
    """LSTM with Bahdanau attention mechanism - BASELINE"""
    
    def __init__(self, input_dim: int, hidden_dim: int, 
                 n_layers: int = 2, dropout: float = 0.3,
                 bidirectional: bool = True):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.bidirectional = bidirectional
        
        self.lstm = nn.LSTM(
            input_dim, hidden_dim, n_layers,
            dropout=dropout if n_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True
        )
        
        # Attention mechanism
        lstm_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        self.attention = nn.Sequential(
            nn.Linear(lstm_output_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1, bias=False)
        )
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, 
                mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input tensor (batch_size, seq_len, input_dim)
            mask: Sequence mask (batch_size, seq_len)
        
        Returns:
            output: Context vector (batch_size, hidden_dim * num_directions)
            attention_weights: Attention weights (batch_size, seq_len)
        """
        # LSTM forward pass
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # Compute attention scores
        attention_scores = self.attention(lstm_out).squeeze(-1)
        
        # Apply mask if provided
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask == 0, -1e4)
        
        # Compute attention weights
        attention_weights = F.softmax(attention_scores, dim=-1)
        
        # Apply attention
        context = torch.bmm(attention_weights.unsqueeze(1), lstm_out).squeeze(1)
        
        return self.dropout(context), attention_weights


class VSLLSTMAttentionModel(nn.Module):
    """BASELINE: LSTM with attention model for VSL recognition"""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Input projection
        self.input_projection = nn.Linear(
            config.model.keypoint_dim,
            config.model.lstm_hidden_size
        )
        
        # LSTM with attention
        self.lstm_attention = LSTMWithAttention(
            config.model.lstm_hidden_size,
            config.model.lstm_hidden_size,
            config.model.lstm_num_layers,
            config.model.dropout,
            config.model.lstm_bidirectional
        )
        
        # Feature dimension after LSTM
        feature_dim = config.model.lstm_hidden_size * 2 if config.model.lstm_bidirectional else config.model.lstm_hidden_size
        
        # Projection head for contrastive learning
        self.projection_head = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, 256)
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Dropout(config.model.dropout),
            nn.Linear(feature_dim, feature_dim // 2),
            nn.ReLU(),
            nn.Dropout(config.model.dropout),
            nn.Linear(feature_dim // 2, config.model.num_classes)
        )
    
    def forward(self, x, mask=None, return_features=False):
        """
        Args:
            x: Input tensor (batch_size, seq_len, keypoint_dim)
            mask: Attention mask (batch_size, seq_len)
            return_features: Whether to return features for contrastive learning
        """
        # Project input
        x = self.input_projection(x)
        
        # LSTM with attention
        features, attention_weights = self.lstm_attention(x, mask)
        
        # Classification
        logits = self.classifier(features)
        
        output = {
            'logits': logits,
            'attention_weights': attention_weights
        }
        
        # Return features if needed
        if return_features:
            projected = self.projection_head(features)
            output['features'] = projected
            output['raw_features'] = features
        
        return output


# ============================================================================
# ENHANCED MODEL (NEW - Multi-Stream with Hand Focus)
# ============================================================================

class HandFeatureEnhancer(nn.Module):
    """Enhance hand keypoint features with spatial attention"""
    
    def __init__(self, hand_dim: int, hidden_dim: int):
        super().__init__()
        
        # Spatial attention for hand keypoints
        self.spatial_attention = nn.Sequential(
            nn.Linear(hand_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hand_dim),
            nn.Sigmoid()
        )
        
        # Feature enhancement
        self.enhance = nn.Sequential(
            nn.Linear(hand_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
    
    def forward(self, hand_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hand_features: (batch, seq_len, hand_dim)
        Returns:
            Enhanced hand features: (batch, seq_len, hidden_dim)
        """
        # Compute spatial attention weights
        attention_weights = self.spatial_attention(hand_features)
        
        # Apply attention
        enhanced = hand_features * attention_weights
        
        # Transform to hidden dimension
        output = self.enhance(enhanced)
        
        return output


class TemporalPyramidLSTM(nn.Module):
    """Multi-scale temporal modeling using pyramid of LSTM layers"""
    
    def __init__(self, input_dim: int, hidden_dim: int, num_scales: int = 3):
        super().__init__()
        
        self.num_scales = num_scales
        self.hidden_dim = hidden_dim
        
        # LSTM at different temporal scales
        self.scale_lstms = nn.ModuleList()
        
        in_dim = input_dim  # scale 0 nhận dim ban đầu, vd 512
        for i in range(num_scales):
            lstm = nn.LSTM(
                in_dim,          # input_size
                hidden_dim,      # hidden_size (per direction)
                batch_first=True,
                bidirectional=True
            )
            self.scale_lstms.append(lstm)
            
            # Sau mỗi LSTM, output dim = hidden_dim * 2 (bidirectional)
            in_dim = hidden_dim * 2
        
        # Pooling for downsampling
        self.pools = nn.ModuleList([
            nn.AvgPool1d(kernel_size=2**i, stride=2**i)
            for i in range(1, num_scales)
        ])
        
        # Fusion layer
        self.fusion = nn.Linear(hidden_dim * 2 * num_scales, hidden_dim * 2)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, input_dim)
        Returns:
            Multi-scale features: (batch, seq_len, hidden_dim * 2)
        """
        batch_size, seq_len, _ = x.size()
        scale_outputs = []
        
        current_x = x
        for scale_idx, lstm in enumerate(self.scale_lstms):
            # Process at current scale
            output, _ = lstm(current_x)
            
            # Upsample to original sequence length if needed
            if output.size(1) < seq_len:
                output = output.transpose(1, 2)
                output = F.interpolate(output, size=seq_len, mode='linear', align_corners=False)
                output = output.transpose(1, 2)
            
            scale_outputs.append(output)
            
            # Downsample for next scale
            if scale_idx < self.num_scales - 1:
                current_x = output.transpose(1, 2)
                current_x = self.pools[scale_idx](current_x)
                current_x = current_x.transpose(1, 2)
        
        # Concatenate and fuse
        multi_scale = torch.cat(scale_outputs, dim=-1)
        fused = self.fusion(multi_scale)
        
        return fused


class HierarchicalAttention(nn.Module):
    """Two-level attention: Frame-level + Keypoint-level"""
    
    def __init__(self, hidden_dim: int):
        super().__init__()
        
        # Frame-level attention (temporal)
        self.frame_attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1, bias=False)
        )
        
        # Keypoint-level attention (spatial)
        self.keypoint_attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1, bias=False)
        )
        
        self.dropout = nn.Dropout(0.2)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict]:
        """
        Args:
            x: (batch, seq_len, hidden_dim)
            mask: (batch, seq_len)
        Returns:
            context: (batch, hidden_dim)
            attention_weights: Dict of attention weights
        """
        # Frame-level attention
        frame_scores = self.frame_attention(x).squeeze(-1)
        
        if mask is not None:
            frame_scores = frame_scores.masked_fill(mask == 0, -1e4)
        
        frame_weights = F.softmax(frame_scores, dim=-1)
        
        # Keypoint-level attention
        keypoint_scores = self.keypoint_attention(x).squeeze(-1)
        
        if mask is not None:
            keypoint_scores = keypoint_scores.masked_fill(mask == 0, -1e4)
        
        keypoint_weights = F.softmax(keypoint_scores, dim=-1)
        
        # Combine both attentions
        combined_weights = frame_weights * keypoint_weights
        combined_weights = combined_weights / (combined_weights.sum(dim=1, keepdim=True) + 1e-4)
        
        # Final context
        context = torch.bmm(combined_weights.unsqueeze(1), x).squeeze(1)
        context = self.dropout(context)
        
        attention_info = {
            'frame_weights': frame_weights,
            'keypoint_weights': keypoint_weights,
            'combined_weights': combined_weights
        }
        
        return context, attention_info


class StreamFusion(nn.Module):
    """Adaptive fusion of multiple streams"""
    
    def __init__(self, num_streams: int, feature_dim: int):
        super().__init__()
        
        self.num_streams = num_streams
        
        # Learned fusion weights
        self.fusion_weights = nn.Parameter(torch.ones(num_streams) / num_streams)
        
        # Fusion network
        self.fusion_net = nn.Sequential(
            nn.Linear(feature_dim * num_streams, feature_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(feature_dim * 2, feature_dim)
        )
    
    def forward(self, stream_features: list) -> torch.Tensor:
        """
        Args:
            stream_features: List of (batch, feature_dim) tensors
        Returns:
            Fused features: (batch, feature_dim)
        """
        # Concatenate and fuse
        concatenated = torch.cat(stream_features, dim=-1)
        fused = self.fusion_net(concatenated)
        
        return fused


class EnhancedLSTMAttentionModel(nn.Module):
    """
    ENHANCED: Multi-Stream LSTM Attention Model with Hand Focus
    
    Architecture:
    1. Split keypoints into Hand and Body streams
    2. Hand Stream: Enhancement + Temporal Pyramid + Hierarchical Attention
    3. Body Stream: LSTM + Hierarchical Attention
    4. Adaptive Fusion
    5. Classification
    """
    
    def __init__(self, config):
        super().__init__()
        
        self.config = config
        
        # Keypoint dimensions
        self.pose_dim = config.model.pose_dim
        self.face_dim = config.model.face_dim
        self.left_hand_dim = config.model.left_hand_dim
        self.right_hand_dim = config.model.right_hand_dim
        
        hidden_dim = config.model.lstm_hidden_size
        
        # ============ HAND STREAM ============
        self.hand_enhancer_left = HandFeatureEnhancer(self.left_hand_dim, hidden_dim // 2)
        self.hand_enhancer_right = HandFeatureEnhancer(self.right_hand_dim, hidden_dim // 2)
        
        self.hand_combiner = nn.Linear(hidden_dim, hidden_dim)
        
        # Hand temporal pyramid
        self.hand_pyramid_lstm = TemporalPyramidLSTM(
            hidden_dim, hidden_dim // 2, num_scales=config.model.num_temporal_scales
        )
        
        # Hand attention
        self.hand_attention = HierarchicalAttention(hidden_dim)
        
        # ============ BODY STREAM ============
        self.body_projection = nn.Sequential(
            nn.Linear(self.pose_dim + self.face_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        self.body_lstm = nn.LSTM(
            hidden_dim,
            hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.3
        )
        
        self.body_attention = HierarchicalAttention(hidden_dim * 2)
        
        # ============ FUSION ============
        self.hand_projection = nn.Linear(hidden_dim, hidden_dim * 2)
        
        self.stream_fusion = StreamFusion(
            num_streams=2,
            feature_dim=hidden_dim * 2
        )
        
        # ============ CLASSIFICATION ============
        feature_dim = hidden_dim * 2
        
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(feature_dim, feature_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(feature_dim // 2, config.model.num_classes)
        )
        
        # Projection head for contrastive learning
        self.projection_head = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, 256)
        )
    
    def split_keypoints(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Split keypoints into different body parts
        
        Args:
            x: (batch, seq_len, keypoint_dim)
        Returns:
            Dictionary with split keypoints
        """
        splits = {
            'pose': x[..., :self.pose_dim],
            'face': x[..., self.pose_dim:self.pose_dim + self.face_dim],
            'left_hand': x[..., self.pose_dim + self.face_dim:
                           self.pose_dim + self.face_dim + self.left_hand_dim],
            'right_hand': x[..., self.pose_dim + self.face_dim + self.left_hand_dim:]
        }
        
        return splits
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None, 
                return_features: bool = False) -> Dict[str, torch.Tensor]:
        """
        Forward pass
        
        Args:
            x: (batch, seq_len, keypoint_dim)
            mask: (batch, seq_len)
            return_features: Whether to return intermediate features
        """
        # Split keypoints
        parts = self.split_keypoints(x)
        
        # ============ HAND STREAM ============
        left_enhanced = self.hand_enhancer_left(parts['left_hand'])
        right_enhanced = self.hand_enhancer_right(parts['right_hand'])
        
        hand_combined = torch.cat([left_enhanced, right_enhanced], dim=-1)
        hand_combined = self.hand_combiner(hand_combined)
        
        hand_temporal = self.hand_pyramid_lstm(hand_combined)
        hand_context, hand_attn_info = self.hand_attention(hand_temporal, mask)
        hand_features = self.hand_projection(hand_context)
        
        # ============ BODY STREAM ============
        body_combined = torch.cat([parts['pose'], parts['face']], dim=-1)
        body_projected = self.body_projection(body_combined)
        
        body_output, _ = self.body_lstm(body_projected)
        body_context, body_attn_info = self.body_attention(body_output, mask)
        body_features = body_context
        
        # ============ FUSION ============
        fused_features = self.stream_fusion([hand_features, body_features])
        
        # ============ CLASSIFICATION ============
        logits = self.classifier(fused_features)
        
        output = {
            'logits': logits,
            'raw_features': fused_features
        }
        
        if return_features:
            projected = self.projection_head(fused_features)
            output['features'] = projected
            output['hand_attention'] = hand_attn_info
            output['body_attention'] = body_attn_info
            output['stream_weights'] = F.softmax(self.stream_fusion.fusion_weights, dim=0)
        
        return output


# ============================================================================
# MODEL FACTORY
# ============================================================================

def create_model(config) -> nn.Module:
    """
    Factory function to create model based on configuration
    
    Args:
        config: VSLConfig object
        
    Returns:
        Model instance (baseline or enhanced)
    """
    model_type = config.model.model_type.lower()
    
    if model_type == "lstm_attention":
        print("=" * 80)
        print("CREATING BASELINE LSTM ATTENTION MODEL")
        print("=" * 80)
        model = VSLLSTMAttentionModel(config)
        
    elif model_type == "enhanced_lstm_attention":
        print("=" * 80)
        print("CREATING ENHANCED MULTI-STREAM LSTM ATTENTION MODEL")
        print("=" * 80)
        model = EnhancedLSTMAttentionModel(config)
        
    else:
        raise ValueError(
            f"Unknown model type: {model_type}\n"
            f"Available options: 'lstm_attention', 'enhanced_lstm_attention'"
        )
    
    # Count parameters
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {n_params:,}")
    print(f"Trainable parameters: {n_trainable:,}")
    print("=" * 80)
    
    return model


# ============================================================================
# TESTING
# ============================================================================

if __name__ == "__main__":
    from utils.config import VSLConfig
    
    config = VSLConfig()
    
    # Test input
    batch_size = 4
    seq_len = 60
    keypoint_dim = 201
    
    x = torch.randn(batch_size, seq_len, keypoint_dim)
    mask = torch.ones(batch_size, seq_len)
    mask[0, 40:] = 0  # Simulate padding
    
    print("\n" + "=" * 80)
    print("TESTING MODELS")
    print("=" * 80)
    
    # Test baseline
    print("\n>>> Testing BASELINE model...")
    config.model.model_type = "lstm_attention"
    baseline_model = create_model(config)
    
    output = baseline_model(x, mask, return_features=True)
    print(f"Logits shape: {output['logits'].shape}")
    print(f"Features shape: {output['features'].shape}")
    print(f"Attention weights shape: {output['attention_weights'].shape}")
    
    # Test enhanced
    print("\n>>> Testing ENHANCED model...")
    config.model.model_type = "enhanced_lstm_attention"
    enhanced_model = create_model(config)
    
    output = enhanced_model(x, mask, return_features=True)
    print(f"Logits shape: {output['logits'].shape}")
    print(f"Features shape: {output['features'].shape}")
    print(f"Stream weights: {output['stream_weights']}")
    print(f"Hand attention keys: {output['hand_attention'].keys()}")
    print(f"Body attention keys: {output['body_attention'].keys()}")
    
    print("\n" + "=" * 80)
    print("✅ ALL TESTS PASSED!")
    print("=" * 80)