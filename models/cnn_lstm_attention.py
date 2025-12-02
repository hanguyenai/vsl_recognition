"""
Advanced Neural Network Models for Vietnamese Sign Language Recognition
UPDATED: Added Temporal Convolution (1D-CNN) for local feature extraction and smoothing.

Includes: 
- Baseline LSTM Attention
- Enhanced Multi-Stream LSTM Attention + Temporal Conv
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, Dict
import numpy as np

# ============================================================================
# UTILITY BLOCKS
# ============================================================================

class TemporalConv(nn.Module):
    """
    1D Convolutional Layer for Temporal Smoothing & Local Feature Extraction.
    Acts like the 'TemporalConv Layer' in video-based architectures but for Keypoints.
    Input: (Batch, Seq_Len, Dim) -> Output: (Batch, Seq_Len, Dim)
    """
    def __init__(self, input_dim: int, hidden_dim: int, kernel_size: int = 5, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            # Padding = kernel_size // 2 để giữ nguyên chiều dài Sequence (Same Padding)
            nn.Conv1d(input_dim, hidden_dim, kernel_size, padding=kernel_size//2),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, seq_len, dim)
        # Conv1d cần input: (batch, dim, seq_len)
        x = x.transpose(1, 2)
        x = self.net(x)
        x = x.transpose(1, 2)
        return x

class HandFeatureEnhancer(nn.Module):
    """Enhance hand keypoint features with spatial attention"""
    def __init__(self, hand_dim: int, hidden_dim: int):
        super().__init__()
        self.spatial_attention = nn.Sequential(
            nn.Linear(hand_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hand_dim),
            nn.Sigmoid()
        )
        self.enhance = nn.Sequential(
            nn.Linear(hand_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
    
    def forward(self, hand_features: torch.Tensor) -> torch.Tensor:
        attention_weights = self.spatial_attention(hand_features)
        enhanced = hand_features * attention_weights
        output = self.enhance(enhanced)
        return output

class TemporalPyramidLSTM(nn.Module):
    """Multi-scale temporal modeling using pyramid of LSTM layers"""
    def __init__(self, input_dim: int, hidden_dim: int, num_scales: int = 3):
        super().__init__()
        self.num_scales = num_scales
        self.hidden_dim = hidden_dim
        self.scale_lstms = nn.ModuleList()
        
        in_dim = input_dim 
        for i in range(num_scales):
            lstm = nn.LSTM(
                in_dim, hidden_dim, batch_first=True, bidirectional=True
            )
            self.scale_lstms.append(lstm)
            in_dim = hidden_dim * 2
        
        self.pools = nn.ModuleList([
            nn.AvgPool1d(kernel_size=2**i, stride=2**i)
            for i in range(1, num_scales)
        ])
        self.fusion = nn.Linear(hidden_dim * 2 * num_scales, hidden_dim * 2)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.size()
        scale_outputs = []
        current_x = x
        for scale_idx, lstm in enumerate(self.scale_lstms):
            output, _ = lstm(current_x)
            
            # Upsample if needed
            if output.size(1) < seq_len:
                output = output.transpose(1, 2)
                output = F.interpolate(output, size=seq_len, mode='linear', align_corners=False)
                output = output.transpose(1, 2)
            
            scale_outputs.append(output)
            
            if scale_idx < self.num_scales - 1:
                current_x = output.transpose(1, 2)
                current_x = self.pools[scale_idx](current_x)
                current_x = current_x.transpose(1, 2)
        
        multi_scale = torch.cat(scale_outputs, dim=-1)
        fused = self.fusion(multi_scale)
        return fused

class HierarchicalAttention(nn.Module):
    """Two-level attention: Frame-level + Keypoint-level"""
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.frame_attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1, bias=False)
        )
        self.keypoint_attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1, bias=False)
        )
        self.dropout = nn.Dropout(0.2)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        frame_scores = self.frame_attention(x).squeeze(-1)
        if mask is not None:
            frame_scores = frame_scores.masked_fill(mask == 0, -1e4)
        frame_weights = F.softmax(frame_scores, dim=-1)
        
        keypoint_scores = self.keypoint_attention(x).squeeze(-1)
        if mask is not None:
            keypoint_scores = keypoint_scores.masked_fill(mask == 0, -1e4)
        keypoint_weights = F.softmax(keypoint_scores, dim=-1)
        
        combined_weights = frame_weights * keypoint_weights
        combined_weights = combined_weights / (combined_weights.sum(dim=1, keepdim=True) + 1e-4)
        
        context = torch.bmm(combined_weights.unsqueeze(1), x).squeeze(1)
        context = self.dropout(context)
        
        attention_info = {
            'frame_weights': frame_weights,
            'keypoint_weights': keypoint_weights,
            'combined_weights': combined_weights
        }
        return context, attention_info

class StreamFusion(nn.Module):
    def __init__(self, num_streams: int, feature_dim: int):
        super().__init__()
        self.num_streams = num_streams
        self.fusion_weights = nn.Parameter(torch.ones(num_streams) / num_streams)
        self.fusion_net = nn.Sequential(
            nn.Linear(feature_dim * num_streams, feature_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(feature_dim * 2, feature_dim)
        )
    
    def forward(self, stream_features: list) -> torch.Tensor:
        concatenated = torch.cat(stream_features, dim=-1)
        fused = self.fusion_net(concatenated)
        return fused

# ============================================================================
# MAIN MODEL: ENHANCED LSTM + TEMPORAL CONV
# ============================================================================

class EnhancedLSTMAttentionModel(nn.Module):
    """
    Architecture:
    1. Split keypoints into Hand and Body streams
    2. Hand Stream: Enhancement -> Combine -> Temporal Conv (NEW) -> Temporal Pyramid -> Attention
    3. Body Stream: Projection -> Temporal Conv (NEW) -> LSTM -> Attention
    4. Adaptive Fusion
    5. Classification
    """
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        self.pose_dim = config.model.pose_dim
        self.face_dim = config.model.face_dim
        self.left_hand_dim = config.model.left_hand_dim
        self.right_hand_dim = config.model.right_hand_dim
        
        hidden_dim = config.model.lstm_hidden_size
        
        # ============ HAND STREAM ============
        # 1. Spatial Enhancement
        self.hand_enhancer_left = HandFeatureEnhancer(self.left_hand_dim, hidden_dim // 2)
        self.hand_enhancer_right = HandFeatureEnhancer(self.right_hand_dim, hidden_dim // 2)
        self.hand_combiner = nn.Linear(hidden_dim, hidden_dim)
        
        # 2. Temporal Convolution (NEW LAYER)
        # Giúp làm mịn chuyển động ngón tay và trích xuất local features
        self.hand_conv = TemporalConv(
            input_dim=hidden_dim, 
            hidden_dim=hidden_dim, 
            kernel_size=5,
            dropout=0.2
        )
        
        # 3. Temporal Pyramid (Global features)
        self.hand_pyramid_lstm = TemporalPyramidLSTM(
            hidden_dim, hidden_dim // 2, num_scales=config.model.num_temporal_scales
        )
        self.hand_attention = HierarchicalAttention(hidden_dim)
        
        # ============ BODY STREAM ============
        # 1. Projection
        self.body_projection = nn.Sequential(
            nn.Linear(self.pose_dim + self.face_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # 2. Temporal Convolution (NEW LAYER)
        # Giúp làm mịn chuyển động cơ thể
        self.body_conv = TemporalConv(
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
            kernel_size=7, # Body di chuyển chậm hơn tay nên kernel lớn hơn xíu
            dropout=0.2
        )
        
        # 3. LSTM (Global features)
        self.body_lstm = nn.LSTM(
            hidden_dim, hidden_dim,
            num_layers=2, batch_first=True, bidirectional=True, dropout=0.3
        )
        self.body_attention = HierarchicalAttention(hidden_dim * 2)
        
        # ============ FUSION & CLASSIFIER ============
        self.hand_projection = nn.Linear(hidden_dim, hidden_dim * 2)
        
        self.stream_fusion = StreamFusion(num_streams=2, feature_dim=hidden_dim * 2)
        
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
        
        self.projection_head = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, 256)
        )
    
    def split_keypoints(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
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
        
        # Split keypoints
        parts = self.split_keypoints(x)
        
        # ============ HAND STREAM FLOW ============
        # 1. Enhance Spatial
        left_enhanced = self.hand_enhancer_left(parts['left_hand'])
        right_enhanced = self.hand_enhancer_right(parts['right_hand'])
        
        # 2. Combine
        hand_combined = torch.cat([left_enhanced, right_enhanced], dim=-1)
        hand_combined = self.hand_combiner(hand_combined)
        
        # 3. Apply Temporal Conv (NEW STEP)
        hand_conv_out = self.hand_conv(hand_combined)
        
        # 4. Apply Pyramid LSTM
        hand_temporal = self.hand_pyramid_lstm(hand_conv_out)
        
        # 5. Attention
        hand_context, hand_attn_info = self.hand_attention(hand_temporal, mask)
        hand_features = self.hand_projection(hand_context)
        
        # ============ BODY STREAM FLOW ============
        # 1. Project
        body_combined = torch.cat([parts['pose'], parts['face']], dim=-1)
        body_projected = self.body_projection(body_combined)
        
        # 2. Apply Temporal Conv (NEW STEP)
        body_conv_out = self.body_conv(body_projected)
        
        # 3. Apply LSTM
        body_output, _ = self.body_lstm(body_conv_out)
        
        # 4. Attention
        body_context, body_attn_info = self.body_attention(body_output, mask)
        body_features = body_context
        
        # ============ FUSION & OUTPUT ============
        fused_features = self.stream_fusion([hand_features, body_features])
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
    model_type = config.model.model_type.lower()
    
    if model_type == "lstm_attention":
        # Code baseline (nếu bạn vẫn giữ class cũ thì import vào hoặc để nguyên)
        # Ở đây tôi tập trung vào class mới
        raise NotImplementedError("Baseline code not included in this snippet.")
        
    elif model_type == "enhanced_lstm_attention":
        print("=" * 80)
        print("CREATING ENHANCED MULTI-STREAM LSTM + TEMPORAL CONV MODEL")
        print("=" * 80)
        model = EnhancedLSTMAttentionModel(config)
        
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {n_params:,}")
    print(f"Trainable parameters: {n_trainable:,}")
    print("=" * 80)
    
    return model