"""
Advanced Neural Network Models for Vietnamese Sign Language Recognition
NEW: GCN Hand Enhancer for better spatial modeling

Project VSL Learning - Sudo Code 2025
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, Dict
import numpy as np


# ============================================================================
# GCN HAND ENHANCER (NEW)
# ============================================================================

class GraphConvolution(nn.Module):
    """Single Graph Convolutional Layer"""
    
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch * seq_len, num_nodes, in_features)
            adj: (num_nodes, num_nodes) - adjacency matrix
        Returns:
            output: (batch * seq_len, num_nodes, out_features)
        """
        support = torch.matmul(x, self.weight)  # (B*T, N, out_features)
        output = torch.matmul(adj, support)     # (B*T, N, out_features)
        
        if self.bias is not None:
            return output + self.bias
        return output


class GCNHandEnhancer(nn.Module):
    """
    Graph Convolutional Network for Hand Keypoint Enhancement
    
    Models the hand as a graph with 21 nodes (MediaPipe hand landmarks)
    Uses spatial relationships between keypoints for better feature extraction
    """
    
    def __init__(self, feature_dim: int = 3, hidden_dim: int = 64, 
                 output_dim: int = 128, num_gcn_layers: int = 2,
                 dropout: float = 0.2):
        super().__init__()
        
        self.feature_dim = feature_dim  # x, y, z per keypoint
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_nodes = 21  # MediaPipe hand has 21 landmarks
        
        # Build hand skeleton adjacency matrix
        self.register_buffer('adj_matrix', self._build_hand_adjacency())
        
        # GCN layers
        self.gcn_layers = nn.ModuleList()
        
        # First layer
        self.gcn_layers.append(GraphConvolution(feature_dim, hidden_dim))
        
        # Hidden layers
        for _ in range(num_gcn_layers - 1):
            self.gcn_layers.append(GraphConvolution(hidden_dim, hidden_dim))
        
        # Batch normalization for each layer
        self.batch_norms = nn.ModuleList([
            nn.BatchNorm1d(self.num_nodes) for _ in range(num_gcn_layers)
        ])
        
        # Output projection
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_dim * self.num_nodes, output_dim * 2),
            nn.LayerNorm(output_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim * 2, output_dim)
        )
        
        self.dropout = nn.Dropout(dropout)
    
    def _build_hand_adjacency(self) -> torch.Tensor:
        """
        Build adjacency matrix for MediaPipe hand skeleton
        
        Hand structure (21 landmarks):
        0: WRIST
        1-4: THUMB (1->2->3->4)
        5-8: INDEX (5->6->7->8)
        9-12: MIDDLE (9->10->11->12)
        13-16: RING (13->14->15->16)
        17-20: PINKY (17->18->19->20)
        
        Returns:
            Normalized adjacency matrix (21, 21)
        """
        num_nodes = 21
        adj = torch.zeros((num_nodes, num_nodes))
        
        # Wrist connections to finger bases
        connections = [
            (0, 1), (0, 5), (0, 9), (0, 13), (0, 17),  # Wrist to all fingers
            # Thumb
            (1, 2), (2, 3), (3, 4),
            # Index
            (5, 6), (6, 7), (7, 8),
            # Middle
            (9, 10), (10, 11), (11, 12),
            # Ring
            (13, 14), (14, 15), (15, 16),
            # Pinky
            (17, 18), (18, 19), (19, 20),
            # Palm connections (between finger bases)
            (1, 5), (5, 9), (9, 13), (13, 17)
        ]
        
        # Build adjacency matrix (undirected graph)
        for i, j in connections:
            adj[i, j] = 1
            adj[j, i] = 1
        
        # Add self-connections
        adj = adj + torch.eye(num_nodes)
        
        # Normalize adjacency matrix (D^-1/2 * A * D^-1/2)
        degree = adj.sum(dim=1)
        degree_inv_sqrt = torch.pow(degree, -0.5)
        degree_inv_sqrt[torch.isinf(degree_inv_sqrt)] = 0.
        degree_matrix = torch.diag(degree_inv_sqrt)
        
        adj_normalized = degree_matrix @ adj @ degree_matrix
        
        return adj_normalized
    
    def forward(self, hand_keypoints: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hand_keypoints: (batch, seq_len, 21 * feature_dim)
                           For MediaPipe: 21 keypoints × 3 (x,y,z) = 63
        Returns:
            Enhanced features: (batch, seq_len, output_dim)
        """
        batch_size, seq_len, _ = hand_keypoints.shape
        
        # Reshape to (batch, seq_len, num_nodes, feature_dim)
        x = hand_keypoints.view(batch_size, seq_len, self.num_nodes, self.feature_dim)
        
        # Reshape to (batch * seq_len, num_nodes, feature_dim)
        x = x.view(batch_size * seq_len, self.num_nodes, self.feature_dim)
        
        # Apply GCN layers
        for i, gcn_layer in enumerate(self.gcn_layers):
            x = gcn_layer(x, self.adj_matrix)
            
            # Batch norm
            x_reshaped = x.permute(0, 2, 1)  # (B*T, features, nodes)
            x_reshaped = self.batch_norms[i](x_reshaped)
            x = x_reshaped.permute(0, 2, 1)  # (B*T, nodes, features)
            
            # Activation and dropout
            x = F.relu(x)
            x = self.dropout(x)
        
        # Global pooling: flatten node features
        x = x.view(batch_size * seq_len, -1)  # (B*T, nodes * hidden_dim)
        
        # Output projection
        x = self.output_projection(x)  # (B*T, output_dim)
        
        # Reshape back to (batch, seq_len, output_dim)
        x = x.view(batch_size, seq_len, self.output_dim)
        
        return x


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
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        attention_scores = self.attention(lstm_out).squeeze(-1)
        
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask == 0, -1e4)
        
        attention_weights = F.softmax(attention_scores, dim=-1)
        context = torch.bmm(attention_weights.unsqueeze(1), lstm_out).squeeze(1)
        
        return self.dropout(context), attention_weights


class VSLLSTMAttentionModel(nn.Module):
    """BASELINE: LSTM with attention model for VSL recognition"""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        self.input_projection = nn.Linear(
            config.model.keypoint_dim,
            config.model.lstm_hidden_size
        )
        
        self.lstm_attention = LSTMWithAttention(
            config.model.lstm_hidden_size,
            config.model.lstm_hidden_size,
            config.model.lstm_num_layers,
            config.model.dropout,
            config.model.lstm_bidirectional
        )
        
        feature_dim = config.model.lstm_hidden_size * 2 if config.model.lstm_bidirectional else config.model.lstm_hidden_size
        
        self.projection_head = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, 256)
        )
        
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
        x = self.input_projection(x)
        features, attention_weights = self.lstm_attention(x, mask)
        logits = self.classifier(features)
        
        output = {
            'logits': logits,
            'attention_weights': attention_weights
        }
        
        if return_features:
            projected = self.projection_head(features)
            output['features'] = projected
            output['raw_features'] = features
        
        return output


# ============================================================================
# ENHANCED MODEL WITH GCN (NEW)
# ============================================================================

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
                in_dim,
                hidden_dim,
                batch_first=True,
                bidirectional=True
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
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict]:
        frame_scores = self.frame_attention(x).squeeze(-1)
        
        if mask is not None:
            frame_scores = frame_scores.masked_fill(mask == 0, -1e4)
        
        frame_weights = F.softmax(frame_scores, dim=-1)
        
        keypoint_scores = self.keypoint_attention(x).squeeze(-1)
        
        if mask is not None:
            keypoint_scores = keypoint_scores.masked_fill(mask == 0, -1e4)
        
        keypoint_weights = F.softmax(keypoint_scores, dim=-1)
        
        combined_weights = frame_weights * keypoint_weights
        combined_weights = combined_weights / (combined_weights.sum(dim=1, keepdim=True) + 1e-8)
        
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


class EnhancedLSTMAttentionModel(nn.Module):
    """
    ENHANCED: Multi-Stream LSTM Attention Model
    NOW WITH OPTIONAL GCN HAND ENHANCER
    """
    
    def __init__(self, config):
        super().__init__()
        
        self.config = config
        self.use_gcn = getattr(config.model, 'use_gcn_hand_enhancer', False)
        
        # Keypoint dimensions
        self.pose_dim = config.model.pose_dim
        self.face_dim = config.model.face_dim
        self.left_hand_dim = config.model.left_hand_dim
        self.right_hand_dim = config.model.right_hand_dim
        
        hidden_dim = config.model.lstm_hidden_size
        
        # ============ HAND STREAM ============
        if self.use_gcn:
            print("🔥 USING GCN HAND ENHANCER")
            
            # GCN for each hand
            self.gcn_left = GCNHandEnhancer(
                feature_dim=3,  # x, y, z
                hidden_dim=hidden_dim // 2,
                output_dim=hidden_dim // 2,
                num_gcn_layers=2,
                dropout=0.2
            )
            
            self.gcn_right = GCNHandEnhancer(
                feature_dim=3,
                hidden_dim=hidden_dim // 2,
                output_dim=hidden_dim // 2,
                num_gcn_layers=2,
                dropout=0.2
            )
            
            self.hand_combiner = nn.Linear(hidden_dim, hidden_dim)
            
        else:
            print("📌 USING STANDARD HAND ENHANCER")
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
        parts = self.split_keypoints(x)
        
        # ============ HAND STREAM ============
        if self.use_gcn:
            # Use GCN enhancer
            left_enhanced = self.gcn_left(parts['left_hand'])
            right_enhanced = self.gcn_right(parts['right_hand'])
        else:
            # Use standard enhancer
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
    """Factory function to create model based on configuration"""
    model_type = config.model.model_type.lower()
    
    if model_type == "lstm_attention":
        print("=" * 80)
        print("CREATING BASELINE LSTM ATTENTION MODEL")
        print("=" * 80)
        model = VSLLSTMAttentionModel(config)
        
    elif model_type == "enhanced_lstm_attention":
        print("=" * 80)
        print("CREATING ENHANCED MULTI-STREAM LSTM ATTENTION MODEL")
        if getattr(config.model, 'use_gcn_hand_enhancer', False):
            print("WITH GCN HAND ENHANCER 🔥")
        print("=" * 80)
        model = EnhancedLSTMAttentionModel(config)
        
    else:
        raise ValueError(
            f"Unknown model type: {model_type}\n"
            f"Available options: 'lstm_attention', 'enhanced_lstm_attention'"
        )
    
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
    
    batch_size = 4
    seq_len = 60
    keypoint_dim = 201
    
    x = torch.randn(batch_size, seq_len, keypoint_dim)
    mask = torch.ones(batch_size, seq_len)
    mask[0, 40:] = 0
    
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
    
    # Test enhanced without GCN
    print("\n>>> Testing ENHANCED model (no GCN)...")
    config.model.model_type = "enhanced_lstm_attention"
    config.model.use_gcn_hand_enhancer = False
    enhanced_model = create_model(config)
    
    output = enhanced_model(x, mask, return_features=True)
    print(f"Logits shape: {output['logits'].shape}")
    
    # Test enhanced WITH GCN
    print("\n>>> Testing ENHANCED model (WITH GCN) 🔥...")
    config.model.use_gcn_hand_enhancer = True
    enhanced_gcn_model = create_model(config)
    
    output = enhanced_gcn_model(x, mask, return_features=True)
    print(f"Logits shape: {output['logits'].shape}")
    print(f"Features shape: {output['features'].shape}")
    print(f"Stream weights: {output['stream_weights']}")
    
    print("\n" + "=" * 80)
    print("✅ ALL TESTS PASSED!")
    print("=" * 80)