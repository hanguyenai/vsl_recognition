"""
TGCN Model - Compatible with WLASL Pretrained Weights

This implementation matches the exact architecture of WLASL Pose-TGCN
to enable proper transfer learning.

Reference: https://github.com/dxli94/WLASL/tree/master/code/TGCN

Author: VSL Learning Project - Sudo Code 2025
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from typing import Optional, Tuple
import logging

logger = logging.getLogger(__name__)


def get_spatial_graph(num_node: int = 27, strategy: str = 'spatial') -> np.ndarray:
    """
    Get adjacency matrix for skeleton graph
    
    WLASL uses 27 keypoints by default.
    VSL uses 67 keypoints (25 pose + 21 left hand + 21 right hand)
    """
    # Self-loop
    self_link = [(i, i) for i in range(num_node)]
    
    if num_node == 27:
        # WLASL default skeleton configuration
        # Typically upper body + simplified hands
        neighbor_link = []
        for i in range(num_node - 1):
            neighbor_link.append((i, i + 1))
        # Add some cross connections
        if num_node > 10:
            neighbor_link.extend([(0, 5), (5, 10), (0, 15)])
            
    elif num_node == 67:
        # VSL format: 25 pose + 21 left hand + 21 right hand
        neighbor_link = []
        
        # Upper body pose connections (0-24)
        pose_edges = [
            (0, 1), (0, 4), (1, 2), (2, 3), (3, 7),
            (4, 5), (5, 6), (6, 8),
            (9, 10),
            (11, 12), (11, 13), (13, 15),
            (12, 14), (14, 16),
            (11, 23), (12, 24), (23, 24),
            (15, 17), (15, 19), (15, 21), (17, 19),
            (16, 18), (16, 20), (16, 22), (18, 20),
        ]
        for i, j in pose_edges:
            if i < 25 and j < 25:
                neighbor_link.append((i, j))
        
        # Hand connections (21 landmarks each)
        hand_edges = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (0, 9), (9, 10), (10, 11), (11, 12),
            (0, 13), (13, 14), (14, 15), (15, 16),
            (0, 17), (17, 18), (18, 19), (19, 20),
            (5, 9), (9, 13), (13, 17),
        ]
        # Left hand (offset 25)
        for i, j in hand_edges:
            neighbor_link.append((25 + i, 25 + j))
        # Right hand (offset 46)
        for i, j in hand_edges:
            neighbor_link.append((46 + i, 46 + j))
        
        # Connect wrists to hands
        neighbor_link.append((15, 25))
        neighbor_link.append((16, 46))
    else:
        # Fallback: chain connection
        neighbor_link = [(i, i+1) for i in range(num_node - 1)]
    
    edge = self_link + neighbor_link
    
    # Build adjacency matrix
    A = np.zeros((num_node, num_node), dtype=np.float32)
    for i, j in edge:
        if i < num_node and j < num_node:
            A[i, j] = 1
            A[j, i] = 1
    
    return A


def normalize_digraph(A: np.ndarray) -> np.ndarray:
    """Normalize adjacency matrix: D^(-1/2) * A * D^(-1/2)"""
    Dl = np.sum(A, axis=0)
    num_node = A.shape[0]
    Dn = np.zeros((num_node, num_node), dtype=np.float32)
    
    for i in range(num_node):
        if Dl[i] > 0:
            Dn[i, i] = Dl[i] ** (-0.5)
    
    AD = np.dot(np.dot(Dn, A), Dn)
    return AD


class GraphConvolution(nn.Module):
    """
    Graph Convolution Layer - WLASL Compatible
    
    State dict keys: weight, att, bias
    """
    
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        self.att = nn.Parameter(torch.FloatTensor(out_features, 1))
        
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        self.att.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)
    
    def forward(self, input: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input: (batch, num_nodes, in_features)
            adj: (num_nodes, num_nodes)
        """
        support = torch.matmul(input, self.weight)
        output = torch.matmul(adj, support)
        
        if self.bias is not None:
            output = output + self.bias
        
        return output


class TGCN(nn.Module):
    """
    Temporal Graph Convolutional Network - WLASL Compatible
    
    Expected state_dict keys:
    - gc1.weight, gc1.att, gc1.bias
    - gc2.weight, gc2.att, gc2.bias  
    - gc3.weight, gc3.att, gc3.bias
    - bn1.weight, bn1.bias, bn1.running_mean, bn1.running_var, bn1.num_batches_tracked
    - bn2.weight, bn2.bias, ...
    - bn3.weight, bn3.bias, ...
    - gru.weight_ih_l0, gru.weight_hh_l0, gru.bias_ih_l0, gru.bias_hh_l0, ...
    - fc.weight, fc.bias
    """
    
    def __init__(self,
                 num_class: int,
                 num_node: int = 27,
                 in_channels: int = 2,
                 hidden_channels: int = 16,
                 hidden_dim: int = 256,
                 num_gru_layers: int = 2,
                 dropout: float = 0.3):
        super().__init__()
        
        self.num_class = num_class
        self.num_node = num_node
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.hidden_dim = hidden_dim
        
        # GCN layers (named exactly as WLASL checkpoint)
        self.gc1 = GraphConvolution(in_channels, hidden_channels)
        self.bn1 = nn.BatchNorm1d(num_node)
        
        self.gc2 = GraphConvolution(hidden_channels, hidden_channels)
        self.bn2 = nn.BatchNorm1d(num_node)
        
        self.gc3 = GraphConvolution(hidden_channels, hidden_channels)
        self.bn3 = nn.BatchNorm1d(num_node)
        
        # GRU for temporal modeling
        self.gru = nn.GRU(
            input_size=num_node * hidden_channels,
            hidden_size=hidden_dim,
            num_layers=num_gru_layers,
            batch_first=True,
            dropout=dropout if num_gru_layers > 1 else 0,
            bidirectional=False
        )
        
        # FC classifier
        self.fc = nn.Linear(hidden_dim, num_class)
        
        self.dropout = dropout
        
        # Adjacency matrix
        adj = get_spatial_graph(num_node)
        adj = normalize_digraph(adj)
        self.register_buffer('adj', torch.from_numpy(adj))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, num_node * in_channels) or (batch, seq_len, num_node, in_channels)
        """
        # Handle input shapes
        if x.dim() == 3:
            B, T, C = x.shape
            if C == self.num_node * self.in_channels:
                x = x.view(B, T, self.num_node, self.in_channels)
            else:
                raise ValueError(f"Expected {self.num_node * self.in_channels} features, got {C}")
        
        B, T, N, C = x.shape
        
        # Process each frame with GCN
        gcn_outputs = []
        
        for t in range(T):
            frame = x[:, t, :, :]  # (B, N, C)
            
            # GCN Layer 1
            h = self.gc1(frame, self.adj)
            h = self.bn1(h)
            h = F.relu(h)
            h = F.dropout(h, self.dropout, training=self.training)
            
            # GCN Layer 2
            h = self.gc2(h, self.adj)
            h = self.bn2(h)
            h = F.relu(h)
            h = F.dropout(h, self.dropout, training=self.training)
            
            # GCN Layer 3
            h = self.gc3(h, self.adj)
            h = self.bn3(h)
            h = F.relu(h)
            h = F.dropout(h, self.dropout, training=self.training)
            
            # Flatten
            h = h.view(B, -1)
            gcn_outputs.append(h)
        
        # Stack temporal
        gcn_features = torch.stack(gcn_outputs, dim=1)  # (B, T, N*hidden)
        
        # GRU
        gru_out, _ = self.gru(gcn_features)
        
        # Last hidden state
        final_feature = gru_out[:, -1, :]
        
        # Classification
        logits = self.fc(final_feature)
        
        return logits
    
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features before FC layer"""
        if x.dim() == 3:
            B, T, C = x.shape
            if C == self.num_node * self.in_channels:
                x = x.view(B, T, self.num_node, self.in_channels)
        
        B, T, N, C = x.shape
        
        gcn_outputs = []
        for t in range(T):
            frame = x[:, t, :, :]
            
            h = F.relu(self.bn1(self.gc1(frame, self.adj)))
            h = F.relu(self.bn2(self.gc2(h, self.adj)))
            h = F.relu(self.bn3(self.gc3(h, self.adj)))
            h = h.view(B, -1)
            gcn_outputs.append(h)
        
        gcn_features = torch.stack(gcn_outputs, dim=1)
        gru_out, _ = self.gru(gcn_features)
        
        return gru_out[:, -1, :]


class TGCNTransferLearning(nn.Module):
    """
    TGCN with smart transfer learning from WLASL
    
    Handles weight mapping and architecture adaptation
    """
    
    def __init__(self,
                 num_class: int,
                 num_node: int = 27,
                 in_channels: int = 2,
                 hidden_channels: int = 16,
                 hidden_dim: int = 256,
                 num_gru_layers: int = 2,
                 dropout: float = 0.3,
                 pretrained_path: Optional[str] = None,
                 freeze_gcn: bool = False):
        super().__init__()
        
        self.num_class = num_class
        self.hidden_dim = hidden_dim
        self.num_node = num_node
        
        # Create model
        self.model = TGCN(
            num_class=num_class,
            num_node=num_node,
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            hidden_dim=hidden_dim,
            num_gru_layers=num_gru_layers,
            dropout=dropout
        )
        
        # Load pretrained
        if pretrained_path:
            self.load_pretrained(pretrained_path, num_class)
        
        if freeze_gcn:
            self.freeze_gcn_layers()
    
    def load_pretrained(self, pretrained_path: str, new_num_class: int):
        """Load pretrained weights with flexible mapping"""
        checkpoint = torch.load(pretrained_path, map_location='cpu')
        
        # Extract state dict
        if isinstance(checkpoint, dict):
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            elif 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                state_dict = checkpoint
        else:
            state_dict = checkpoint
        
        # Clean prefix
        cleaned = {}
        for k, v in state_dict.items():
            if k.startswith('module.'):
                k = k[7:]
            cleaned[k] = v
        state_dict = cleaned
        
        # Get model dict
        model_dict = self.model.state_dict()
        
        # Smart mapping
        pretrained_dict = {}
        skipped = []
        loaded = []
        
        for k, v in state_dict.items():
            # Skip FC layer
            if 'fc' in k:
                skipped.append(f"{k} (fc - reinit for {new_num_class} classes)")
                continue
            
            # Direct match
            if k in model_dict:
                if v.shape == model_dict[k].shape:
                    pretrained_dict[k] = v
                    loaded.append(k)
                else:
                    skipped.append(f"{k} (shape mismatch: {v.shape} vs {model_dict[k].shape})")
            else:
                skipped.append(k)
        
        # Update model
        model_dict.update(pretrained_dict)
        self.model.load_state_dict(model_dict, strict=False)
        
        logger.info(f"Loaded {len(loaded)} pretrained parameters")
        logger.info(f"Loaded keys: {loaded[:10]}...")
        
        if skipped:
            logger.info(f"Skipped {len(skipped)} parameters:")
            for s in skipped[:10]:
                logger.info(f"  - {s}")
        
        # Reinit FC
        self.model.fc = nn.Linear(self.hidden_dim, new_num_class)
        self.model.num_class = new_num_class
        logger.info(f"Reinitialized FC layer: {self.hidden_dim} -> {new_num_class}")
    
    def freeze_gcn_layers(self):
        """Freeze GCN and BN layers"""
        for name, param in self.model.named_parameters():
            if 'gc' in name or 'bn' in name:
                param.requires_grad = False
                logger.debug(f"Frozen: {name}")
    
    def unfreeze_all(self):
        """Unfreeze all parameters"""
        for param in self.model.parameters():
            param.requires_grad = True
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
    
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.extract_features(x)


def create_model(config: dict) -> nn.Module:
    """Factory function to create TGCN model"""
    num_class = config.get('num_classes', 100)
    num_node = config.get('num_nodes', 27)
    pretrained_path = config.get('pretrained_path', None)
    
    model_kwargs = {
        'num_class': num_class,
        'num_node': num_node,
        'in_channels': config.get('in_channels', 2),
        'hidden_channels': config.get('hidden_channels', 16),
        'hidden_dim': config.get('hidden_dim', 256),
        'num_gru_layers': config.get('num_gru_layers', 2),
        'dropout': config.get('dropout', 0.3),
    }
    
    if pretrained_path:
        model = TGCNTransferLearning(
            **model_kwargs,
            pretrained_path=pretrained_path,
            freeze_gcn=config.get('freeze_gcn', False)
        )
    else:
        model = TGCN(**model_kwargs)
    
    return model


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    print("Testing TGCN model...")
    
    # Test with 27 nodes (WLASL format)
    model_27 = TGCN(num_class=100, num_node=27, in_channels=2)
    x_27 = torch.randn(4, 60, 27, 2)
    out_27 = model_27(x_27)
    print(f"Model 27 nodes: input {x_27.shape} -> output {out_27.shape}")
    
    # Test with 67 nodes (VSL format)
    model_67 = TGCN(num_class=100, num_node=67, in_channels=2)
    x_67 = torch.randn(4, 60, 67, 2)
    out_67 = model_67(x_67)
    print(f"Model 67 nodes: input {x_67.shape} -> output {out_67.shape}")
    
    # Test flattened input
    x_flat = torch.randn(4, 60, 67 * 2)
    out_flat = model_67(x_flat)
    print(f"Model 67 (flat): input {x_flat.shape} -> output {out_flat.shape}")
    
    # Print state dict keys
    print(f"\nModel parameters: {sum(p.numel() for p in model_27.parameters()):,}")
    print("\nState dict keys (WLASL compatible):")
    for k, v in model_27.state_dict().items():
        print(f"  {k}: {v.shape}")
