"""
Vietnamese Sign Language Recognition - Complete Configuration
Project VSL Learning - Sudo Code 2025

UPDATED: Support for Enhanced Multi-Stream LSTM Attention Model
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

@dataclass
class ModelConfig:
    """Model architecture configuration"""
    
    # ========== BASIC SETTINGS ==========
    # Input dimensions
    sequence_length: int = 60
    keypoint_dim: int = 201  # Total keypoints dimension
    num_classes: int = 224  # Number of sign language classes
    
    # Model selection
    model_type: str = "enhanced_lstm_attention"  
    # Options: 
    #   - "lstm_attention" (baseline)
    #   - "enhanced_lstm_attention" (recommended for hand-focused signs)
    
    # ========== KEYPOINT SPLIT DIMENSIONS ==========
    # For Enhanced Model - must sum to keypoint_dim
    pose_dim: int = 99        # Pose keypoints: 33 landmarks × 3 coords
    face_dim: int = 18        # Face keypoints: 6 landmarks × 3 coords (simplified)
    left_hand_dim: int = 42   # Left hand: 14 landmarks × 3 coords
    right_hand_dim: int = 42  # Right hand: 14 landmarks × 3 coords
    # Total: 99 + 18 + 42 + 42 = 201 ✓
    
    # ========== LSTM SETTINGS ==========
    lstm_hidden_size: int = 512
    lstm_num_layers: int = 3
    lstm_bidirectional: bool = True
    dropout: float = 0.3
    
    # ========== ENHANCED MODEL SETTINGS ==========
    # Temporal Pyramid
    use_temporal_pyramid: bool = True
    num_temporal_scales: int = 3  # Number of temporal scales (1×, 2×, 4×)
    
    # Hand Enhancement
    use_hand_enhancement: bool = True
    hand_attention_boost: float = 1.5  # Boost hand stream importance
    
    # Hierarchical Attention
    use_hierarchical_attention: bool = True
    
    # Stream Fusion
    adaptive_fusion: bool = True  # Learnable fusion weights
    
    # ========== FEATURE DIMENSIONS ==========
    feature_dim: int = 512  # Dimension for contrastive learning embeddings
    attention_heads: int = 8  # For attention mechanisms


@dataclass
class TrainingConfig:
    """Training configuration"""
    
    # ========== BASIC TRAINING ==========
    batch_size: int = 8
    learning_rate: float = 1e-4  # Lower for enhanced model
    num_epochs: int = 200
    early_stopping_patience: int = 50
    gradient_clip_val: float = 1.0
    
    # ========== LEARNING RATE SCHEDULE ==========
    scheduler_type: str = "cosine"  # Options: "cosine", "step", "reduce_on_plateau"
    warmup_epochs: int = 8
    
    # ========== DATA SPLIT ==========
    val_split: float = 0.3
    test_split: float = 0.0
    
    # ========== OPTIMIZATION ==========
    optimizer: str = "adamw"  # Options: "adam", "adamw", "sgd"
    weight_decay: float = 0.01
    
    # ========== MIXED PRECISION ==========
    use_amp: bool = True  # Automatic Mixed Precision for faster training


@dataclass
class ContrastiveLearningConfig:
    """
    Configuration for Contrastive Learning
    Helps distinguish similar sign language gestures
    """
    
    # Enable/disable contrastive learning
    use_contrastive: bool = True
    
    # Loss weights
    ce_weight: float = 1.0           # CrossEntropy loss weight
    contrastive_weight: float = 0.5  # Contrastive loss weight
    # Recommendations:
    #   - 0.3: Light contrastive regularization
    #   - 0.5: Balanced (default)
    #   - 0.7-1.0: Strong contrastive focus (for very similar signs)
    
    # Temperature parameter
    temperature: float = 0.07  # Temperature for contrastive loss
    # Recommendations:
    #   - 0.05: Stricter contrasts (push similar classes apart more)
    #   - 0.07: Balanced (default)
    #   - 0.10: Softer contrasts (more lenient)


@dataclass
class AugmentationConfig:
    """Data augmentation configuration"""
    
    # ========== SPATIAL AUGMENTATIONS ==========
    scale_prob: float = 0.5
    scale_range: Tuple[float, float] = (0.7, 1.26)
    
    rotate_prob: float = 0.5
    rotate_range: Tuple[float, float] = (-15.0, 15.0)
    
    translate_prob: float = 0.3
    translate_x_range: Tuple[float, float] = (-0.05, 0.05)
    translate_y_range: Tuple[float, float] = (-0.05, 0.05)
    
    # ========== TEMPORAL AUGMENTATIONS ==========
    time_stretch_prob: float = 0.4
    time_stretch_range: Tuple[float, float] = (0.8, 1.2)
    
    # ========== SIGN-SPECIFIC AUGMENTATIONS ==========
    inter_hand_distance_prob: float = 0.3
    inter_hand_distance_range: Tuple[float, float] = (-0.1, 0.1)
    
    # ========== NOISE AUGMENTATIONS ==========
    add_noise_prob: float = 0.2
    noise_std: float = 0.01
    
    # ========== KEYPOINT DROPOUT ==========
    keypoint_dropout_prob: float = 0.1
    keypoint_dropout_rate: float = 0.1


@dataclass
class DataConfig:
    """Data configuration"""
    
    # ========== PATHS ==========
    manifest_path: str = "data/v3/data_manifest.csv"
    data_path: str = "data/v3/augmented"
    dataset_path: str = "data/v3"
    log_path: str = "data/v3/logs"
    checkpoint_path: str = "checkpoints/v7_enhanced"  # New checkpoint dir
    
    # ========== MEDIAPIPE SETTINGS ==========
    mp_detection_confidence: float = 0.5
    mp_tracking_confidence: float = 0.5
    mp_model_complexity: int = 2
    
    # ========== KEYPOINTS ==========
    n_upper_body_pose: int = 25
    n_hand_landmarks: int = 21
    n_total_landmarks: int = 67
    
    # ========== PREPROCESSING ==========
    normalize_keypoints: bool = True
    use_relative_coordinates: bool = True


@dataclass
class FeedbackConfig:
    """Error feedback configuration for VSL learning"""
    
    error_types: List[str] = field(default_factory=lambda: [
        "Handshape",      # Hình dạng bàn tay
        "Orientation",    # Hướng bàn tay
        "Location",       # Vị trí trong không gian
        "Movement",       # Chuyển động
        "Facial_NMS"      # Biểu cảm mặt/Non-manual signals
    ])
    
    # Thresholds for error detection
    handshape_threshold: float = 0.85
    orientation_threshold: float = 0.80
    location_threshold: float = 0.75
    movement_threshold: float = 0.70
    facial_threshold: float = 0.65


@dataclass
class VisualizationConfig:
    """Configuration for attention visualization"""
    
    # Enable/disable visualization during testing
    enable_visualization: bool = True
    
    # Save directory for visualizations
    vis_save_dir: str = "visualizations"
    
    # Visualization settings
    save_attention_plots: bool = True
    save_stream_weights: bool = True
    save_heatmaps: bool = True
    
    # Plot settings
    dpi: int = 300
    figsize: Tuple[int, int] = (15, 10)


@dataclass
class VSLConfig:
    """
    Main configuration container for Vietnamese Sign Language Recognition
    
    Usage:
        config = VSLConfig()
        
        # For baseline model
        config.model.model_type = "lstm_attention"
        
        # For enhanced model (recommended)
        config.model.model_type = "enhanced_lstm_attention"
        
        # Adjust hyperparameters
        config.training.learning_rate = 5e-5
        config.training.batch_size = 16
        
        # Enable/disable contrastive learning
        config.contrastive.use_contrastive = True
        config.contrastive.contrastive_weight = 0.5
    """
    
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    contrastive: ContrastiveLearningConfig = field(default_factory=ContrastiveLearningConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    data: DataConfig = field(default_factory=DataConfig)
    feedback: FeedbackConfig = field(default_factory=FeedbackConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    
    # ========== SYSTEM SETTINGS ==========
    device: str = "cuda"  # Will be set automatically in __post_init__
    num_workers: int = 4
    seed: int = 42
    
    # ========== INFERENCE SETTINGS ==========
    inference_batch_size: int = 1
    real_time_threshold: float = 1.0  # seconds
    
    def __post_init__(self):
        """Setup paths and device"""
        import torch
        
        # Set device
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Create necessary directories
        for path in [
            self.data.data_path, 
            self.data.log_path, 
            self.data.checkpoint_path,
            self.visualization.vis_save_dir
        ]:
            Path(path).mkdir(parents=True, exist_ok=True)
        
        # Validate keypoint dimensions for enhanced model
        if self.model.model_type == "enhanced_lstm_attention":
            total_dim = (
                self.model.pose_dim + 
                self.model.face_dim + 
                self.model.left_hand_dim + 
                self.model.right_hand_dim
            )
            
            if total_dim != self.model.keypoint_dim:
                print("=" * 80)
                print("⚠️  WARNING: Keypoint dimension mismatch!")
                print("=" * 80)
                print(f"Expected total: {self.model.keypoint_dim}")
                print(f"Actual total: {total_dim}")
                print(f"  Pose: {self.model.pose_dim}")
                print(f"  Face: {self.model.face_dim}")
                print(f"  Left Hand: {self.model.left_hand_dim}")
                print(f"  Right Hand: {self.model.right_hand_dim}")
                print("\nPlease adjust dimensions in ModelConfig!")
                print("=" * 80)
    
    def print_config(self):
        """Print configuration summary"""
        print("\n" + "=" * 80)
        print("VSL RECOGNITION - CONFIGURATION SUMMARY")
        print("=" * 80)
        
        print("\n📋 MODEL SETTINGS:")
        print(f"  Type: {self.model.model_type}")
        print(f"  Keypoint Dim: {self.model.keypoint_dim}")
        print(f"  Sequence Length: {self.model.sequence_length}")
        print(f"  Num Classes: {self.model.num_classes}")
        
        if self.model.model_type == "enhanced_lstm_attention":
            print("\n  Enhanced Model Settings:")
            print(f"    Pose Dim: {self.model.pose_dim}")
            print(f"    Face Dim: {self.model.face_dim}")
            print(f"    Left Hand Dim: {self.model.left_hand_dim}")
            print(f"    Right Hand Dim: {self.model.right_hand_dim}")
            print(f"    Temporal Scales: {self.model.num_temporal_scales}")
            print(f"    Hand Enhancement: {self.model.use_hand_enhancement}")
            print(f"    Hierarchical Attention: {self.model.use_hierarchical_attention}")
        
        print("\n🎓 TRAINING SETTINGS:")
        print(f"  Batch Size: {self.training.batch_size}")
        print(f"  Learning Rate: {self.training.learning_rate}")
        print(f"  Num Epochs: {self.training.num_epochs}")
        print(f"  Optimizer: {self.training.optimizer}")
        print(f"  Scheduler: {self.training.scheduler_type}")
        print(f"  Mixed Precision: {self.training.use_amp}")
        
        print("\n🔗 CONTRASTIVE LEARNING:")
        print(f"  Enabled: {self.contrastive.use_contrastive}")
        if self.contrastive.use_contrastive:
            print(f"  CE Weight: {self.contrastive.ce_weight}")
            print(f"  Contrastive Weight: {self.contrastive.contrastive_weight}")
            print(f"  Temperature: {self.contrastive.temperature}")
        
        print("\n💾 DATA:")
        print(f"  Manifest: {self.data.manifest_path}")
        print(f"  Checkpoint Dir: {self.data.checkpoint_path}")
        print(f"  Log Dir: {self.data.log_path}")
        
        print("\n💻 SYSTEM:")
        print(f"  Device: {self.device}")
        print(f"  Num Workers: {self.num_workers}")
        print(f"  Seed: {self.seed}")
        
        print("\n" + "=" * 80)


# ============================================================================
# PRESET CONFIGURATIONS
# ============================================================================

def get_baseline_config() -> VSLConfig:
    """Get configuration for baseline LSTM Attention model"""
    config = VSLConfig()
    config.model.model_type = "lstm_attention"
    config.training.learning_rate = 1e-3
    config.contrastive.use_contrastive = False
    return config


def get_enhanced_config() -> VSLConfig:
    """Get configuration for enhanced multi-stream model (recommended)"""
    config = VSLConfig()
    config.model.model_type = "enhanced_lstm_attention"
    config.training.learning_rate = 1e-4  # Lower LR for enhanced model
    config.contrastive.use_contrastive = True
    config.contrastive.contrastive_weight = 0.5
    return config


def get_lightweight_config() -> VSLConfig:
    """Get configuration for lightweight model (faster inference)"""
    config = VSLConfig()
    config.model.model_type = "enhanced_lstm_attention"
    config.model.lstm_hidden_size = 256  # Reduced from 512
    config.model.num_temporal_scales = 2  # Reduced from 3
    config.training.learning_rate = 1e-4
    config.training.batch_size = 16  # Larger batch size possible
    return config


def get_high_accuracy_config() -> VSLConfig:
    """Get configuration optimized for maximum accuracy"""
    config = VSLConfig()
    config.model.model_type = "enhanced_lstm_attention"
    config.model.lstm_hidden_size = 512
    config.model.num_temporal_scales = 3
    config.training.learning_rate = 5e-5  # Even lower LR
    config.training.batch_size = 4  # Smaller batch for stability
    config.contrastive.use_contrastive = True
    config.contrastive.contrastive_weight = 0.7  # Higher contrastive weight
    config.training.early_stopping_patience = 70  # More patience
    return config


# ============================================================================
# TESTING
# ============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("TESTING CONFIGURATION")
    print("=" * 80)
    
    # Test default config
    print("\n>>> Default Config (Enhanced Model)")
    config = VSLConfig()
    config.print_config()
    
    # Test presets
    print("\n>>> Baseline Config")
    baseline = get_baseline_config()
    print(f"Model Type: {baseline.model.model_type}")
    print(f"Learning Rate: {baseline.training.learning_rate}")
    print(f"Contrastive: {baseline.contrastive.use_contrastive}")
    
    print("\n>>> High Accuracy Config")
    high_acc = get_high_accuracy_config()
    print(f"Model Type: {high_acc.model.model_type}")
    print(f"Learning Rate: {high_acc.training.learning_rate}")
    print(f"Contrastive Weight: {high_acc.contrastive.contrastive_weight}")
    
    print("\n" + "=" * 80)
    print("✅ CONFIGURATION TEST PASSED!")
    print("=" * 80)