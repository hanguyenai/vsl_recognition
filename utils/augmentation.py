"""
Keypoint Augmentation Module for VSL Recognition
Includes: Scale, Rotate, Translate, Time-stretch, Inter-hand distance, Noise
"""

import numpy as np
import torch
import torch.nn.functional as F
from typing import Optional, Tuple, List, Union
import random
import math

class KeypointAugmentation:
    """Advanced keypoint augmentation for sign language recognition"""
    
    def __init__(self, config):
        self.config = config
        self.n_total = config.data.n_total_landmarks
        self.n_pose = config.data.n_upper_body_pose
        self.n_hand = config.data.n_hand_landmarks
        
        # Pose landmark indices for IK
        self.POSE_LEFT_SHOULDER = 11
        self.POSE_RIGHT_SHOULDER = 12
        self.POSE_LEFT_ELBOW = 13
        self.POSE_RIGHT_ELBOW = 14
        self.POSE_LEFT_WRIST = 15
        self.POSE_RIGHT_WRIST = 16
        
    def __call__(self, keypoints: torch.Tensor, training: bool = True) -> torch.Tensor:
        """Apply augmentations to keypoint sequence
        
        Args:
            keypoints: Tensor of shape (seq_len, n_landmarks * 3)
            training: Whether to apply augmentations
        
        Returns:
            Augmented keypoints tensor
        """
        if not training:
            return keypoints
        
        # Convert to numpy for augmentation
        kp_np = keypoints.numpy() if isinstance(keypoints, torch.Tensor) else keypoints
        
        # Apply augmentations based on probability
        if random.random() < self.config.augmentation.scale_prob:
            kp_np = self.scale_keypoints(kp_np)
            
        if random.random() < self.config.augmentation.rotate_prob:
            kp_np = self.rotate_keypoints(kp_np)
            
        if random.random() < self.config.augmentation.translate_prob:
            kp_np = self.translate_keypoints(kp_np)
            
        if random.random() < self.config.augmentation.time_stretch_prob:
            kp_np = self.time_stretch_keypoints(kp_np)
            
        if random.random() < self.config.augmentation.inter_hand_distance_prob:
            kp_np = self.inter_hand_distance_augment(kp_np)
            
        if random.random() < self.config.augmentation.add_noise_prob:
            kp_np = self.add_noise(kp_np)
            
        if random.random() < self.config.augmentation.keypoint_dropout_prob:
            kp_np = self.keypoint_dropout(kp_np)
        
        # Normalize if configured
        if self.config.data.normalize_keypoints:
            kp_np = self.normalize_keypoints(kp_np)
        
        return torch.FloatTensor(kp_np)
    
    def scale_keypoints(self, keypoints: np.ndarray) -> np.ndarray:
        """Scale augmentation with center preservation"""
        scale_factor = random.uniform(*self.config.augmentation.scale_range)
        seq_len = keypoints.shape[0]
        
        for i in range(seq_len):
            frame = keypoints[i].reshape(self.n_total, 3)
            
            # Calculate center using valid keypoints
            valid_mask = np.any(frame[:, :2] != 0, axis=1)
            if not np.any(valid_mask):
                continue
                
            valid_points = frame[valid_mask, :2]
            center_x = np.median(valid_points[:, 0])
            center_y = np.median(valid_points[:, 1])
            
            # Apply scaling
            frame[valid_mask, 0] = (frame[valid_mask, 0] - center_x) * scale_factor + center_x
            frame[valid_mask, 1] = (frame[valid_mask, 1] - center_y) * scale_factor + center_y
            
            keypoints[i] = frame.flatten()
        
        return keypoints
    
    def rotate_keypoints(self, keypoints: np.ndarray) -> np.ndarray:
        """Rotation augmentation around center"""
        angle_deg = random.uniform(*self.config.augmentation.rotate_range)
        angle_rad = math.radians(angle_deg)
        cos_angle = math.cos(angle_rad)
        sin_angle = math.sin(angle_rad)
        
        seq_len = keypoints.shape[0]
        
        for i in range(seq_len):
            frame = keypoints[i].reshape(self.n_total, 3)
            
            # Calculate rotation center
            valid_mask = np.any(frame[:, :2] != 0, axis=1)
            if not np.any(valid_mask):
                continue
                
            valid_points = frame[valid_mask, :2]
            center_x = np.median(valid_points[:, 0])
            center_y = np.median(valid_points[:, 1])
            
            # Apply rotation
            x_trans = frame[valid_mask, 0] - center_x
            y_trans = frame[valid_mask, 1] - center_y
            
            frame[valid_mask, 0] = x_trans * cos_angle - y_trans * sin_angle + center_x
            frame[valid_mask, 1] = x_trans * sin_angle + y_trans * cos_angle + center_y
            
            keypoints[i] = frame.flatten()
        
        return keypoints
    
    def translate_keypoints(self, keypoints: np.ndarray) -> np.ndarray:
        """Translation augmentation"""
        dx = random.uniform(*self.config.augmentation.translate_x_range)
        dy = random.uniform(*self.config.augmentation.translate_y_range)
        
        seq_len = keypoints.shape[0]
        
        for i in range(seq_len):
            frame = keypoints[i].reshape(self.n_total, 3)
            valid_mask = np.any(frame != 0, axis=1)
            
            frame[valid_mask, 0] = np.clip(frame[valid_mask, 0] + dx, 0, 1)
            frame[valid_mask, 1] = np.clip(frame[valid_mask, 1] + dy, 0, 1)
            
            keypoints[i] = frame.flatten()
        
        return keypoints
    
    def time_stretch_keypoints(self, keypoints: np.ndarray) -> np.ndarray:
        """Time stretching augmentation using interpolation"""
        speed_factor = random.uniform(*self.config.augmentation.time_stretch_range)
        
        original_len = keypoints.shape[0]
        new_len = int(original_len / speed_factor)
        
        if new_len < 10:  # Minimum sequence length
            new_len = 10
        elif new_len > 120:  # Maximum sequence length
            new_len = 120
        
        # Use linear interpolation for time stretching
        original_indices = np.arange(original_len)
        new_indices = np.linspace(0, original_len - 1, new_len)
        
        # Interpolate each feature dimension
        stretched = np.zeros((new_len, keypoints.shape[1]))
        for j in range(keypoints.shape[1]):
            stretched[:, j] = np.interp(new_indices, original_indices, keypoints[:, j])
        
        # Resample back to original length
        if new_len != original_len:
            resampled = np.zeros((original_len, keypoints.shape[1]))
            resample_indices = np.linspace(0, new_len - 1, original_len)
            for j in range(keypoints.shape[1]):
                resampled[:, j] = np.interp(resample_indices, np.arange(new_len), stretched[:, j])
            return resampled
        
        return stretched
    
    def inter_hand_distance_augment(self, keypoints: np.ndarray) -> np.ndarray:
        """Augment inter-hand distance using IK"""
        dx_change = random.uniform(*self.config.augmentation.inter_hand_distance_range)
        dy_shift = random.uniform(-0.03, 0.03)
        
        seq_len = keypoints.shape[0]
        
        for i in range(seq_len):
            frame = keypoints[i].reshape(self.n_total, 3)
            
            # Get arm keypoints
            left_wrist = frame[self.POSE_LEFT_WRIST, :2].copy()
            right_wrist = frame[self.POSE_RIGHT_WRIST, :2].copy()
            
            if np.all(left_wrist != 0) and np.all(right_wrist != 0):
                # Calculate new positions
                mid_x = (left_wrist[0] + right_wrist[0]) / 2
                current_dist = abs(right_wrist[0] - left_wrist[0])
                new_dist = max(0.01, current_dist + dx_change)
                
                # Update wrist positions
                frame[self.POSE_LEFT_WRIST, 0] = mid_x - new_dist / 2
                frame[self.POSE_RIGHT_WRIST, 0] = mid_x + new_dist / 2
                frame[self.POSE_LEFT_WRIST, 1] += dy_shift
                frame[self.POSE_RIGHT_WRIST, 1] += dy_shift
                
                # Apply IK for elbow positions
                frame = self._apply_ik(frame)
            
            keypoints[i] = frame.flatten()
        
        return keypoints
    
    def _apply_ik(self, frame: np.ndarray) -> np.ndarray:
        """Apply inverse kinematics for natural arm poses"""
        # Simplified IK - maintain relative positions
        # In production, implement full IK solver
        return frame
    
    def add_noise(self, keypoints: np.ndarray) -> np.ndarray:
        """Add Gaussian noise to keypoints"""
        noise = np.random.normal(0, self.config.augmentation.noise_std, keypoints.shape)
        
        # Only add noise to valid keypoints
        for i in range(keypoints.shape[0]):
            frame = keypoints[i].reshape(self.n_total, 3)
            valid_mask = np.any(frame != 0, axis=1)
            frame_noise = noise[i].reshape(self.n_total, 3)
            frame[valid_mask] += frame_noise[valid_mask]
            keypoints[i] = frame.flatten()
        
        return np.clip(keypoints, 0, 1)
    
    def keypoint_dropout(self, keypoints: np.ndarray) -> np.ndarray:
        """Randomly drop keypoints to improve robustness"""
        dropout_mask = np.random.random(keypoints.shape) > self.config.augmentation.keypoint_dropout_rate
        
        # Don't drop critical pose landmarks
        critical_landmarks = [11, 12, 13, 14, 15, 16]  # Shoulders, elbows, wrists
        for i in range(keypoints.shape[0]):
            frame = keypoints[i].reshape(self.n_total, 3)
            mask = dropout_mask[i].reshape(self.n_total, 3)
            
            # Keep critical landmarks
            for idx in critical_landmarks:
                if idx < self.n_total:
                    mask[idx] = True
            
            frame = frame * mask
            keypoints[i] = frame.flatten()
        
        return keypoints
    
    def normalize_keypoints(self, keypoints: np.ndarray) -> np.ndarray:
        """Normalize keypoints to [0, 1] range"""
        for i in range(keypoints.shape[0]):
            frame = keypoints[i].reshape(self.n_total, 3)
            
            # Find valid keypoints
            valid_mask = np.any(frame[:, :2] != 0, axis=1)
            if not np.any(valid_mask):
                continue
            
            # Normalize X and Y coordinates
            valid_x = frame[valid_mask, 0]
            valid_y = frame[valid_mask, 1]
            
            min_x, max_x = valid_x.min(), valid_x.max()
            min_y, max_y = valid_y.min(), valid_y.max()
            
            if max_x - min_x > 1e-6:
                frame[valid_mask, 0] = (valid_x - min_x) / (max_x - min_x)
            if max_y - min_y > 1e-6:
                frame[valid_mask, 1] = (valid_y - min_y) / (max_y - min_y)
            
            keypoints[i] = frame.flatten()
        
        return keypoints
    
    def apply_random_combination(self, keypoints: np.ndarray, 
                             max_augs_per_sample: int = 3) -> np.ndarray:
        """
        Apply a random combination of augmentation techniques
        Similar to reference implementation's offline augmentation strategy
        
        Args:
            keypoints: Original keypoint sequence (seq_len, n_features)
            max_augs_per_sample: Maximum number of augmentations to combine (1-6)
        
        Returns:
            Augmented keypoint sequence
        """
        # Define all available augmentation methods
        aug_methods = [
            ('scale', self.scale_keypoints),
            ('rotate', self.rotate_keypoints),
            ('translate', self.translate_keypoints),
            ('time_stretch', self.time_stretch_keypoints),
            ('inter_hand_distance', self.inter_hand_distance_augment),
            ('noise', self.add_noise),
            ('dropout', self.keypoint_dropout)
        ]
        
        # Randomly select number of augmentations to apply (1 to max_augs_per_sample)
        num_augs = random.randint(1, min(max_augs_per_sample, len(aug_methods)))
        
        # Randomly select which augmentations to apply (without replacement)
        selected_augs = random.sample(aug_methods, num_augs)
        
        # Apply augmentations sequentially
        augmented_kp = keypoints.copy()
        applied_aug_names = []
        
        for aug_name, aug_func in selected_augs:
            try:
                augmented_kp = aug_func(augmented_kp)
                applied_aug_names.append(aug_name)
            except Exception as e:
                logger.warning(f"Failed to apply {aug_name}: {str(e)}")
                continue
        
        # Final normalization if configured
        if self.config.data.normalize_keypoints:
            augmented_kp = self.normalize_keypoints(augmented_kp)
        
        # Validate output
        if np.any(np.isnan(augmented_kp)) or np.any(np.isinf(augmented_kp)):
            logger.warning(f"Invalid values after augmentation: {applied_aug_names}")
            return None
        
        return augmented_kp


class MixupAugmentation:
    """Mixup augmentation for sequence data"""
    
    def __init__(self, alpha: float = 0.2):
        self.alpha = alpha
    
    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply mixup augmentation
        
        Args:
            x: Input sequences (batch_size, seq_len, features)
            y: Labels (batch_size,)
        
        Returns:
            Mixed sequences and labels
        """
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1
        
        batch_size = x.size(0)
        index = torch.randperm(batch_size).to(x.device)
        
        mixed_x = lam * x + (1 - lam) * x[index]
        y_a, y_b = y, y[index]
        
        return mixed_x, y_a, y_b, lam