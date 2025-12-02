"""
Dataset and DataLoader for Vietnamese Sign Language Recognition
Handles data loading, preprocessing, and batch creation
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import cv2
import mediapipe as mp
import os
import json
import glob
from pathlib import Path
from typing import Optional, Tuple, List, Dict
from scipy.interpolate import interp1d
from tqdm import tqdm
import logging

from .config import VSLConfig
from .augmentation import KeypointAugmentation

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MediaPipeExtractor:
    """Extract keypoints using MediaPipe"""
    
    def __init__(self, config: VSLConfig):
        self.config = config
        self.mp_holistic = mp.solutions.holistic
        self.holistic = self.mp_holistic.Holistic(
            min_detection_confidence=config.data.mp_detection_confidence,
            min_tracking_confidence=config.data.mp_tracking_confidence,
            model_complexity=2
        )
        
    def extract_keypoints(self, image: np.ndarray) -> np.ndarray:
        """Extract keypoints from a single frame"""
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False
        
        # Process with MediaPipe
        results = self.holistic.process(image_rgb)
        
        # Initialize keypoints array
        pose_kps = np.zeros((self.config.data.n_upper_body_pose, 3))
        left_hand_kps = np.zeros((self.config.data.n_hand_landmarks, 3))
        right_hand_kps = np.zeros((self.config.data.n_hand_landmarks, 3))
        
        # Extract pose landmarks
        if results and results.pose_landmarks:
            for i in range(min(self.config.data.n_upper_body_pose, 
                             len(results.pose_landmarks.landmark))):
                lm = results.pose_landmarks.landmark[i]
                pose_kps[i] = [lm.x, lm.y, lm.z]
        
        # Extract hand landmarks
        if results and results.left_hand_landmarks:
            for i, lm in enumerate(results.left_hand_landmarks.landmark):
                left_hand_kps[i] = [lm.x, lm.y, lm.z]
                
        if results and results.right_hand_landmarks:
            for i, lm in enumerate(results.right_hand_landmarks.landmark):
                right_hand_kps[i] = [lm.x, lm.y, lm.z]
        
        # Concatenate all keypoints
        keypoints = np.concatenate([pose_kps, left_hand_kps, right_hand_kps])
        
        return keypoints.flatten()
    
    def process_video(self, video_path: str, target_frames: int = 60) -> Optional[np.ndarray]:
        """Process entire video and extract keypoint sequence"""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"Cannot open video: {video_path}")
            return None
        
        frames_keypoints = []
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Sample frames evenly
        sample_indices = np.linspace(0, total_frames - 1, min(100, total_frames)).astype(int)
        
        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_idx in sample_indices:
                keypoints = self.extract_keypoints(frame)
                frames_keypoints.append(keypoints)
            
            frame_idx += 1
        
        cap.release()
        
        if len(frames_keypoints) < 10:  # Minimum sequence length
            logger.warning(f"Too few frames extracted from {video_path}")
            return None
        
        # Interpolate to target length
        sequence = self._interpolate_sequence(frames_keypoints, target_frames)
        
        return sequence
    
    def _interpolate_sequence(self, keypoints_list: List[np.ndarray], 
                            target_len: int) -> np.ndarray:
        """Interpolate keypoint sequence to target length"""
        if len(keypoints_list) == target_len:
            return np.array(keypoints_list)
        
        original_times = np.linspace(0, 1, len(keypoints_list))
        target_times = np.linspace(0, 1, target_len)
        
        num_features = keypoints_list[0].shape[0]
        interpolated = np.zeros((target_len, num_features))
        
        for feature_idx in range(num_features):
            feature_values = [kp[feature_idx] for kp in keypoints_list]
            
            # Use cubic interpolation for smooth transitions
            if len(keypoints_list) > 3:
                interpolator = interp1d(original_times, feature_values, 
                                      kind='cubic', bounds_error=False, 
                                      fill_value="extrapolate")
            else:
                interpolator = interp1d(original_times, feature_values, 
                                      kind='linear', bounds_error=False, 
                                      fill_value="extrapolate")
            
            interpolated[:, feature_idx] = interpolator(target_times)
        
        return interpolated


class VSLDataset(Dataset):
    """PyTorch Dataset for Vietnamese Sign Language"""
    
    def __init__(self, 
                 data_files: List[str],
                 config: VSLConfig,
                 transform: Optional[KeypointAugmentation] = None,
                 training: bool = True):
        """
        Args:
            data_files: List of .npz file paths
            config: VSL configuration
            transform: Augmentation pipeline
            training: Whether this is for training
        """
        self.data_files = data_files
        self.config = config
        self.transform = transform
        self.training = training
        
        # Load label mapping
        label_map_path = os.path.join(config.data.log_path, 'label_map.json')
        with open(label_map_path, 'r', encoding='utf-8') as f:
            self.label_map = json.load(f)
        
        # Create reverse mapping for label to word
        self.idx_to_word = {v: k for k, v in self.label_map.items()}
        
        logger.info(f"Loaded dataset with {len(data_files)} samples, "
                   f"{len(self.label_map)} classes")
    
    def __len__(self) -> int:
        return len(self.data_files)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, Dict]:
        """Get a single sample
        
        Returns:
            keypoints: Tensor of shape (seq_len, keypoint_dim)
            label: Integer label
            metadata: Dictionary with additional information
        """
        # Load data from npz file
        data = np.load(self.data_files[idx])
        sequence = data['sequence'].astype(np.float32)
        label = int(data['label'])
        
        # Convert to tensor
        keypoints = torch.FloatTensor(sequence)
        
        # Apply augmentation if in training mode
        if self.transform and self.training:
            keypoints = self.transform(keypoints, training=True)
        
        # Create metadata
        metadata = {
            'file_path': self.data_files[idx],
            'word': self.idx_to_word.get(label, 'unknown'),
            'original_shape': sequence.shape
        }
        
        return keypoints, label, metadata
    
    @staticmethod
    def collate_fn(batch: List[Tuple]) -> Tuple[torch.Tensor, torch.Tensor, List[Dict]]:
        """Custom collate function for batching
        
        Handles variable length sequences and pads them
        """
        keypoints_list, labels, metadata_list = zip(*batch)
        
        # Find max sequence length in batch
        max_len = max(kp.size(0) for kp in keypoints_list)
        
        # Pad sequences to max length
        padded_keypoints = []
        attention_masks = []
        
        for kp in keypoints_list:
            seq_len = kp.size(0)
            if seq_len < max_len:
                # Pad with zeros
                padding = torch.zeros(max_len - seq_len, kp.size(1))
                padded_kp = torch.cat([kp, padding], dim=0)
                # Create attention mask (1 for real, 0 for padded)
                mask = torch.cat([torch.ones(seq_len), torch.zeros(max_len - seq_len)])
            else:
                padded_kp = kp[:max_len]
                mask = torch.ones(max_len)
            
            padded_keypoints.append(padded_kp)
            attention_masks.append(mask)
        
        # Stack into batch tensors
        batch_keypoints = torch.stack(padded_keypoints)  # (batch, seq_len, features)
        batch_labels = torch.LongTensor(labels)  # (batch,)
        batch_masks = torch.stack(attention_masks)  # (batch, seq_len)
        
        # Add masks to metadata
        for meta, mask in zip(metadata_list, attention_masks):
            meta['attention_mask'] = mask
        
        return batch_keypoints, batch_labels, metadata_list


class VSLDataModule:
    """Data module to handle all data operations"""
    
    def __init__(self, config: VSLConfig):
        self.config = config
        self.augmentation = KeypointAugmentation(config)
        
        # Find all data files
        file_pattern = os.path.join(config.data.data_path, '**', '*.npz')
        all_files = glob.glob(file_pattern, recursive=True)
        
        if len(all_files) == 0:
            raise ValueError(f"No data files found in {config.data.data_path}")
        
        # Split data
        self._split_data(all_files)
        
        logger.info(f"Data splits - Train: {len(self.train_files)}, "
                   f"Val: {len(self.val_files)}, Test: {len(self.test_files)}")
    
    def _split_data(self, all_files: List[str]):
        """Split data into train, validation, and test sets"""
        from sklearn.model_selection import train_test_split
        
        # Extract labels for stratified split
        labels = []
        for file_path in all_files:
            data = np.load(file_path)
            labels.append(int(data['label']))
        
        if self.config.training.test_split > 0.0:
            train_val_files, test_files, train_val_labels, test_labels = train_test_split(
                all_files, labels,
                test_size=self.config.training.test_split,
                stratify=labels,
                random_state=self.config.seed
            )
        
            # Second split: train vs val
            val_size = self.config.training.val_split / (1 - self.config.training.test_split)
            train_files, val_files = train_test_split(
                train_val_files,
                test_size=val_size,
                stratify=train_val_labels,
                random_state=self.config.seed
            )
        else:
            train_files, val_files = train_test_split(
                all_files,
                test_size=self.config.training.val_split,
                stratify=labels,
                random_state=self.config.seed
            )
            test_files = []
        
        self.train_files = train_files
        self.val_files = val_files
        self.test_files = test_files
    
    def train_dataloader(self) -> DataLoader:
        """Create training dataloader"""
        dataset = VSLDataset(
            self.train_files,
            self.config,
            transform=self.augmentation,
            training=True
        )
        
        return DataLoader(
            dataset,
            batch_size=self.config.training.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
            collate_fn=VSLDataset.collate_fn,
            pin_memory=True,
            drop_last=True
        )
    
    def val_dataloader(self) -> DataLoader:
        """Create validation dataloader"""
        dataset = VSLDataset(
            self.val_files,
            self.config,
            transform=None,
            training=False
        )
        
        return DataLoader(
            dataset,
            batch_size=self.config.training.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            collate_fn=VSLDataset.collate_fn,
            pin_memory=True
        )
    
    def test_dataloader(self) -> DataLoader:
        """Create test dataloader"""
        dataset = VSLDataset(
            self.test_files,
            self.config,
            transform=None,
            training=False
        )
        
        return DataLoader(
            dataset,
            batch_size=self.config.training.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            collate_fn=VSLDataset.collate_fn,
            pin_memory=True
        )


if __name__ == "__main__":
    # Test the dataset
    config = VSLConfig()
    data_module = VSLDataModule(config)
    
    # Test loading a batch
    train_loader = data_module.train_dataloader()
    for batch_idx, (keypoints, labels, metadata) in enumerate(train_loader):
        print(f"Batch {batch_idx}: keypoints shape: {keypoints.shape}, "
              f"labels shape: {labels.shape}")
        print(f"Labels: {labels}")
        if batch_idx >= 2:
            break