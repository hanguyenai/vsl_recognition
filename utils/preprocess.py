"""
Preprocessing Pipeline for VSL Recognition
Extract keypoints from videos and save as .npz files
UPDATED: Generate multiple augmented samples per video
"""

import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import json
import logging
from typing import Dict, List
import multiprocessing as mp
from functools import partial

from .config import VSLConfig
from .dataset import MediaPipeExtractor
from .augmentation import KeypointAugmentation

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VSLPreprocessor:
    """Preprocess videos and extract keypoints with offline augmentation"""
    
    def __init__(self, config: VSLConfig, manifest_path: str,
                 num_augmented_samples: int = 100,
                 max_augs_per_sample: int = 3):
        """
        Args:
            config: VSL configuration
            manifest_path: Path to CSV manifest file
            num_augmented_samples: Number of augmented samples to generate per video
            max_augs_per_sample: Maximum augmentations to combine per sample
        """
        self.config = config
        self.manifest_path = manifest_path
        self.extractor = MediaPipeExtractor(config)
        self.augmentation = KeypointAugmentation(config)
        
        # Offline augmentation parameters
        self.num_augmented_samples = num_augmented_samples
        self.max_augs_per_sample = max_augs_per_sample
        
        # Output directory
        self.output_dir = Path(config.data.dataset_path)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load manifest
        self.manifest = pd.read_csv(manifest_path)
        logger.info(f"Loaded manifest with {len(self.manifest)} videos")
        logger.info(f"Will generate {num_augmented_samples} augmented samples per video")
        logger.info(f"Each sample will use up to {max_augs_per_sample} combined augmentations")
        
    def process_single_video_with_augmentation(self, row: pd.Series, save_dir: Path) -> Dict:
        """
        Process a single video and generate multiple augmented samples
        Similar to reference implementation's generate_augmented_samples
        
        Args:
            row: Row from manifest DataFrame
            save_dir: Directory to save augmented samples
        
        Returns:
            Dictionary with processing results
        """
        video_path = row['video_path']
        label = row['label']
        word = row['word']
        
        # Check if video exists
        if not os.path.exists(video_path):
            logger.warning(f"Video not found: {video_path}")
            return {'status': 'failed', 'reason': 'file_not_found', 'samples_created': 0}
        
        # Extract keypoints from original video
        original_sequence = self.extractor.process_video(
            video_path, 
            target_frames=self.config.model.sequence_length
        )
        
        if original_sequence is None:
            logger.warning(f"Failed to extract keypoints from: {video_path}")
            return {'status': 'failed', 'reason': 'extraction_failed', 'samples_created': 0}
        
        # Generate base filename
        video_name = Path(video_path).stem
        samples_created = 0
        
        # Save original sequence (sample 0) - WITHOUT augmentation
        output_file = save_dir / f"{video_name}_aug_{samples_created:04d}.npz"
        np.savez_compressed(
            output_file,
            sequence=original_sequence,
            label=label,
            word=word,
            video_path=video_path,
            is_augmented=False,
            augmentation_applied="none"
        )
        samples_created += 1
        
        # Generate augmented samples
        for aug_idx in range(self.num_augmented_samples):
            try:
                # Apply random combination of augmentations
                augmented_sequence = self.augmentation.apply_random_combination(
                    original_sequence.copy(),
                    max_augs_per_sample=self.max_augs_per_sample
                )
                
                # Check validity
                if augmented_sequence is None or len(augmented_sequence) == 0:
                    logger.warning(f"Invalid augmented sequence for {video_name}, aug {aug_idx}")
                    continue
                
                # Check for NaN or Inf
                if np.any(np.isnan(augmented_sequence)) or np.any(np.isinf(augmented_sequence)):
                    logger.warning(f"NaN/Inf detected in {video_name}, aug {aug_idx}")
                    continue
                
                # Save augmented sample
                output_file = save_dir / f"{video_name}_aug_{samples_created:04d}.npz"
                np.savez_compressed(
                    output_file,
                    sequence=augmented_sequence,
                    label=label,
                    word=word,
                    video_path=video_path,
                    is_augmented=True,
                    augmentation_index=aug_idx
                )
                samples_created += 1
                
            except Exception as e:
                logger.warning(f"Augmentation {aug_idx} failed for {video_name}: {str(e)}")
                continue
        
        return {
            'status': 'success',
            'samples_created': samples_created,
            'original_shape': original_sequence.shape,
            'video_name': video_name
        }
    
    def create_label_mapping(self) -> Dict:
        """Create mapping: word -> label_index (from manifest)"""
        
        words = self.manifest['word'].astype(str)
        labels = self.manifest['label'].astype(int)

        # tạo mapping từ word → label
        label_map = {word: int(label) for word, label in zip(words, labels)}

        # loại trùng nếu có nhiều video của 1 từ
        label_map = {word: label for word, label in sorted(label_map.items(), key=lambda x: x[1])}

        # Save label_map.json
        label_map_path = self.output_dir / 'label_map.json'
        with open(label_map_path, "w", encoding="utf-8") as f:
            json.dump(label_map, f, ensure_ascii=False, indent=2)

        logger.info(f"Created label mapping with {len(label_map)} classes")
        return label_map
    
    def process_all_videos(self, num_workers: int = 1):
        """
        Process all videos in manifest and generate augmented samples
        
        Args:
            num_workers: Number of parallel workers (default: 1 for safety)
        
        Returns:
            List of processing results
        """
        save_dir = self.output_dir / 'augmented'
        save_dir.mkdir(exist_ok=True)
        
        # Create label mapping first
        label_map = self.create_label_mapping()
        
        logger.info(f"\n{'='*80}")
        logger.info(f"Starting preprocessing with offline augmentation")
        logger.info(f"Processing {len(self.manifest)} videos...")
        logger.info(f"Output directory: {save_dir}")
        logger.info(f"{'='*80}\n")
        
        # Process videos
        results = []
        total_samples = 0
        
        for idx, row in tqdm(self.manifest.iterrows(), total=len(self.manifest), 
                            desc='Processing videos'):
            result = self.process_single_video_with_augmentation(row, save_dir)
            results.append(result)
            
            if result['status'] == 'success':
                total_samples += result['samples_created']
            
            # Log progress every 10 videos
            if (idx + 1) % 10 == 0:
                success_count = sum(1 for r in results if r['status'] == 'success')
                avg_samples = total_samples / max(success_count, 1)
                logger.info(f"Processed {idx+1}/{len(self.manifest)} | "
                          f"Success: {success_count} | "
                          f"Total samples: {total_samples} | "
                          f"Avg samples/video: {avg_samples:.1f}")
        
        # Final summary
        success_count = sum(1 for r in results if r['status'] == 'success')
        failed_count = len(results) - success_count
        
        logger.info(f"\n{'='*80}")
        logger.info(f"PREPROCESSING COMPLETED!")
        logger.info(f"{'='*80}")
        logger.info(f"Videos processed successfully: {success_count}/{len(results)}")
        logger.info(f"Videos failed: {failed_count}/{len(results)}")
        logger.info(f"Total augmented samples created: {total_samples}")
        logger.info(f"Average samples per video: {total_samples/max(success_count, 1):.1f}")
        logger.info(f"Expected samples per video: {self.num_augmented_samples + 1}")
        logger.info(f"Output directory: {save_dir}")
        
        # Estimate storage
        estimated_size_mb = (total_samples * 60 * 67 * 3 * 4) / (1024**2)
        logger.info(f"Estimated storage used: {estimated_size_mb:.1f} MB")
        logger.info(f"{'='*80}\n")
        
        # Save detailed processing report
        report = {
            'config': {
                'num_augmented_samples': self.num_augmented_samples,
                'max_augs_per_sample': self.max_augs_per_sample,
                'sequence_length': self.config.model.sequence_length,
                'num_landmarks': self.config.data.n_total_landmarks
            },
            'summary': {
                'total_videos': len(results),
                'successful_videos': success_count,
                'failed_videos': failed_count,
                'total_samples_created': total_samples,
                'average_samples_per_video': total_samples / max(success_count, 1)
            },
            'label_map': label_map,
            'details': results
        }
        
        report_path = self.output_dir / 'augmentation_report.json'
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Detailed report saved to: {report_path}")
        
        return results


def main():
    """Main preprocessing function with offline augmentation"""
    config = VSLConfig()
    
    # Path to manifest file
    manifest_path = 'data/v3/data_manifest.csv'
    
    # Configure offline augmentation parameters
    # Bạn có thể thay đổi các giá trị này:
    # - num_augmented_samples: Số lượng mẫu tăng cường cho mỗi video
    #   Reference code dùng 1000, nhưng nên bắt đầu với 50-100
    # - max_augs_per_sample: Số lượng augmentation tối đa kết hợp
    #   Reference code dùng 5, bạn có thể dùng 3
    
    num_augmented_samples = 1000  # Tạo 100 mẫu cho mỗi video
    max_augs_per_sample = 3      # Kết hợp tối đa 3 augmentations
    
    logger.info(f"Configuration:")
    logger.info(f"  - Augmented samples per video: {num_augmented_samples}")
    logger.info(f"  - Max augmentations per sample: {max_augs_per_sample}")
    logger.info(f"  - Manifest file: {manifest_path}")
    logger.info(f"  - Output path: {config.data.dataset_path}")
    
    # Create preprocessor with augmentation
    preprocessor = VSLPreprocessor(
        config, 
        manifest_path,
        num_augmented_samples=num_augmented_samples,
        max_augs_per_sample=max_augs_per_sample
    )
    
    # Process all videos and generate augmented samples
    results = preprocessor.process_all_videos()
    
    logger.info("\n" + "="*80)
    logger.info("DONE! Preprocessing with offline augmentation completed!")
    logger.info(f"Augmented keypoints saved to: {config.data.dataset_path}/augmented/")
    logger.info("="*80)


if __name__ == "__main__":
    main()
