"""
Preprocessing Pipeline for VSL Recognition
Extract keypoints from videos and save as .npz files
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

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VSLPreprocessor:
    """Preprocess videos and extract keypoints"""
    
    def __init__(self, config: VSLConfig, manifest_path: str):
        self.config = config
        self.manifest_path = manifest_path
        self.extractor = MediaPipeExtractor(config)
        
        # Output directory
        self.output_dir = Path(config.data.dataset_path)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load manifest
        self.manifest = pd.read_csv(manifest_path)
        logger.info(f"Loaded manifest with {len(self.manifest)} videos")
        
    def process_single_video(self, row: pd.Series, save_dir: Path) -> Dict:
        """Process a single video and save keypoints"""
        video_path = row['video_path']
        label = row['label']
        word = row['word']
        
        # Check if video exists
        if not os.path.exists(video_path):
            logger.warning(f"Video not found: {video_path}")
            return {'status': 'failed', 'reason': 'file_not_found'}
        
        # Extract keypoints
        sequence = self.extractor.process_video(
            video_path, 
            target_frames=self.config.model.sequence_length
        )
        
        if sequence is None:
            return {'status': 'failed', 'reason': 'extraction_failed'}
        
        # Generate output filename
        video_name = Path(video_path).stem
        output_file = save_dir / f"{video_name}.npz"
        
        # Save as npz
        np.savez_compressed(
            output_file,
            sequence=sequence,
            label=label,
            word=word,
            video_path=video_path
        )
        
        return {
            'status': 'success',
            'output_path': str(output_file),
            'sequence_shape': sequence.shape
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

    
    def process_all_videos(self, num_workers: int = 4):
        """Process all videos in manifest"""
        save_dir = self.output_dir / 'raw'
        save_dir.mkdir(exist_ok=True)
        
        # Create label mapping first
        self.create_label_mapping()
        
        logger.info(f"Processing {len(self.manifest)} videos...")
        
        # Process videos
        results = []
        for idx, row in tqdm(self.manifest.iterrows(), total=len(self.manifest)):
            result = self.process_single_video(row, save_dir)
            results.append(result)
            
            if idx % 100 == 0:
                success_count = sum(1 for r in results if r['status'] == 'success')
                logger.info(f"Processed {idx}/{len(self.manifest)}, "
                          f"Success: {success_count}/{len(results)}")
        
        # Summary
        success_count = sum(1 for r in results if r['status'] == 'success')
        failed_count = len(results) - success_count
        
        logger.info(f"\nProcessing completed!")
        logger.info(f"Success: {success_count}/{len(results)}")
        logger.info(f"Failed: {failed_count}/{len(results)}")
        
        # Save processing report
        report = {
            'total': len(results),
            'success': success_count,
            'failed': failed_count,
            'details': results
        }
        
        report_path = self.output_dir / 'preprocessing_report.json'
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        return results


def main():
    """Main preprocessing function"""
    config = VSLConfig()
    
    # Path to manifest file
    manifest_path = 'data/data_manifest.csv'
    
    # Create preprocessor
    preprocessor = VSLPreprocessor(config, manifest_path)
    
    # Process all videos
    results = preprocessor.process_all_videos()
    
    logger.info("Preprocessing completed!")
    logger.info(f"Keypoints saved to: {config.data.dataset_path}")


if __name__ == "__main__":
    main()