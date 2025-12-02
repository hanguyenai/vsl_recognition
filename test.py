"""
Test Script for Vietnamese Sign Language Recognition
COMPLETE REWRITE - With Attention Visualization Support

Project VSL Learning - Sudo Code 2025
"""

import os
import sys
import torch
import numpy as np
import cv2
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import argparse
from datetime import datetime

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.config import VSLConfig
from utils.dataset import MediaPipeExtractor
from models.lstm_attention import create_model

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================================================
# ATTENTION VISUALIZER
# ============================================================================

class AttentionVisualizer:
    """Visualize attention weights from models"""
    
    def __init__(self, save_dir: str = "attention_visualizations"):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True, parents=True)
    
    def visualize_baseline_attention(self, 
                                     attention_weights: torch.Tensor,
                                     sequence_length: int,
                                     save_name: str = "baseline_attention.png"):
        """Visualize attention for baseline model"""
        if attention_weights.dim() == 2:
            attention_weights = attention_weights[0]
        
        weights = attention_weights.detach().cpu().numpy()[:sequence_length]
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        frames = np.arange(len(weights))
        ax.fill_between(frames, weights, alpha=0.3, color='blue')
        ax.plot(frames, weights, linewidth=2, color='darkblue', marker='o', markersize=4)
        
        # Highlight top-5
        top5_indices = np.argsort(weights)[-5:]
        for idx in top5_indices:
            ax.axvline(idx, color='red', linestyle='--', alpha=0.5)
            ax.text(idx, weights[idx], f'{idx}', ha='center', va='bottom', 
                   fontsize=8, color='red')
        
        ax.set_xlabel('Frame Index', fontsize=12, fontweight='bold')
        ax.set_ylabel('Attention Weight', fontsize=12, fontweight='bold')
        ax.set_title('Baseline LSTM Attention Weights', fontsize=14, fontweight='bold')
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.save_dir / save_name, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"✓ Baseline attention saved to {self.save_dir / save_name}")
    
    def visualize_enhanced_attention(self,
                                    hand_attention: Dict,
                                    body_attention: Dict,
                                    stream_weights: torch.Tensor,
                                    sequence_length: int,
                                    save_name: str = "enhanced_attention.png"):
        """Visualize attention for enhanced model"""
        hand_weights = hand_attention['combined_weights'][0].detach().cpu().numpy()[:sequence_length]
        body_weights = body_attention['combined_weights'][0].detach().cpu().numpy()[:sequence_length]
        stream_w = stream_weights.detach().cpu().numpy()
        
        fig = plt.figure(figsize=(18, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        fig.suptitle('Enhanced Multi-Stream Attention Analysis', 
                    fontsize=16, fontweight='bold')
        
        # 1. Stream weights
        ax1 = fig.add_subplot(gs[0, 0])
        stream_names = ['Hand', 'Body']
        colors = ['#FF6B6B', '#4ECDC4']
        bars = ax1.bar(stream_names, stream_w, color=colors, alpha=0.7, edgecolor='black')
        for bar, w in zip(bars, stream_w):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{w:.3f}', ha='center', va='bottom', fontweight='bold')
        ax1.set_ylabel('Weight')
        ax1.set_title('Stream Fusion Weights', fontweight='bold')
        ax1.set_ylim([0, max(stream_w) * 1.3])
        
        # 2. Hand frame attention
        ax2 = fig.add_subplot(gs[0, 1])
        hand_frame = hand_attention['frame_weights'][0].detach().cpu().numpy()[:sequence_length]
        frames = np.arange(len(hand_frame))
        ax2.plot(frames, hand_frame, linewidth=2, color='red', marker='o', markersize=3)
        ax2.fill_between(frames, hand_frame, alpha=0.3, color='red')
        ax2.set_xlabel('Frame')
        ax2.set_ylabel('Weight')
        ax2.set_title('Hand - Frame Attention', fontweight='bold')
        ax2.grid(alpha=0.3)
        
        # 3. Body frame attention
        ax3 = fig.add_subplot(gs[0, 2])
        body_frame = body_attention['frame_weights'][0].detach().cpu().numpy()[:sequence_length]
        ax3.plot(frames, body_frame, linewidth=2, color='blue', marker='o', markersize=3)
        ax3.fill_between(frames, body_frame, alpha=0.3, color='blue')
        ax3.set_xlabel('Frame')
        ax3.set_ylabel('Weight')
        ax3.set_title('Body - Frame Attention', fontweight='bold')
        ax3.grid(alpha=0.3)
        
        # 4. Hand combined
        ax4 = fig.add_subplot(gs[1, 0])
        ax4.plot(frames, hand_weights, linewidth=2, color='darkred', marker='s', markersize=3)
        ax4.fill_between(frames, hand_weights, alpha=0.3, color='darkred')
        ax4.set_xlabel('Frame')
        ax4.set_ylabel('Weight')
        ax4.set_title('Hand - Hierarchical', fontweight='bold')
        ax4.grid(alpha=0.3)
        
        # 5. Body combined
        ax5 = fig.add_subplot(gs[1, 1])
        ax5.plot(frames, body_weights, linewidth=2, color='darkblue', marker='s', markersize=3)
        ax5.fill_between(frames, body_weights, alpha=0.3, color='darkblue')
        ax5.set_xlabel('Frame')
        ax5.set_ylabel('Weight')
        ax5.set_title('Body - Hierarchical', fontweight='bold')
        ax5.grid(alpha=0.3)
        
        # 6. Heatmap
        ax6 = fig.add_subplot(gs[1:, 2])
        attention_matrix = np.vstack([hand_weights, body_weights])
        sns.heatmap(attention_matrix, 
                   cmap='YlOrRd',
                   cbar_kws={'label': 'Weight'},
                   yticklabels=['Hand', 'Body'],
                   xticklabels=[f'{i}' if i % 5 == 0 else '' for i in range(len(hand_weights))],
                   ax=ax6)
        ax6.set_xlabel('Frame')
        ax6.set_title('Attention Heatmap', fontweight='bold')
        
        # 7. Statistics
        ax7 = fig.add_subplot(gs[2, 0])
        ax7.axis('off')
        stats_text = f"""Hand Stream:
  Mean: {hand_weights.mean():.4f}
  Max: {hand_weights.max():.4f}
  Max Frame: {hand_weights.argmax()}

Body Stream:
  Mean: {body_weights.mean():.4f}
  Max: {body_weights.max():.4f}
  Max Frame: {body_weights.argmax()}"""
        ax7.text(0.1, 0.5, stats_text, fontsize=10, family='monospace',
                verticalalignment='center')
        ax7.set_title('Statistics', fontweight='bold')
        
        # 8. Top frames
        ax8 = fig.add_subplot(gs[2, 1])
        top_frames_hand = np.argsort(hand_weights)[-5:][::-1]
        top_frames_body = np.argsort(body_weights)[-5:][::-1]
        
        x = np.arange(5)
        width = 0.35
        ax8.bar(x - width/2, hand_weights[top_frames_hand], width, 
               label='Hand', color='red', alpha=0.7)
        ax8.bar(x + width/2, body_weights[top_frames_body], width, 
               label='Body', color='blue', alpha=0.7)
        ax8.set_xlabel('Rank')
        ax8.set_ylabel('Attention Weight')
        ax8.set_title('Top-5 Attended Frames', fontweight='bold')
        ax8.set_xticks(x)
        ax8.set_xticklabels([f'#{i+1}' for i in range(5)])
        ax8.legend()
        ax8.grid(axis='y', alpha=0.3)
        
        plt.savefig(self.save_dir / save_name, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"✓ Enhanced attention saved to {self.save_dir / save_name}")


# ============================================================================
# VSL TESTER
# ============================================================================

class VSLTester:
    """
    Complete testing pipeline for VSL recognition model
    Supports both baseline and enhanced models with visualization
    """
    
    def __init__(self, 
                 config: VSLConfig,
                 checkpoint_path: str,
                 label_map_path: str):
        """
        Initialize tester
        
        Args:
            config: VSL configuration object
            checkpoint_path: Path to trained model checkpoint
            label_map_path: Path to label mapping JSON file
        """
        self.config = config
        self.device = torch.device(config.device)
        
        # Load label mapping
        with open(label_map_path, 'r', encoding='utf-8') as f:
            self.label_map = json.load(f)
        self.idx_to_label = {v: k for k, v in self.label_map.items()}
        
        logger.info(f"Loaded {len(self.label_map)} classes from label map")
        
        # Initialize MediaPipe extractor
        self.extractor = MediaPipeExtractor(config)
        
        # Load model
        self.model = self._load_model(checkpoint_path)
        self.is_enhanced = (config.model.model_type == "enhanced_lstm_attention")
        
        logger.info("Model loaded successfully")
        logger.info(f"Model type: {config.model.model_type}")
        logger.info(f"Enhanced features: {self.is_enhanced}")
        
        # Initialize visualizer if enabled
        if config.visualization.enable_visualization:
            self.visualizer = AttentionVisualizer(
                save_dir=config.visualization.vis_save_dir
            )
        else:
            self.visualizer = None
    
    def _load_model(self, checkpoint_path: str) -> torch.nn.Module:
        """Load trained model from checkpoint"""
        model = create_model(self.config).to(self.device)
        
        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=False
        )
        
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        logger.info(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
        logger.info(f"Checkpoint metrics: {checkpoint['metrics']}")
        
        return model
    
    def extract_keypoints_from_video(self, video_path: str) -> np.ndarray:
        """Extract keypoints from a video file"""
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")
        
        sequence = self.extractor.process_video(
            video_path,
            target_frames=self.config.model.sequence_length
        )
        
        if sequence is None:
            raise ValueError(f"Failed to extract keypoints from {video_path}")
        
        return sequence
    
    @torch.no_grad()
    def predict(self, keypoints: np.ndarray, visualize: bool = False) -> Dict:
        """
        Predict sign language label from keypoints
        
        Args:
            keypoints: Keypoints array
            visualize: Whether to generate attention visualizations
            
        Returns:
            Dictionary containing prediction results
        """
        # Convert to tensor
        keypoints_tensor = torch.from_numpy(keypoints).float().unsqueeze(0).to(self.device)
        
        # Create attention mask
        mask = torch.ones(1, keypoints_tensor.shape[1], dtype=torch.bool).to(self.device)
        
        # Forward pass with features for visualization
        outputs = self.model(keypoints_tensor, mask, return_features=True)
        logits = outputs['logits']
        
        # Get prediction
        probs = torch.softmax(logits, dim=-1)
        confidence, pred_idx = probs.max(dim=-1)
        
        pred_idx = pred_idx.item()
        confidence = confidence.item()
        
        # Get top-5
        top5_probs, top5_indices = probs.topk(5, dim=-1)
        top5_probs = top5_probs.squeeze().cpu().numpy()
        top5_indices = top5_indices.squeeze().cpu().numpy()
        
        top5_predictions = [
            {
                'word': self.idx_to_label.get(idx, f"Unknown_{idx}"),
                'confidence': float(prob)
            }
            for idx, prob in zip(top5_indices, top5_probs)
        ]
        
        result = {
            'predicted_label': pred_idx,
            'predicted_word': self.idx_to_label.get(pred_idx, f"Unknown_{pred_idx}"),
            'confidence': confidence,
            'top5_predictions': top5_predictions,
        }
        
        # Visualize attention if requested and visualizer available
        if visualize and self.visualizer:
            sequence_length = keypoints.shape[0]
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            
            if self.is_enhanced and 'hand_attention' in outputs:
                # Enhanced model visualization
                self.visualizer.visualize_enhanced_attention(
                    outputs['hand_attention'],
                    outputs['body_attention'],
                    outputs['stream_weights'],
                    sequence_length,
                    save_name=f'enhanced_attention_{timestamp}.png'
                )
                result['stream_weights'] = outputs['stream_weights'].cpu().numpy().tolist()
            elif 'attention_weights' in outputs:
                # Baseline model visualization
                self.visualizer.visualize_baseline_attention(
                    outputs['attention_weights'],
                    sequence_length,
                    save_name=f'baseline_attention_{timestamp}.png'
                )
        
        return result
    
    def test_single_video(self, video_path: str, ground_truth: str = None,
                         visualize: bool = False) -> Dict:
        """
        Test model on a single video file
        
        Args:
            video_path: Path to video file
            ground_truth: Optional ground truth label
            visualize: Whether to generate visualizations
            
        Returns:
            Complete test results
        """
        logger.info(f"\n{'='*80}")
        logger.info(f"Testing video: {video_path}")
        logger.info(f"{'='*80}")
        
        # Extract keypoints
        logger.info("Extracting keypoints...")
        keypoints = self.extract_keypoints_from_video(video_path)
        logger.info(f"✓ Keypoints shape: {keypoints.shape}")
        
        # Predict
        logger.info("Running prediction...")
        prediction = self.predict(keypoints, visualize=visualize)
        
        # Build result
        result = {
            'video_path': video_path,
            'keypoints_shape': keypoints.shape,
            'prediction': prediction,
            'timestamp': datetime.now().isoformat()
        }
        
        # Add ground truth comparison
        if ground_truth is not None:
            gt_label = self.label_map.get(ground_truth)
            result['ground_truth'] = {
                'word': ground_truth,
                'label': gt_label
            }
            result['correct'] = (prediction['predicted_label'] == gt_label)
            
            logger.info(f"\n📊 Results:")
            logger.info(f"  Ground Truth: {ground_truth} (label: {gt_label})")
            logger.info(f"  Predicted: {prediction['predicted_word']} (label: {prediction['predicted_label']})")
            logger.info(f"  Confidence: {prediction['confidence']:.4f}")
            logger.info(f"  Correct: {'✓' if result['correct'] else '✗'}")
        else:
            logger.info(f"\n📊 Results:")
            logger.info(f"  Predicted: {prediction['predicted_word']}")
            logger.info(f"  Confidence: {prediction['confidence']:.4f}")
        
        # Display top-5
        logger.info("\n🏆 Top-5 Predictions:")
        for i, pred in enumerate(prediction['top5_predictions'], 1):
            logger.info(f"  {i}. {pred['word']}: {pred['confidence']:.4f}")
        
        # Stream weights for enhanced model
        if 'stream_weights' in prediction:
            sw = prediction['stream_weights']
            logger.info("\n🎯 Stream Weights:")
            logger.info(f"  Hand: {sw[0]:.3f}")
            logger.info(f"  Body: {sw[1]:.3f}")
        
        logger.info(f"{'='*80}\n")
        
        return result
    
    def test_video_directory(self, video_dir: str, manifest_path: str = None,
                            visualize_failures: bool = False) -> Dict:
        """
        Test model on multiple videos in a directory
        
        Args:
            video_dir: Directory containing video files
            manifest_path: Optional path to manifest CSV
            visualize_failures: Whether to visualize failed predictions
            
        Returns:
            Aggregated test results and statistics
        """
        import pandas as pd
        
        video_dir = Path(video_dir)
        
        # Load ground truth
        ground_truth_map = {}
        if manifest_path and os.path.exists(manifest_path):
            df = pd.read_csv(manifest_path)
            ground_truth_map = dict(zip(df['video_path'], df['word']))
            logger.info(f"Loaded ground truth for {len(ground_truth_map)} videos")
        
        # Find video files
        video_files = list(video_dir.glob('*.mp4'))
        logger.info(f"Found {len(video_files)} video files in {video_dir}")
        
        # Test each video
        results = []
        correct_count = 0
        total_with_gt = 0
        
        for video_file in tqdm(video_files, desc="Testing videos"):
            video_path = str(video_file)
            ground_truth = ground_truth_map.get(video_path)
            
            try:
                # Visualize if it's a failure
                should_visualize = False
                if visualize_failures and ground_truth:
                    # We'll check after prediction
                    pass
                
                result = self.test_single_video(video_path, ground_truth, 
                                               visualize=should_visualize)
                results.append(result)
                
                if ground_truth is not None:
                    total_with_gt += 1
                    if result.get('correct', False):
                        correct_count += 1
                    elif visualize_failures and self.visualizer:
                        # Visualize failed case
                        logger.info(f"⚠️  Visualizing failed case: {video_path}")
                        keypoints = self.extract_keypoints_from_video(video_path)
                        self.predict(keypoints, visualize=True)
                        
            except Exception as e:
                logger.error(f"Error processing {video_path}: {str(e)}")
                continue
        
        # Calculate statistics
        accuracy = correct_count / total_with_gt if total_with_gt > 0 else 0
        
        stats = {
            'total_videos': len(results),
            'videos_with_ground_truth': total_with_gt,
            'correct_predictions': correct_count,
            'accuracy': accuracy,
            'average_confidence': np.mean([r['prediction']['confidence'] for r in results]),
            'results': results
        }
        
        logger.info("\n" + "="*80)
        logger.info("📊 TEST SUMMARY")
        logger.info("="*80)
        logger.info(f"Total videos tested: {stats['total_videos']}")
        logger.info(f"Videos with ground truth: {stats['videos_with_ground_truth']}")
        logger.info(f"Correct predictions: {stats['correct_predictions']}")
        logger.info(f"Accuracy: {stats['accuracy']:.4f}")
        logger.info(f"Average confidence: {stats['average_confidence']:.4f}")
        logger.info("="*80)
        
        return stats
    
    def save_results(self, stats: Dict, output_path: str):
        """Save test results to JSON file"""
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        logger.info(f"💾 Results saved to {output_path}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main testing function"""
    parser = argparse.ArgumentParser(description='Test VSL Recognition Model')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--video', type=str,
                       help='Path to single video file to test')
    parser.add_argument('--video_dir', type=str,
                       help='Path to directory containing videos to test')
    parser.add_argument('--manifest', type=str,
                       default='data/v2/data_manifest.csv',
                       help='Path to manifest CSV (for ground truth)')
    parser.add_argument('--label_map', type=str, 
                       default='data/v2/label_map.json',
                       help='Path to label mapping JSON')
    parser.add_argument('--output', type=str,
                       default='test_results.json',
                       help='Path to save test results')
    parser.add_argument('--visualize', action='store_true',
                       help='Generate attention visualizations')
    parser.add_argument('--visualize_failures', action='store_true',
                       help='Visualize only failed predictions (for directory testing)')
    parser.add_argument('--model', type=str, default='enhanced_lstm_attention',
                       choices=['lstm_attention', 'enhanced_lstm_attention'],
                       help='Model type')
    
    args = parser.parse_args()
    
    # Load configuration
    config = VSLConfig()
    config.model.model_type = args.model
    config.visualization.enable_visualization = args.visualize or args.visualize_failures
    
    # Create tester
    tester = VSLTester(
        config=config,
        checkpoint_path=args.checkpoint,
        label_map_path=args.label_map
    )
    
    # Run tests
    if args.video:
        # Test single video
        result = tester.test_single_video(args.video, visualize=args.visualize)
        
        stats = {
            'total_videos': 1,
            'results': [result]
        }
        
    elif args.video_dir:
        # Test directory
        stats = tester.test_video_directory(
            args.video_dir, 
            args.manifest,
            visualize_failures=args.visualize_failures
        )
        
    else:
        logger.error("Please provide either --video or --video_dir")
        return
    
    # Save results
    tester.save_results(stats, args.output)
    
    logger.info("\n✅ Testing completed successfully!")


if __name__ == "__main__":
    main()