# Vietnamese Sign Language Recognition System

## Quick Start Guide

### Installation
```bash
pip install -r requirements.txt
```

### 1. Extract Keypoints
```bash
python utils/extract_keypoints.py \
    --input_dir data/raw \
    --output_dir data/keypoints \
    --num_workers 4
```

### 2. Train Model
```bash
python train.py --config config/config.yaml --model bilstm --epochs 100
```

### 3. Inference
```bash
python inference.py \
    --checkpoint checkpoints/best_model.pth \
    --config config/config.yaml \
    --video test_video.mp4
```

## Project Structure
```
vsl_recognition/
├── config/
│   └── config.yaml              # All hyperparameters
├── models/
│   └── bilstm_model.py         # Bi-LSTM architecture
├── utils/
│   ├── extract_keypoints.py    # MediaPipe extraction (75 keypoints)
│   ├── preprocessing.py        # Normalization & filtering
│   ├── augmentation.py         # Data augmentation (80x per video)
│   └── dataset.py              # PyTorch Dataset
├── train.py                     # Training script
├── inference.py                 # Inference script
└── requirements.txt
```

## Key Features

### 1. Keypoint Extraction
- Uses MediaPipe Holistic
- Extracts 75 keypoints: 33 body + 21 left hand + 21 right hand
- Batch processing with multiprocessing support

### 2. Comprehensive Augmentation
Critical for 1 video per word dataset:
- **Spatial**: Rotation, scaling, translation, shear, perspective
- **Temporal**: Speed variation (0.5x-1.5x), random cropping, frame dropping
- **Noise**: Gaussian noise, keypoint dropout (8%), coordinate jittering
- Generates 80 augmented samples per original video

### 3. Preprocessing Pipeline
- Anchor-based normalization (body center, wrist for hands)
- Scale normalization to [-0.5, 0.5]
- Butterworth low-pass filtering (6 Hz cutoff)
- Sequence padding/truncation to 64 frames
- Feature engineering: velocity, acceleration, relative positions

### 4. Bi-LSTM Model
- 3-layer bidirectional LSTM (256 hidden units)
- Multi-head attention mechanism (4 heads)
- Dropout regularization (0.3)
- Optional multi-stream processing (separate body and hands)
- ~2M parameters

### 5. Training Pipeline
- Adam optimizer with ReduceLROnPlateau scheduler
- Label smoothing (0.1)
- Gradient clipping (1.0)
- Early stopping (patience=20)
- TensorBoard logging
- Automatic checkpointing

## Expected Performance
- **Target Accuracy**: 80-90% (with augmentation)
- **Training Time**: ~2-4 hours (100 epochs, GPU)
- **Inference Time**: <100ms per video
- **Model Size**: ~8MB (compressed)

## Troubleshooting

### Low Accuracy (<70%)
1. Increase augmentation samples (100-200 per video)
2. Add more augmentation diversity
3. Use ensemble of multiple models
4. Increase model capacity (more LSTM layers/units)
5. Train longer (200+ epochs)

### GPU Memory Issues
1. Reduce batch_size (try 16 or 8)
2. Reduce sequence_length (try 32)
3. Reduce LSTM hidden_size (try 128)
4. Disable multi-stream processing

### MediaPipe Extraction Fails
1. Check video codec (use H.264/mp4)
2. Ensure good lighting and visibility
3. Lower min_detection_confidence (try 0.3)
4. Check video resolution (recommend 720p)

## Configuration
Edit `config/config.yaml` to tune:
- Augmentation parameters
- Model architecture
- Training hyperparameters
- Preprocessing settings

## Advanced Usage

### Custom Augmentation
```python
from utils.augmentation import AugmentationPipeline

pipeline = AugmentationPipeline(
    rotation_range=(-20, 20),
    scale_range=(0.7, 1.3),
    temporal_stretch_range=(0.4, 1.6)
)
```

### Export to ONNX
```python
import torch
from models.bilstm_model import BiLSTMModel

model = BiLSTMModel(num_classes=325)
model.load_state_dict(torch.load('checkpoints/best_model.pth')['model_state_dict'])
model.eval()

dummy = torch.randn(1, 64, 75, 3)
torch.onnx.export(model, dummy, "model.onnx")
```

## Requirements
- Python 3.8+
- PyTorch 2.0+
- MediaPipe 0.10+
- OpenCV 4.8+
- CUDA 11.0+ (for GPU)

## Citation
```bibtex
@misc{vsl_recognition_2025,
  title={Vietnamese Sign Language Recognition System},
  author={Sudo Code 2025 Team},
  year={2025}
}
```

## License
MIT License

## Contact
For questions, open an issue on GitHub.
