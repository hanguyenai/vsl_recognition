# Vietnamese Sign Language Recognition

LSTM Attention-based sign language recognition using MediaPipe keypoints.

## Installation

```bash
pip install -r requirements.txt
```

## Pipeline

```
CSV + Videos → Preprocess → Train → Test → Demo
```

## Quick Start

### 1. Prepare Data

Create `data_manifest.csv`:
```csv
video_path,label,word
videos/hello_001.mp4,0,hello
videos/thanks_001.mp4,1,thanks
```

### 2. Preprocess

Extract keypoints and generate augmented samples:

```bash
python -m utils.preprocess
```

Edit `utils/preprocess.py` to configure:
```python
manifest_path = 'data/v3/data_manifest.csv'
num_augmented_samples = 1000  # augmented samples per video
max_augs_per_sample = 3       # max augmentations to combine
```

**Output:** `data/v3/augmented/*.npz`, `label_map.json`

### 3. Train

```bash
# Default (Enhanced LSTM Attention)
python train.py

# With config presets
python train.py --config enhanced       # recommended
python train.py --config baseline       # simpler model
python train.py --config lightweight    # faster inference
python train.py --config high_accuracy  # best accuracy

# Custom options
python train.py --model lstm_attention --lr 1e-4 --batch_size 8 --wandb
```

### 4. Test

```bash
# Single video
python test.py --checkpoint checkpoints/best_model.pth --video test.mp4

# Directory with ground truth
python test.py --checkpoint checkpoints/best_model.pth \
    --video_dir test_videos/ \
    --manifest data_manifest.csv

# With attention visualization
python test.py --checkpoint checkpoints/best_model.pth --video test.mp4 --visualize
```

### 5. Demo

```bash
python demo.py
# Open http://localhost:7860
```

## Project Structure

```
├── models/
│   ├── lstm_attention.py       # Baseline & Enhanced models
│   ├── cnn_lstm_attention.py
│   └── tgcn_model.py
├── utils/
│   ├── config.py               # All configurations
│   ├── preprocess.py           # Keypoint extraction + augmentation
│   ├── dataset.py              # PyTorch Dataset
│   └── augmentation.py         # Data augmentation
├── train.py
├── test.py
└── demo.py
```

## Models

| Model | Description |
|-------|-------------|
| `lstm_attention` | Baseline 3-layer BiLSTM + Attention |
| `enhanced_lstm_attention` | Multi-stream (hand/body), temporal pyramid, contrastive learning |

## Configuration

Edit `utils/config.py` or use presets:

```python
from utils.config import get_enhanced_config
config = get_enhanced_config()

# Key settings
config.model.sequence_length = 60
config.model.num_classes = 224
config.training.batch_size = 8
config.training.learning_rate = 1e-4
config.contrastive.use_contrastive = True
```
