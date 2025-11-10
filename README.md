# Shoplifting Detection using YOLOv8

This project implements a surveillance video analysis system for detecting shoplifting behavior using YOLOv8's classification model. The system processes surveillance video footage, extracts frames, and classifies them as either normal behavior or potential shoplifting incidents.

## Project Structure

```
├── data/                      # Raw data directory
│   ├── Normal/               # Normal behavior videos
│   └── Shoplifting/         # Shoplifting incident videos
├── dataset/                  # Processed dataset
│   ├── train/               # Training dataset
│   │   ├── Normal/         # Normal behavior frames
│   │   └── Shoplifting/    # Shoplifting frames
│   └── val/                 # Validation dataset
│       ├── Normal/
│       └── Shoplifting/
├── runs/                     # Training outputs
├── outputs/                  # Inference outputs
├── 1_prepare_data.py        # Data preparation script
├── 2_train_model.py         # Model training script
├── 3_test_pretrained.py     # Pretrained model testing
├── 4_test_custom.py         # Custom model testing
├── 5_compare_accuracy.py    # Accuracy comparison
├── best.pt                  # Best trained model weights
├── yolov8n-cls.pt          # Pretrained YOLOv8 model
└── requirements.txt         # Python dependencies
```

## Setup

1. Clone the repository:

```bash
git clone https://github.com/yourusername/shoplifting-detection.git
cd shoplifting-detection
```

2. Create and activate a virtual environment (optional but recommended):

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### 1. Data Preparation

```bash
python 1_prepare_data.py
```

This script:

- Extracts frames from videos in the `data/` directory
- Creates train/validation splits (80/20)
- Organizes frames in the `dataset/` directory

### 2. Model Training

```bash
python 2_train_model.py
```

Trains the YOLOv8 classification model with:

- Input size: 224x224
- Batch size: 16
- Epochs: 10 (with early stopping)

### 3. Testing

Test with pretrained model:

```bash
python 3_test_pretrained.py
```

Test with your custom trained model:

```bash
python 4_test_custom.py
```

Compare accuracies:

```bash
python 5_compare_accuracy.py
```

## Model Configuration

The project uses YOLOv8's classification variant with the following specifications:

- Base model: yolov8n-cls.pt (nano version)
- Input resolution: 224x224
- Training batch size: 16
- Training epochs: 10
- Optimizer: Default Ultralytics settings
- Loss function: Cross-entropy

## Dataset Organization

- Training data (80%): `dataset/train/`
  - Normal behavior frames
  - Shoplifting incident frames
- Validation data (20%): `dataset/val/`
  - Normal behavior frames
  - Shoplifting incident frames

Each video is sampled for up to 30 frames to create the training and validation datasets.

## Results

The model evaluates frames for:

- Frame-level accuracy
- Average confidence scores
- Classification performance per class (Normal vs Shoplifting)

Output visualizations include:

- Annotated frames with predictions
- Confidence scores
- Class probabilities

## Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [Your University/Organization Name]
- [Dataset Sources/Contributors]
