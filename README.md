# Trajectory Prediction Model using CNN and LSTM

This project implements a trajectory prediction model that combines CNN (Convolutional Neural Network) and LSTM (Long Short-Term Memory) to predict vehicle trajectories and lane information from road images.

## Model Architecture

The model consists of three main components:

1. **CNN Feature Extractor**: Uses ResNet18 pre-trained on ImageNet to extract spatial features from input images
2. **LSTM Sequence Model**: Processes the extracted features to capture temporal dependencies
3. **Prediction Heads**:
   - Trajectory prediction head: Predicts future trajectory points (x, y coordinates)
   - Lane prediction head: Predicts lane boundaries and confidence

## Features

- **Trajectory Prediction**: Predicts 10 future trajectory points with x, y coordinates
- **Lane Detection**: Predicts left lane, right lane, lane width, and confidence
- **Visualization**: Creates detailed visualizations showing predicted trajectories and lanes overlaid on original images
- **Batch Processing**: Can process multiple images simultaneously
- **Model Persistence**: Saves trained model for later use

## Installation

1. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Running the Complete Pipeline

To train the model and generate predictions on all images in the `test_images` folder:

```bash
python trajectory_prediction_model.py
```

This will:

1. Train the model using synthetic data (for demonstration)
2. Make predictions on all images in `test_images/`
3. Generate visualizations in `trajectory_output/`
4. Save detailed results in JSON format

### Using the TrajectoryPredictor Class

```python
from trajectory_prediction_model import TrajectoryPredictor

# Initialize predictor with trained model
predictor = TrajectoryPredictor('trajectory_model.pth')

# Predict for a single image
trajectory, lane_info = predictor.predict('path/to/image.jpg')

# Predict for multiple images
image_paths = ['image1.jpg', 'image2.jpg', 'image3.jpg']
results = predictor.predict_batch(image_paths)
```

## Output Structure

The model generates the following outputs in the `trajectory_output/` folder:

- **prediction_1.png, prediction_2.png, ...**: Visualization images showing:

  - Original image with predicted trajectory overlay
  - Lane boundaries marked with dashed lines
  - Normalized trajectory plot
  - Lane information text box

- **predictions.json**: Detailed numerical results including:

  - Image names
  - Trajectory coordinates (20 values: 10 x,y pairs)
  - Lane information (left lane, right lane, width, confidence)

- **summary_report.txt**: Summary statistics and model information

## Model Details

### Architecture Components

1. **CNN (ResNet18)**:

   - Input: 224x224 RGB images
   - Output: 512-dimensional feature vector
   - Pre-trained on ImageNet for transfer learning

2. **LSTM**:

   - Input size: 512 (from CNN)
   - Hidden size: 256
   - Layers: 2
   - Dropout: 0.3

3. **Prediction Heads**:
   - Trajectory Head: 256 → 128 → 64 → 20 (10 x,y pairs)
   - Lane Head: 256 → 64 → 4 (left, right, width, confidence)

### Training Parameters

- **Epochs**: 30 (configurable)
- **Batch Size**: 2 (configurable)
- **Learning Rate**: 0.001
- **Optimizer**: Adam
- **Loss Function**: MSE for both trajectory and lane predictions
- **Scheduler**: StepLR with step_size=20, gamma=0.5

## Customization

### Modifying the Model

You can customize the model by modifying the `CNNLSTMModel` class:

```python
# Change number of trajectory points
model = CNNLSTMModel(num_trajectory_points=15)

# Change LSTM hidden size
model = CNNLSTMModel()
model.lstm_hidden_size = 512
```

### Training with Real Data

To use real trajectory data instead of synthetic data, modify the `TrajectoryDataset` class:

```python
def __getitem__(self, idx):
    # Load your actual trajectory annotations here
    trajectory = load_real_trajectory(self.image_paths[idx])
    lane_info = load_real_lane_info(self.image_paths[idx])
    # ... rest of the method
```

## Performance Notes

- The model uses synthetic data for demonstration purposes
- For real-world applications, you would need actual trajectory annotations
- GPU acceleration is automatically used if available
- Model size: ~45MB (ResNet18 + LSTM + prediction heads)

## Dependencies

- PyTorch >= 1.9.0
- TorchVision >= 0.10.0
- OpenCV >= 4.5.0
- Matplotlib >= 3.3.0
- Pillow >= 8.0.0
- NumPy >= 1.19.0
- Scikit-learn >= 0.24.0

## License

This project is provided as-is for educational and research purposes.
