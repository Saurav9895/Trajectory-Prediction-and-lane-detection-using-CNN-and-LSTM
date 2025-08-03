"""
Configuration file for the Trajectory Prediction Model
Modify these parameters to customize the model behavior
"""

# Model Architecture Configuration
MODEL_CONFIG = {
    # CNN Configuration
    'cnn_backbone': 'resnet18',  # Options: 'resnet18', 'resnet34', 'resnet50'
    'cnn_pretrained': True,
    
    # LSTM Configuration
    'lstm_hidden_size': 256,
    'lstm_num_layers': 2,
    'lstm_dropout': 0.3,
    
    # Prediction Configuration
    'num_trajectory_points': 10,  # Number of trajectory points to predict
    'num_lane_features': 4,       # Number of lane features (left, right, width, confidence)
    
    # Image Processing
    'image_size': (224, 224),
    'normalize_mean': [0.485, 0.456, 0.406],
    'normalize_std': [0.229, 0.224, 0.225]
}

# Training Configuration
TRAINING_CONFIG = {
    'epochs': 30,
    'batch_size': 2,
    'learning_rate': 0.001,
    'optimizer': 'adam',  # Options: 'adam', 'sgd'
    'scheduler_step_size': 20,
    'scheduler_gamma': 0.5,
    'loss_weights': {
        'trajectory': 1.0,
        'lane': 1.0
    }
}

# Data Configuration
DATA_CONFIG = {
    'input_folder': 'test_images',
    'output_folder': 'trajectory_output',
    'model_save_path': 'trajectory_model.pth',
    'supported_formats': ['.jpg', '.jpeg', '.png']
}

# Visualization Configuration
VISUALIZATION_CONFIG = {
    'figure_size': (15, 6),
    'dpi': 300,
    'trajectory_color': 'red',
    'lane_color': 'blue',
    'trajectory_linewidth': 3,
    'lane_linewidth': 2,
    'marker_size': 50
}

# Device Configuration
DEVICE_CONFIG = {
    'use_gpu': True,
    'device': 'auto'  # 'auto', 'cpu', 'cuda'
}

def get_device():
    """Get the appropriate device for training/inference"""
    if DEVICE_CONFIG['use_gpu'] and DEVICE_CONFIG['device'] == 'auto':
        import torch
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    elif DEVICE_CONFIG['device'] == 'cpu':
        return torch.device('cpu')
    elif DEVICE_CONFIG['device'] == 'cuda':
        return torch.device('cuda')
    else:
        return torch.device('cpu')

def print_config():
    """Print the current configuration"""
    print("="*50)
    print("TRAJECTORY PREDICTION MODEL CONFIGURATION")
    print("="*50)
    
    print("\nModel Architecture:")
    for key, value in MODEL_CONFIG.items():
        print(f"  {key}: {value}")
    
    print("\nTraining Configuration:")
    for key, value in TRAINING_CONFIG.items():
        print(f"  {key}: {value}")
    
    print("\nData Configuration:")
    for key, value in DATA_CONFIG.items():
        print(f"  {key}: {value}")
    
    print(f"\nDevice: {get_device()}")
    print("="*50)

if __name__ == "__main__":
    print_config() 