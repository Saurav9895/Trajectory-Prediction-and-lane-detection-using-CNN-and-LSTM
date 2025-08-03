import os
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import matplotlib.pyplot as plt
from PIL import Image
import json
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

class TrajectoryDataset(Dataset):
    def __init__(self, image_paths, transform=None):
        self.image_paths = image_paths
        self.transform = transform
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        # Generate synthetic trajectory data for demonstration
        # In real scenario, this would come from actual trajectory annotations
        trajectory = self.generate_synthetic_trajectory()
        lane_info = self.generate_synthetic_lane_info()
        
        return {
            'image': image,
            'trajectory': torch.FloatTensor(trajectory),
            'lane_info': torch.FloatTensor(lane_info)
        }
    
    def generate_synthetic_trajectory(self):
        """Generate synthetic trajectory points for demonstration"""
        # Generate 10 trajectory points (x, y coordinates)
        trajectory = []
        for i in range(10):
            x = np.random.normal(0.5, 0.1)  # Center around 0.5
            y = 1.0 - (i * 0.1)  # Decreasing y values (moving forward)
            trajectory.extend([x, y])
        return trajectory
    
    def generate_synthetic_lane_info(self):
        """Generate synthetic lane information"""
        # [left_lane_x, right_lane_x, lane_width, lane_confidence]
        left_lane = np.random.normal(0.3, 0.05)
        right_lane = np.random.normal(0.7, 0.05)
        lane_width = right_lane - left_lane
        confidence = np.random.uniform(0.7, 1.0)
        return [left_lane, right_lane, lane_width, confidence]

class CNNLSTMModel(nn.Module):
    def __init__(self, num_trajectory_points=10, num_lane_features=4):
        super(CNNLSTMModel, self).__init__()
        
        # CNN for feature extraction
        self.cnn = models.resnet18(pretrained=True)
        # Remove the final classification layer
        self.cnn = nn.Sequential(*list(self.cnn.children())[:-1])
        
        # LSTM for sequence modeling
        self.lstm_hidden_size = 256
        self.lstm = nn.LSTM(
            input_size=512,  # ResNet18 output size
            hidden_size=self.lstm_hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=0.3
        )
        
        # Trajectory prediction head
        self.trajectory_head = nn.Sequential(
            nn.Linear(self.lstm_hidden_size, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_trajectory_points * 2)  # x, y coordinates for each point
        )
        
        # Lane prediction head
        self.lane_head = nn.Sequential(
            nn.Linear(self.lstm_hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_lane_features)
        )
        
    def forward(self, x):
        batch_size = x.size(0)
        
        # CNN feature extraction
        cnn_features = self.cnn(x)
        cnn_features = cnn_features.view(batch_size, -1)  # Flatten
        
        # Prepare for LSTM (add sequence dimension)
        lstm_input = cnn_features.unsqueeze(1)  # [batch, 1, features]
        
        # LSTM processing
        lstm_out, _ = self.lstm(lstm_input)
        lstm_features = lstm_out[:, -1, :]  # Take last output
        
        # Predict trajectories and lanes
        trajectory = self.trajectory_head(lstm_features)
        lane_info = self.lane_head(lstm_features)
        
        return trajectory, lane_info

class TrajectoryPredictor:
    def __init__(self, model_path=None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = CNNLSTMModel().to(self.device)
        
        if model_path and os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            print(f"Model loaded from {model_path}")
        
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def predict(self, image_path):
        """Predict trajectory and lane information for a single image"""
        self.model.eval()
        
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            trajectory, lane_info = self.model(image_tensor)
        
        # Convert to numpy arrays
        trajectory = trajectory.cpu().numpy()[0]
        lane_info = lane_info.cpu().numpy()[0]
        
        return trajectory, lane_info
    
    def predict_batch(self, image_paths):
        """Predict for multiple images"""
        results = []
        for image_path in image_paths:
            trajectory, lane_info = self.predict(image_path)
            results.append({
                'image_path': image_path,
                'trajectory': trajectory,
                'lane_info': lane_info
            })
        return results

def train_model(image_paths, epochs=50, batch_size=4, learning_rate=0.001):
    """Train the trajectory prediction model"""
    
    # Create dataset and dataloader
    dataset = TrajectoryDataset(image_paths, transform=transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ]))
    
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Initialize model and training components
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CNNLSTMModel().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    
    # Training loop
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch in dataloader:
            images = batch['image'].to(device)
            trajectories = batch['trajectory'].to(device)
            lane_infos = batch['lane_info'].to(device)
            
            optimizer.zero_grad()
            
            pred_trajectories, pred_lane_infos = model(images)
            
            # Calculate losses
            trajectory_loss = criterion(pred_trajectories, trajectories)
            lane_loss = criterion(pred_lane_infos, lane_infos)
            total_batch_loss = trajectory_loss + lane_loss
            
            total_batch_loss.backward()
            optimizer.step()
            
            total_loss += total_batch_loss.item()
        
        scheduler.step()
        
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Loss: {total_loss/len(dataloader):.4f}')
    
    # Save the trained model
    torch.save(model.state_dict(), 'trajectory_model.pth')
    print("Model saved as trajectory_model.pth")
    
    return model

def visualize_predictions(image_path, trajectory, lane_info, output_path):
    """Visualize predictions on the image"""
    
    # Load original image
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot 1: Original image with trajectory overlay
    ax1.imshow(image)
    
    # Reshape trajectory to (x, y) pairs
    trajectory_points = trajectory.reshape(-1, 2)
    
    # Scale trajectory points to image coordinates
    h, w = image.shape[:2]
    scaled_trajectory = trajectory_points * np.array([w, h])
    
    # Plot trajectory
    ax1.plot(scaled_trajectory[:, 0], scaled_trajectory[:, 1], 'r-', linewidth=3, label='Predicted Trajectory')
    ax1.scatter(scaled_trajectory[:, 0], scaled_trajectory[:, 1], c='red', s=50)
    
    # Plot lane boundaries
    left_lane_x = lane_info[0] * w
    right_lane_x = lane_info[1] * w
    
    # Draw lane lines
    y_points = np.linspace(0, h, 10)
    ax1.plot([left_lane_x] * len(y_points), y_points, 'b--', linewidth=2, label='Left Lane')
    ax1.plot([right_lane_x] * len(y_points), y_points, 'b--', linewidth=2, label='Right Lane')
    
    ax1.set_title('Trajectory and Lane Prediction')
    ax1.legend()
    ax1.axis('off')
    
    # Plot 2: Trajectory visualization
    ax2.plot(trajectory_points[:, 0], trajectory_points[:, 1], 'ro-', linewidth=2, markersize=8)
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.set_xlabel('Normalized X')
    ax2.set_ylabel('Normalized Y')
    ax2.set_title('Normalized Trajectory')
    ax2.grid(True)
    
    # Add lane information text
    lane_text = f'Left Lane: {lane_info[0]:.3f}\nRight Lane: {lane_info[1]:.3f}\nLane Width: {lane_info[2]:.3f}\nConfidence: {lane_info[3]:.3f}'
    ax2.text(0.02, 0.98, lane_text, transform=ax2.transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

def main():
    """Main function to run the trajectory prediction pipeline"""
    
    # Create output directory
    output_dir = "trajectory_output"
    os.makedirs(output_dir, exist_ok=True)
    
    # Get all image paths
    image_dir = "test_images"
    image_paths = [os.path.join(image_dir, f) for f in os.listdir(image_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
    
    print(f"Found {len(image_paths)} images for training")
    
    # Train the model
    print("Training the trajectory prediction model...")
    model = train_model(image_paths, epochs=30, batch_size=2)
    
    # Create predictor with trained model
    predictor = TrajectoryPredictor('trajectory_model.pth')
    
    # Make predictions on all test images
    print("Making predictions on test images...")
    results = predictor.predict_batch(image_paths)
    
    # Save results and create visualizations
    all_results = []
    
    for i, result in enumerate(results):
        image_path = result['image_path']
        trajectory = result['trajectory']
        lane_info = result['lane_info']
        
        # Create visualization
        output_path = os.path.join(output_dir, f'prediction_{i+1}.png')
        visualize_predictions(image_path, trajectory, lane_info, output_path)
        
        # Save numerical results
        result_data = {
            'image_name': os.path.basename(image_path),
            'trajectory': trajectory.tolist(),
            'lane_info': {
                'left_lane_x': float(lane_info[0]),
                'right_lane_x': float(lane_info[1]),
                'lane_width': float(lane_info[2]),
                'confidence': float(lane_info[3])
            }
        }
        all_results.append(result_data)
        
        print(f"Processed {os.path.basename(image_path)}")
    
    # Save all results to JSON
    with open(os.path.join(output_dir, 'predictions.json'), 'w') as f:
        json.dump(all_results, f, indent=2)
    
    # Create summary report
    with open(os.path.join(output_dir, 'summary_report.txt'), 'w') as f:
        f.write("Trajectory Prediction Model Results\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"Total images processed: {len(results)}\n")
        f.write(f"Model architecture: CNN (ResNet18) + LSTM + Prediction Heads\n")
        f.write(f"Output files:\n")
        f.write(f"- predictions.json: Detailed numerical results\n")
        f.write(f"- prediction_*.png: Visualization images\n")
        f.write(f"- summary_report.txt: This report\n\n")
        
        # Calculate average lane width and confidence
        avg_lane_width = np.mean([r['lane_info']['lane_width'] for r in all_results])
        avg_confidence = np.mean([r['lane_info']['confidence'] for r in all_results])
        
        f.write(f"Average lane width: {avg_lane_width:.3f}\n")
        f.write(f"Average prediction confidence: {avg_confidence:.3f}\n")
    
    print(f"\nAll results saved to '{output_dir}' folder!")
    print(f"Generated files:")
    print(f"- {len(results)} prediction visualization images")
    print(f"- predictions.json (detailed results)")
    print(f"- summary_report.txt (summary report)")

if __name__ == "__main__":
    main() 