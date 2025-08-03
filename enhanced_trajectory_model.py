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

class EnhancedTrajectoryDataset(Dataset):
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
        
        # Generate synthetic data for demonstration
        trajectory = self.generate_synthetic_trajectory()
        lane_info = self.generate_synthetic_lane_info()
        vehicle_detections = self.generate_synthetic_vehicle_detections()
        
        return {
            'image': image,
            'trajectory': torch.FloatTensor(trajectory),
            'lane_info': torch.FloatTensor(lane_info),
            'vehicle_detections': torch.FloatTensor(vehicle_detections)
        }
    
    def generate_synthetic_trajectory(self):
        """Generate synthetic trajectory points"""
        trajectory = []
        for i in range(10):
            x = np.random.normal(0.5, 0.1)
            y = 1.0 - (i * 0.1)
            trajectory.extend([x, y])
        return trajectory
    
    def generate_synthetic_lane_info(self):
        """Generate synthetic lane information with more detailed lane data"""
        # [left_lane_x, right_lane_x, lane_width, confidence, road_center_x, road_curvature]
        left_lane = np.random.normal(0.3, 0.05)
        right_lane = np.random.normal(0.7, 0.05)
        lane_width = right_lane - left_lane
        confidence = np.random.uniform(0.7, 1.0)
        road_center = (left_lane + right_lane) / 2
        curvature = np.random.normal(0, 0.1)  # Road curvature
        return [left_lane, right_lane, lane_width, confidence, road_center, curvature]
    
    def generate_synthetic_vehicle_detections(self):
        """Generate synthetic vehicle detections"""
        # Format: [x1, y1, x2, y2, confidence, class_id] for each vehicle
        # class_id: 0=car, 1=truck, 2=motorcycle, 3=bus
        num_vehicles = np.random.randint(1, 4)
        detections = []
        
        for _ in range(num_vehicles):
            x1 = np.random.uniform(0.1, 0.9)
            y1 = np.random.uniform(0.3, 0.8)
            x2 = x1 + np.random.uniform(0.05, 0.15)
            y2 = y1 + np.random.uniform(0.08, 0.2)
            confidence = np.random.uniform(0.6, 0.95)
            class_id = np.random.randint(0, 4)
            detections.extend([x1, y1, x2, y2, confidence, class_id])
        
        # Pad to fixed size (max 5 vehicles)
        while len(detections) < 30:  # 5 vehicles * 6 values
            detections.extend([0, 0, 0, 0, 0, -1])  # Empty detection
        
        return detections

class EnhancedCNNLSTMModel(nn.Module):
    def __init__(self, num_trajectory_points=10, num_lane_features=6, max_vehicles=5):
        super(EnhancedCNNLSTMModel, self).__init__()
        
        # CNN for feature extraction
        self.cnn = models.resnet18(pretrained=True)
        self.cnn = nn.Sequential(*list(self.cnn.children())[:-1])
        
        # LSTM for sequence modeling
        self.lstm_hidden_size = 256
        self.lstm = nn.LSTM(
            input_size=512,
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
            nn.Linear(64, num_trajectory_points * 2)
        )
        
        # Enhanced lane prediction head
        self.lane_head = nn.Sequential(
            nn.Linear(self.lstm_hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_lane_features)
        )
        
        # Vehicle detection head
        self.vehicle_head = nn.Sequential(
            nn.Linear(self.lstm_hidden_size, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, max_vehicles * 6)  # 6 values per vehicle (x1,y1,x2,y2,conf,class)
        )
        
    def forward(self, x):
        batch_size = x.size(0)
        
        # CNN feature extraction
        cnn_features = self.cnn(x)
        cnn_features = cnn_features.view(batch_size, -1)
        
        # Prepare for LSTM
        lstm_input = cnn_features.unsqueeze(1)
        
        # LSTM processing
        lstm_out, _ = self.lstm(lstm_input)
        lstm_features = lstm_out[:, -1, :]
        
        # Predict trajectories, lanes, and vehicles
        trajectory = self.trajectory_head(lstm_features)
        lane_info = self.lane_head(lstm_features)
        vehicle_detections = self.vehicle_head(lstm_features)
        
        return trajectory, lane_info, vehicle_detections

class EnhancedTrajectoryPredictor:
    def __init__(self, model_path=None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = EnhancedCNNLSTMModel().to(self.device)
        
        if model_path and os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            print(f"Model loaded from {model_path}")
        
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.vehicle_classes = ['car', 'truck', 'motorcycle', 'bus']
    
    def predict(self, image_path):
        """Predict trajectory, lane information, and vehicle detections"""
        self.model.eval()
        
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            trajectory, lane_info, vehicle_detections = self.model(image_tensor)
        
        trajectory = trajectory.cpu().numpy()[0]
        lane_info = lane_info.cpu().numpy()[0]
        vehicle_detections = vehicle_detections.cpu().numpy()[0]
        
        return trajectory, lane_info, vehicle_detections
    
    def predict_batch(self, image_paths):
        """Predict for multiple images"""
        results = []
        for image_path in image_paths:
            trajectory, lane_info, vehicle_detections = self.predict(image_path)
            results.append({
                'image_path': image_path,
                'trajectory': trajectory,
                'lane_info': lane_info,
                'vehicle_detections': vehicle_detections
            })
        return results

def train_enhanced_model(image_paths, epochs=30, batch_size=2, learning_rate=0.001):
    """Train the enhanced trajectory prediction model"""
    
    dataset = EnhancedTrajectoryDataset(image_paths, transform=transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ]))
    
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = EnhancedCNNLSTMModel().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch in dataloader:
            images = batch['image'].to(device)
            trajectories = batch['trajectory'].to(device)
            lane_infos = batch['lane_info'].to(device)
            vehicle_detections = batch['vehicle_detections'].to(device)
            
            optimizer.zero_grad()
            
            pred_trajectories, pred_lane_infos, pred_vehicle_detections = model(images)
            
            # Calculate losses
            trajectory_loss = criterion(pred_trajectories, trajectories)
            lane_loss = criterion(pred_lane_infos, lane_infos)
            vehicle_loss = criterion(pred_vehicle_detections, vehicle_detections)
            total_batch_loss = trajectory_loss + lane_loss + vehicle_loss
            
            total_batch_loss.backward()
            optimizer.step()
            
            total_loss += total_batch_loss.item()
        
        scheduler.step()
        
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Loss: {total_loss/len(dataloader):.4f}')
    
    torch.save(model.state_dict(), 'enhanced_trajectory_model.pth')
    print("Enhanced model saved as enhanced_trajectory_model.pth")
    
    return model

def visualize_enhanced_predictions(image_path, trajectory, lane_info, vehicle_detections, output_path):
    """Enhanced visualization with vehicle detection and road lane visualization"""
    
    # Load original image
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Create figure with 3 subplots
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 6))
    
    # Plot 1: Original image with all predictions
    ax1.imshow(image)
    
    # Reshape trajectory to (x, y) pairs
    trajectory_points = trajectory.reshape(-1, 2)
    
    # Scale trajectory points to image coordinates
    h, w = image.shape[:2]
    scaled_trajectory = trajectory_points * np.array([w, h])
    
    # Plot trajectory
    ax1.plot(scaled_trajectory[:, 0], scaled_trajectory[:, 1], 'r-', linewidth=3, label='Predicted Trajectory')
    ax1.scatter(scaled_trajectory[:, 0], scaled_trajectory[:, 1], c='red', s=50)
    
    # Plot vehicle detections
    vehicle_detections = vehicle_detections.reshape(-1, 6)
    colors = ['blue', 'green', 'orange', 'purple']
    
    for i, detection in enumerate(vehicle_detections):
        if detection[5] >= 0:  # Valid detection
            x1, y1, x2, y2, conf, class_id = detection
            if conf > 0.5:  # Only show high confidence detections
                # Scale to image coordinates
                x1_scaled, y1_scaled = x1 * w, y1 * h
                x2_scaled, y2_scaled = x2 * w, y2 * h
                
                # Draw bounding box
                rect = plt.Rectangle((x1_scaled, y1_scaled), x2_scaled-x1_scaled, y2_scaled-y1_scaled,
                                   linewidth=2, edgecolor=colors[int(class_id) % len(colors)], facecolor='none')
                ax1.add_patch(rect)
                
                # Add label
                class_name = ['car', 'truck', 'motorcycle', 'bus'][int(class_id)]
                ax1.text(x1_scaled, y1_scaled-5, f'{class_name} ({conf:.2f})', 
                        color=colors[int(class_id) % len(colors)], fontsize=8, weight='bold')
    
    # Plot lane boundaries as road visualization
    left_lane_x = lane_info[0] * w
    right_lane_x = lane_info[1] * w
    road_center_x = lane_info[4] * w
    
    # Create road visualization
    y_points = np.linspace(0, h, 20)
    
    # Draw road surface (shaded area)
    road_left = left_lane_x - 50  # Extend beyond lane
    road_right = right_lane_x + 50
    ax1.fill_betweenx(y_points, road_left, road_right, alpha=0.3, color='gray', label='Road Surface')
    
    # Draw lane lines
    ax1.plot([left_lane_x] * len(y_points), y_points, 'w-', linewidth=3, label='Left Lane')
    ax1.plot([right_lane_x] * len(y_points), y_points, 'w-', linewidth=3, label='Right Lane')
    
    # Draw center line if available
    if lane_info[4] > 0:
        ax1.plot([road_center_x] * len(y_points), y_points, 'y--', linewidth=2, label='Road Center')
    
    ax1.set_title('Enhanced Prediction: Trajectory, Vehicles & Road')
    ax1.legend()
    ax1.axis('off')
    
    # Plot 2: Road visualization only
    ax2.imshow(image)
    
    # Create detailed road visualization
    y_road = np.linspace(0, h, 30)
    
    # Road surface with perspective
    road_width = right_lane_x - left_lane_x
    for i, y in enumerate(y_road):
        # Perspective effect: road gets wider closer to camera
        perspective_factor = 1 + (i / len(y_road)) * 0.5
        current_road_width = road_width * perspective_factor
        
        left_edge = left_lane_x - (current_road_width - road_width) / 2
        right_edge = right_lane_x + (current_road_width - road_width) / 2
        
        # Draw road surface
        ax2.plot([left_edge, right_edge], [y, y], color='gray', linewidth=2, alpha=0.7)
    
    # Lane markings with dashed lines
    for i in range(0, len(y_road), 3):
        if i < len(y_road):
            y = y_road[i]
            ax2.plot([left_lane_x, left_lane_x], [y, y+10], 'w-', linewidth=2)
            ax2.plot([right_lane_x, right_lane_x], [y, y+10], 'w-', linewidth=2)
    
    ax2.set_title('Road Lane Detection')
    ax2.axis('off')
    
    # Plot 3: Trajectory and vehicle analysis
    ax3.plot(trajectory_points[:, 0], trajectory_points[:, 1], 'ro-', linewidth=2, markersize=8)
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)
    ax3.set_xlabel('Normalized X')
    ax3.set_ylabel('Normalized Y')
    ax3.set_title('Trajectory Analysis')
    ax3.grid(True)
    
    # Add information text
    info_text = f'Lane Width: {lane_info[2]:.3f}\nConfidence: {lane_info[3]:.3f}\nRoad Center: {lane_info[4]:.3f}\nCurvature: {lane_info[5]:.3f}'
    ax3.text(0.02, 0.98, info_text, transform=ax3.transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

def main():
    """Main function to run the enhanced trajectory prediction pipeline"""
    
    # Create output directory
    output_dir = "enhanced_trajectory_output"
    os.makedirs(output_dir, exist_ok=True)
    
    # Get all image paths
    image_dir = "test_images"
    image_paths = [os.path.join(image_dir, f) for f in os.listdir(image_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
    
    print(f"Found {len(image_paths)} images for training")
    
    # Train the enhanced model
    print("Training the enhanced trajectory prediction model...")
    model = train_enhanced_model(image_paths, epochs=30, batch_size=2)
    
    # Create predictor with trained model
    predictor = EnhancedTrajectoryPredictor('enhanced_trajectory_model.pth')
    
    # Make predictions on all test images
    print("Making enhanced predictions on test images...")
    results = predictor.predict_batch(image_paths)
    
    # Save results and create visualizations
    all_results = []
    
    for i, result in enumerate(results):
        image_path = result['image_path']
        trajectory = result['trajectory']
        lane_info = result['lane_info']
        vehicle_detections = result['vehicle_detections']
        
        # Create enhanced visualization
        output_path = os.path.join(output_dir, f'enhanced_prediction_{i+1}.png')
        visualize_enhanced_predictions(image_path, trajectory, lane_info, vehicle_detections, output_path)
        
        # Save numerical results
        result_data = {
            'image_name': os.path.basename(image_path),
            'trajectory': trajectory.tolist(),
            'lane_info': {
                'left_lane_x': float(lane_info[0]),
                'right_lane_x': float(lane_info[1]),
                'lane_width': float(lane_info[2]),
                'confidence': float(lane_info[3]),
                'road_center_x': float(lane_info[4]),
                'curvature': float(lane_info[5])
            },
            'vehicle_detections': vehicle_detections.tolist()
        }
        all_results.append(result_data)
        
        print(f"Processed {os.path.basename(image_path)}")
    
    # Save all results to JSON
    with open(os.path.join(output_dir, 'enhanced_predictions.json'), 'w') as f:
        json.dump(all_results, f, indent=2)
    
    # Create enhanced summary report
    with open(os.path.join(output_dir, 'enhanced_summary_report.txt'), 'w') as f:
        f.write("Enhanced Trajectory Prediction Model Results\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Total images processed: {len(results)}\n")
        f.write(f"Model architecture: Enhanced CNN (ResNet18) + LSTM + Multi-task Heads\n")
        f.write(f"Features:\n")
        f.write(f"- Vehicle detection with bounding boxes\n")
        f.write(f"- Road lane detection with surface visualization\n")
        f.write(f"- Trajectory prediction\n")
        f.write(f"- Road curvature analysis\n\n")
        
        f.write(f"Output files:\n")
        f.write(f"- enhanced_predictions.json: Detailed numerical results\n")
        f.write(f"- enhanced_prediction_*.png: Enhanced visualization images\n")
        f.write(f"- enhanced_summary_report.txt: This report\n\n")
        
        # Calculate statistics
        avg_lane_width = np.mean([r['lane_info']['lane_width'] for r in all_results])
        avg_confidence = np.mean([r['lane_info']['confidence'] for r in all_results])
        avg_curvature = np.mean([r['lane_info']['curvature'] for r in all_results])
        
        f.write(f"Average lane width: {avg_lane_width:.3f}\n")
        f.write(f"Average prediction confidence: {avg_confidence:.3f}\n")
        f.write(f"Average road curvature: {avg_curvature:.3f}\n")
    
    print(f"\nAll enhanced results saved to '{output_dir}' folder!")
    print(f"Generated files:")
    print(f"- {len(results)} enhanced prediction visualization images")
    print(f"- enhanced_predictions.json (detailed results)")
    print(f"- enhanced_summary_report.txt (summary report)")

if __name__ == "__main__":
    main() 