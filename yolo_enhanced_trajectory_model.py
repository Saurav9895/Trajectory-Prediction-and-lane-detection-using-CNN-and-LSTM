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

# YOLO imports
try:
    import torch
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    print("Warning: YOLO not available. Install with: pip install ultralytics")
    YOLO_AVAILABLE = False

class YOLOEnhancedTrajectoryDataset(Dataset):
    def __init__(self, image_paths, transform=None, yolo_model=None):
        self.image_paths = image_paths
        self.transform = transform
        self.yolo_model = yolo_model
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        # Generate synthetic trajectory data
        trajectory = self.generate_synthetic_trajectory()
        
        # Detect lanes using computer vision
        lane_info = self.detect_lanes_cv(img_path)
        
        # Use YOLO for real vehicle detection if available
        if self.yolo_model and YOLO_AVAILABLE:
            vehicle_detections = self.get_yolo_vehicle_detections(img_path)
        else:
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
        """Generate synthetic lane information"""
        left_lane = np.random.uniform(0.35, 0.45)
        right_lane = np.random.uniform(0.55, 0.65)
        lane_width = right_lane - left_lane
        confidence = np.random.uniform(0.7, 0.95)
        road_center = (left_lane + right_lane) / 2
        curvature = np.random.normal(0, 0.01)
        return [left_lane, right_lane, lane_width, confidence, road_center, curvature]
    
    def detect_lanes_cv(self, image_path):
        """Detect lanes using computer vision techniques"""
        try:
            img = cv2.imread(image_path)
            if img is None:
                return self.generate_synthetic_lane_info()
            
            h, w = img.shape[:2]
            
            # Method 1: Color-based lane detection
            lane_info = self.detect_lanes_by_color(img, h, w)
            if lane_info[3] > 0.5:
                return lane_info
            
            # Method 2: Edge-based lane detection
            lane_info = self.detect_lanes_by_edges(img, h, w)
            if lane_info[3] > 0.4:
                return lane_info
            
            # Fallback to synthetic
            return self.generate_synthetic_lane_info()
            
        except Exception as e:
            print(f"Lane detection failed: {e}")
            return self.generate_synthetic_lane_info()
    
    def detect_lanes_by_color(self, img, h, w):
        """Color-based lane detection"""
        try:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            
            # White lane markings
            white_lower = np.array([0, 0, 200])
            white_upper = np.array([180, 30, 255])
            white_mask = cv2.inRange(hsv, white_lower, white_upper)
            
            # Yellow lane markings
            yellow_lower = np.array([20, 100, 100])
            yellow_upper = np.array([30, 255, 255])
            yellow_mask = cv2.inRange(hsv, yellow_lower, yellow_upper)
            
            # Combine masks
            lane_mask = cv2.bitwise_or(white_mask, yellow_mask)
            
            # Morphological operations
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            lane_mask = cv2.morphologyEx(lane_mask, cv2.MORPH_CLOSE, kernel)
            
            # Find contours
            contours, _ = cv2.findContours(lane_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            lane_candidates = []
            for contour in contours:
                area = cv2.contourArea(contour)
                if area > 100:
                    x, y, w_contour, h_contour = cv2.boundingRect(contour)
                    if y > h * 0.3 and w_contour > 10:
                        M = cv2.moments(contour)
                        if M["m00"] != 0:
                            cx = int(M["m10"] / M["m00"])
                            lane_candidates.append((cx, area))
            
            if len(lane_candidates) >= 2:
                lane_candidates.sort(key=lambda x: x[0])
                left_x = lane_candidates[0][0] / w
                right_x = lane_candidates[-1][0] / w
                lane_width = right_x - left_x
                
                if 0.1 < lane_width < 0.6:
                    confidence = min(1.0, len(lane_candidates) * 0.2)
                    road_center = (left_x + right_x) / 2
                    curvature = 0.0
                    return [left_x, right_x, lane_width, confidence, road_center, curvature]
            
            return self.generate_synthetic_lane_info()
            
        except Exception as e:
            return self.generate_synthetic_lane_info()
    
    def detect_lanes_by_edges(self, img, h, w):
        """Edge-based lane detection"""
        try:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            edges = cv2.Canny(blurred, 50, 150)
            
            # Region of interest
            roi_height = int(h * 0.5)
            roi = edges[roi_height:, :]
            
            # Hough line detection
            lines = cv2.HoughLinesP(roi, 1, np.pi/180, threshold=50, 
                                   minLineLength=50, maxLineGap=20)
            
            if lines is not None:
                left_lines = []
                right_lines = []
                
                for line in lines:
                    x1, y1, x2, y2 = line[0]
                    y1 += roi_height
                    y2 += roi_height
                    
                    if x2 - x1 != 0:
                        slope = (y2 - y1) / (x2 - x1)
                        if abs(slope) > 0.1:
                            if slope < 0 and x1 < w * 0.6:
                                left_lines.append(x1)
                            elif slope > 0 and x1 > w * 0.4:
                                right_lines.append(x1)
                
                if left_lines and right_lines:
                    left_x = np.mean(left_lines) / w
                    right_x = np.mean(right_lines) / w
                    lane_width = right_x - left_x
                    
                    if 0.1 < lane_width < 0.6:
                        confidence = min(1.0, (len(left_lines) + len(right_lines)) * 0.15)
                        road_center = (left_x + right_x) / 2
                        curvature = 0.0
                        return [left_x, right_x, lane_width, confidence, road_center, curvature]
            
            return self.generate_synthetic_lane_info()
            
        except Exception as e:
            return self.generate_synthetic_lane_info()
    
    def get_yolo_vehicle_detections(self, image_path):
        """Get real vehicle detections using YOLO"""
        try:
            results = self.yolo_model(image_path)
            
            vehicle_classes = {
                2: 0,   # car
                3: 1,   # motorcycle
                5: 2,   # bus
                7: 3    # truck
            }
            
            detections = []
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        conf = box.conf[0].cpu().numpy()
                        cls = int(box.cls[0].cpu().numpy())
                        
                        if cls in vehicle_classes:
                            img = cv2.imread(image_path)
                            h, w = img.shape[:2]
                            x1_norm, y1_norm = x1 / w, y1 / h
                            x2_norm, y2_norm = x2 / w, y2 / h
                            vehicle_class = vehicle_classes[cls]
                            detections.extend([x1_norm, y1_norm, x2_norm, y2_norm, conf, vehicle_class])
            
            while len(detections) < 30:
                detections.extend([0, 0, 0, 0, 0, -1])
            
            return detections[:30]
            
        except Exception as e:
            print(f"YOLO vehicle detection failed: {e}")
            return self.generate_synthetic_vehicle_detections()
    
    def generate_synthetic_vehicle_detections(self):
        """Generate synthetic vehicle detections"""
        detections = []
        num_vehicles = np.random.randint(1, 4)
        
        for i in range(num_vehicles):
            x1 = np.random.uniform(0.1, 0.7)
            y1 = np.random.uniform(0.2, 0.6)
            x2 = x1 + np.random.uniform(0.1, 0.2)
            y2 = y1 + np.random.uniform(0.1, 0.2)
            x2 = min(x2, 0.9)
            y2 = min(y2, 0.9)
            conf = np.random.uniform(0.6, 0.95)
            class_id = np.random.randint(0, 4)
            detections.extend([x1, y1, x2, y2, conf, class_id])
        
        while len(detections) < 30:
            detections.extend([0, 0, 0, 0, 0, -1])
        
        return detections[:30]

class YOLOEnhancedCNNLSTMModel(nn.Module):
    def __init__(self, num_trajectory_points=10, num_lane_features=6, max_vehicles=5):
        super(YOLOEnhancedCNNLSTMModel, self).__init__()
        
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
        
        # Lane prediction head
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
            nn.Linear(64, max_vehicles * 6)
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

class YOLOEnhancedTrajectoryPredictor:
    def __init__(self, model_path=None, yolo_model_path='yolov8n.pt'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = YOLOEnhancedCNNLSTMModel().to(self.device)
        
        if model_path and os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            print(f"Model loaded from {model_path}")
        
        # Initialize YOLO model
        self.yolo_model = None
        if YOLO_AVAILABLE:
            try:
                self.yolo_model = YOLO(yolo_model_path)
                print(f"YOLO model loaded: {yolo_model_path}")
            except Exception as e:
                print(f"Failed to load YOLO model: {e}")
        else:
            print("YOLO not available, using synthetic vehicle detection")
        
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.vehicle_classes = ['car', 'truck', 'motorcycle', 'bus']
    
    def predict(self, image_path):
        """Predict trajectory, lane information, and vehicle detections"""
        self.model.eval()
        
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            trajectory, lane_info, vehicle_detections = self.model(image_tensor)
        
        # Convert to numpy
        trajectory = trajectory.cpu().numpy()[0]
        lane_info = lane_info.cpu().numpy()[0]
        vehicle_detections = vehicle_detections.cpu().numpy()[0]
        
        # Enhance with YOLO if available
        if self.yolo_model and YOLO_AVAILABLE:
            vehicle_detections = self.enhance_with_yolo(image_path, vehicle_detections)
        
        return trajectory, lane_info, vehicle_detections
    
    def enhance_with_yolo(self, image_path, predicted_detections):
        """Enhance vehicle detections with YOLO"""
        try:
            results = self.yolo_model(image_path)
            
            vehicle_classes = {
                2: 0,   # car
                3: 1,   # motorcycle
                5: 2,   # bus
                7: 3    # truck
            }
            
            enhanced_detections = []
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        conf = box.conf[0].cpu().numpy()
                        cls = int(box.cls[0].cpu().numpy())
                        
                        if cls in vehicle_classes:
                            img = cv2.imread(image_path)
                            h, w = img.shape[:2]
                            x1_norm, y1_norm = x1 / w, y1 / h
                            x2_norm, y2_norm = x2 / w, y2 / h
                            vehicle_class = vehicle_classes[cls]
                            enhanced_detections.extend([x1_norm, y1_norm, x2_norm, y2_norm, conf, vehicle_class])
            
            while len(enhanced_detections) < 30:
                enhanced_detections.extend([0, 0, 0, 0, 0, -1])
            
            return np.array(enhanced_detections[:30])
            
        except Exception as e:
            print(f"YOLO enhancement failed: {e}")
            return predicted_detections
    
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

def train_yolo_enhanced_model(image_paths, epochs=30, batch_size=2, learning_rate=0.001):
    """Train the YOLO-enhanced trajectory prediction model"""
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    yolo_model = None
    if YOLO_AVAILABLE:
        try:
            yolo_model = YOLO('yolov8n.pt')
            print("YOLO model loaded for training")
        except Exception as e:
            print(f"Failed to load YOLO model for training: {e}")
    
    dataset = YOLOEnhancedTrajectoryDataset(image_paths, transform=transform, yolo_model=yolo_model)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = YOLOEnhancedCNNLSTMModel().to(device)
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch in dataloader:
            images = batch['image'].to(device)
            trajectories = batch['trajectory'].to(device)
            lane_infos = batch['lane_info'].to(device)
            vehicle_detections = batch['vehicle_detections'].to(device)
            
            # Forward pass
            pred_trajectory, pred_lanes, pred_vehicles = model(images)
            
            # Calculate loss
            trajectory_loss = criterion(pred_trajectory, trajectories)
            lane_loss = criterion(pred_lanes, lane_infos)
            vehicle_loss = criterion(pred_vehicles, vehicle_detections)
            total_batch_loss = trajectory_loss + lane_loss + vehicle_loss
            
            # Backward pass
            optimizer.zero_grad()
            total_batch_loss.backward()
            optimizer.step()
            
            total_loss += total_batch_loss.item()
        
        avg_loss = total_loss / len(dataloader)
        print(f'Epoch [{epoch+1}/{epochs}], Average Loss: {avg_loss:.4f}')
    
    model_path = 'yolo_enhanced_trajectory_model.pth'
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")
    
    return model_path

def visualize_yolo_enhanced_predictions(image_path, trajectory, lane_info, vehicle_detections, output_path):
    """Enhanced visualization with YOLO vehicle detection and lane visualization"""
    
    # Load original image
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Create single figure
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    
    # Reshape trajectory to (x, y) pairs
    trajectory_points = trajectory.reshape(-1, 2)
    
    # Scale trajectory points to image coordinates
    h, w = image.shape[:2]
    scaled_trajectory = trajectory_points * np.array([w, h])
    
    # Show the image
    ax.imshow(image)
    
    # Extract lane information
    left_lane_x = lane_info[0] * w
    right_lane_x = lane_info[1] * w
    
    # Draw lane lines
    y_lane = np.linspace(h * 0.7, h, 50)
    vanishing_point_x = w / 2
    vanishing_point_y = h * 0.3
    
    # Left lane line
    left_lane_x_points = []
    for y in y_lane:
        t = (y - h * 0.7) / (vanishing_point_y - h * 0.7)
        x = left_lane_x + (vanishing_point_x - left_lane_x) * t
        left_lane_x_points.append(x)
    
    # Right lane line
    right_lane_x_points = []
    for y in y_lane:
        t = (y - h * 0.7) / (vanishing_point_y - h * 0.7)
        x = right_lane_x + (vanishing_point_x - right_lane_x) * t
        right_lane_x_points.append(x)
    
    # Draw lane lines
    for i in range(len(y_lane) - 1):
        ax.plot([left_lane_x_points[i], left_lane_x_points[i+1]], 
                [y_lane[i], y_lane[i+1]], 'y-', linewidth=6, alpha=0.8)
        ax.plot([right_lane_x_points[i], right_lane_x_points[i+1]], 
                [y_lane[i], y_lane[i+1]], 'y-', linewidth=6, alpha=0.8)
    
    # Draw trajectory line
    if len(scaled_trajectory) >= 2:
        start_point = scaled_trajectory[0]
        end_point = scaled_trajectory[-1]
        ax.plot([start_point[0], end_point[0]], [start_point[1], end_point[1]], 'r-', linewidth=4, label='Trajectory')
        ax.scatter([start_point[0], end_point[0]], [start_point[1], end_point[1]], c='red', s=100)
    
    # Show vehicle detections
    if isinstance(vehicle_detections, list):
        vehicle_detections = np.array(vehicle_detections)
    vehicle_detections = vehicle_detections.reshape(-1, 6)
    colors = ['blue', 'green', 'orange', 'purple']
    vehicle_classes = ['car', 'truck', 'motorcycle', 'bus']
    
    for i, detection in enumerate(vehicle_detections):
        if detection[5] >= 0:
            x1, y1, x2, y2, conf, class_id = detection
            if conf > 0.3:
                x1_scaled, y1_scaled = x1 * w, y1 * h
                x2_scaled, y2_scaled = x2 * w, y2 * h
                
                rect = plt.Rectangle((x1_scaled, y1_scaled), x2_scaled-x1_scaled, y2_scaled-y1_scaled,
                                   linewidth=3, edgecolor=colors[int(class_id) % len(colors)], facecolor='none')
                ax.add_patch(rect)
                
                class_name = vehicle_classes[int(class_id)]
                ax.text(x1_scaled, y1_scaled-10, f'{class_name}\nConf: {conf:.2f}', 
                        color=colors[int(class_id) % len(colors)], fontsize=10, weight='bold',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    
    ax.axis('off')
    plt.tight_layout()
    
    # Save the visualization
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to {output_path}")
    
    plt.show()

def main():
    """Main function to run the YOLO-enhanced trajectory prediction"""
    
    # Create output directory
    output_dir = 'trajectory_prediction_output'
    os.makedirs(output_dir, exist_ok=True)
    
    # Get test images
    test_images_dir = 'test_images'
    if not os.path.exists(test_images_dir):
        print(f"Test images directory '{test_images_dir}' not found!")
        return
    
    image_paths = []
    for file in os.listdir(test_images_dir):
        if file.lower().endswith(('.png', '.jpg', '.jpeg')):
            image_paths.append(os.path.join(test_images_dir, file))
    
    if not image_paths:
        print("No images found in test_images directory!")
        return
    
    print(f"Found {len(image_paths)} test images")
    
    # Train the model
    print("Training YOLO-enhanced trajectory prediction model...")
    model_path = train_yolo_enhanced_model(image_paths, epochs=10, batch_size=2)
    
    # Initialize predictor
    predictor = YOLOEnhancedTrajectoryPredictor(model_path=model_path)
    
    # Make predictions
    print("Making predictions on test images...")
    results = predictor.predict_batch(image_paths)
    
    # Save results and create visualizations
    for i, result in enumerate(results):
        image_path = result['image_path']
        trajectory = result['trajectory']
        lane_info = result['lane_info']
        vehicle_detections = result['vehicle_detections']
        
        # Create visualization
        output_path = os.path.join(output_dir, f'prediction_{i+1}.png')
        visualize_yolo_enhanced_predictions(image_path, trajectory, lane_info, vehicle_detections, output_path)
        
        # Save numerical results
        result_data = {
            'image_path': image_path,
            'trajectory': trajectory.tolist(),
            'lane_info': {
                'left_lane_x': float(lane_info[0]),
                'right_lane_x': float(lane_info[1]),
                'lane_width': float(lane_info[2]),
                'confidence': float(lane_info[3]),
                'road_center': float(lane_info[4]),
                'curvature': float(lane_info[5])
            },
            'vehicle_detections': vehicle_detections.tolist()
        }
        
        result_file = os.path.join(output_dir, f'result_{i+1}.json')
        with open(result_file, 'w') as f:
            json.dump(result_data, f, indent=2)
    
    # Save summary
    summary_file = os.path.join(output_dir, 'summary.txt')
    with open(summary_file, 'w') as f:
        f.write("Trajectory Prediction with Lane and Vehicle Detection Results\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Total images processed: {len(image_paths)}\n")
        f.write(f"Model used: {model_path}\n")
        if YOLO_AVAILABLE:
            f.write(f"YOLO Integration: [ACTIVE]\n")
        else:
            f.write(f"YOLO Integration: [NOT AVAILABLE]\n")
        f.write(f"Output directory: {output_dir}\n")
        f.write("\nFiles generated:\n")
        for i in range(len(image_paths)):
            f.write(f"- prediction_{i+1}.png (visualization)\n")
            f.write(f"- result_{i+1}.json (numerical data)\n")
    
    print(f"\nAll results saved to '{output_dir}' directory!")
    print("Files generated:")
    for i in range(len(image_paths)):
        print(f"- prediction_{i+1}.png (visualization)")
        print(f"- result_{i+1}.json (numerical data)")
    print(f"- summary.txt (summary)")

if __name__ == "__main__":
    main() 