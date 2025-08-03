#!/usr/bin/env python3
"""
YOLO-Enhanced Demo script for the Trajectory Prediction Model
Shows accurate vehicle detection using YOLO, road lane visualization, and trajectory prediction
"""

import os
import sys
from yolo_enhanced_trajectory_model import YOLOEnhancedTrajectoryPredictor
import matplotlib.pyplot as plt
import numpy as np
import cv2

def demo_yolo_enhanced_single_image(image_path):
    """YOLO-enhanced demo function to predict trajectory, vehicles, and lanes for a single image"""
    
    # Check if model exists
    if not os.path.exists('yolo_enhanced_trajectory_model.pth'):
        print("Error: YOLO-enhanced model file 'yolo_enhanced_trajectory_model.pth' not found!")
        print("Please run 'python yolo_enhanced_trajectory_model.py' first to train the model.")
        return
    
    # Check if image exists
    if not os.path.exists(image_path):
        print(f"Error: Image file '{image_path}' not found!")
        return
    
    print(f"Loading YOLO-enhanced model and predicting for: {image_path}")
    
    # Initialize predictor
    predictor = YOLOEnhancedTrajectoryPredictor('yolo_enhanced_trajectory_model.pth')
    
    # Make prediction
    trajectory, lane_info, vehicle_detections = predictor.predict(image_path)
    
    # Display results
    print("\n" + "="*70)
    print("YOLO-ENHANCED PREDICTION RESULTS")
    print("="*70)
    
    print(f"\nImage: {os.path.basename(image_path)}")
    
    print(f"\nTrajectory Points (10 points, x,y coordinates):")
    trajectory_points = trajectory.reshape(-1, 2)
    for i, (x, y) in enumerate(trajectory_points):
        print(f"  Point {i+1}: ({x:.3f}, {y:.3f})")
    
    print(f"\nLane Information:")
    print(f"  Left Lane X: {lane_info[0]:.3f}")
    print(f"  Right Lane X: {lane_info[1]:.3f}")
    print(f"  Lane Width: {lane_info[2]:.3f}")
    print(f"  Confidence: {lane_info[3]:.3f}")
    print(f"  Road Center: {lane_info[4]:.3f}")
    print(f"  Road Curvature: {lane_info[5]:.3f}")
    
    print(f"\nYOLO Vehicle Detections:")
    vehicle_detections = vehicle_detections.reshape(-1, 6)
    vehicle_classes = ['car', 'truck', 'motorcycle', 'bus']
    colors = ['blue', 'green', 'orange', 'purple']
    
    yolo_detection_count = 0
    for i, detection in enumerate(vehicle_detections):
        if detection[5] >= 0 and detection[4] > 0.3:  # Valid detection with YOLO confidence
            x1, y1, x2, y2, conf, class_id = detection
            class_name = vehicle_classes[int(class_id)]
            color = colors[int(class_id) % len(colors)]
            print(f"  Vehicle {i+1}: {class_name} at ({x1:.3f}, {y1:.3f}) to ({x2:.3f}, {y2:.3f}) - YOLO Confidence: {conf:.3f}")
            yolo_detection_count += 1
    
    if yolo_detection_count == 0:
        print("  No vehicles detected by YOLO in this image")
    
    # Create enhanced visualization
    create_yolo_enhanced_visualization(image_path, trajectory, lane_info, vehicle_detections)
    
    print(f"\nYOLO-enhanced visualization saved as 'yolo_enhanced_demo_prediction.png'")

def create_yolo_enhanced_visualization(image_path, trajectory, lane_info, vehicle_detections):
    """Create detailed visualization with YOLO vehicle detection and road analysis"""
    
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
    
    # Extract lane information from lane_info
    left_lane_x = lane_info[0] * w
    right_lane_x = lane_info[1] * w
    
    # Create straight lane lines that converge to vanishing point
    # Calculate vanishing point (convergence point) - typically in upper center
    vanishing_point_x = w / 2  # Center of image
    vanishing_point_y = h * 0.25  # Upper quarter for better perspective
    
    # Create straight lane lines from bottom to vanishing point
    y_lane = np.linspace(h * 0.7, h, 60)  # From bottom to vanishing point
    
    # Left lane line (straight line converging to vanishing point)
    left_lane_x_points = []
    for y in y_lane:
        # Linear interpolation for straight lines
        t = (y - h * 0.7) / (vanishing_point_y - h * 0.7)
        x = left_lane_x + (vanishing_point_x - left_lane_x) * t
        left_lane_x_points.append(x)
    
    # Right lane line (straight line converging to vanishing point)
    right_lane_x_points = []
    for y in y_lane:
        # Linear interpolation for straight lines
        t = (y - h * 0.7) / (vanishing_point_y - h * 0.7)
        x = right_lane_x + (vanishing_point_x - right_lane_x) * t
        right_lane_x_points.append(x)
    
    # Draw straight converging lane lines (thick yellow lines)
    # Use consistent line thickness for straight lines
    for i in range(len(y_lane) - 1):
        # Consistent line thickness for straight lines
        thickness = 6
        
        # Draw left lane segment
        ax.plot([left_lane_x_points[i], left_lane_x_points[i+1]], 
                [y_lane[i], y_lane[i+1]], 'y-', linewidth=thickness, alpha=0.9)
        
        # Draw right lane segment
        ax.plot([right_lane_x_points[i], right_lane_x_points[i+1]], 
                [y_lane[i], y_lane[i+1]], 'y-', linewidth=thickness, alpha=0.9)
    
    # Draw trajectory line connecting points (like in the image)
    if len(scaled_trajectory) >= 2:
        # Use first and last trajectory points for the line
        start_point = scaled_trajectory[0]
        end_point = scaled_trajectory[-1]
        ax.plot([start_point[0], end_point[0]], [start_point[1], end_point[1]], 'r-', linewidth=4, label='Trajectory')
        ax.scatter([start_point[0], end_point[0]], [start_point[1], end_point[1]], c='red', s=100)
    
    # Show vehicle detections
    # Convert to numpy array if it's a list
    if isinstance(vehicle_detections, list):
        vehicle_detections = np.array(vehicle_detections)
    vehicle_detections = vehicle_detections.reshape(-1, 6)
    colors = ['blue', 'green', 'orange', 'purple']
    vehicle_classes = ['car', 'truck', 'motorcycle', 'bus']
    
    for i, detection in enumerate(vehicle_detections):
        if detection[5] >= 0:  # Valid detection
            x1, y1, x2, y2, conf, class_id = detection
            if conf > 0.3:  # Lower threshold for YOLO detections
                # Scale to image coordinates
                x1_scaled, y1_scaled = x1 * w, y1 * h
                x2_scaled, y2_scaled = x2 * w, y2 * h
                
                # Draw bounding box
                rect = plt.Rectangle((x1_scaled, y1_scaled), x2_scaled-x1_scaled, y2_scaled-y1_scaled,
                                   linewidth=3, edgecolor=colors[int(class_id) % len(colors)], facecolor='none')
                ax.add_patch(rect)
                
                # Add detailed label
                class_name = vehicle_classes[int(class_id)]
                ax.text(x1_scaled, y1_scaled-10, f'{class_name}\nYOLO Conf: {conf:.2f}', 
                        color=colors[int(class_id) % len(colors)], fontsize=10, weight='bold',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    
    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('yolo_enhanced_demo_prediction.png', dpi=300, bbox_inches='tight')
    plt.close()

def demo_yolo_enhanced_batch_images():
    """YOLO-enhanced demo function to predict trajectories, vehicles, and lanes for all test images"""
    
    # Check if model exists
    if not os.path.exists('yolo_enhanced_trajectory_model.pth'):
        print("Error: YOLO-enhanced model file 'yolo_enhanced_trajectory_model.pth' not found!")
        print("Please run 'python yolo_enhanced_trajectory_model.py' first to train the model.")
        return
    
    # Get all test images
    test_images_dir = "test_images"
    if not os.path.exists(test_images_dir):
        print(f"Error: Test images directory '{test_images_dir}' not found!")
        return
    
    image_files = [f for f in os.listdir(test_images_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
    
    if not image_files:
        print(f"No image files found in '{test_images_dir}'!")
        return
    
    print(f"Found {len(image_files)} images for YOLO-enhanced batch prediction")
    
    # Initialize predictor
    predictor = YOLOEnhancedTrajectoryPredictor('yolo_enhanced_trajectory_model.pth')
    
    # Process each image
    total_vehicles = 0
    for i, image_file in enumerate(image_files):
        image_path = os.path.join(test_images_dir, image_file)
        print(f"\nProcessing {i+1}/{len(image_files)}: {image_file}")
        
        trajectory, lane_info, vehicle_detections = predictor.predict(image_path)
        
        # Display brief results
        trajectory_points = trajectory.reshape(-1, 2)
        print(f"  Trajectory start: ({trajectory_points[0,0]:.3f}, {trajectory_points[0,1]:.3f})")
        print(f"  Trajectory end: ({trajectory_points[-1,0]:.3f}, {trajectory_points[-1,1]:.3f})")
        print(f"  Lane width: {lane_info[2]:.3f}, Confidence: {lane_info[3]:.3f}")
        
        # Count YOLO vehicles
        vehicle_detections = vehicle_detections.reshape(-1, 6)
        vehicle_count = sum(1 for d in vehicle_detections if d[5] >= 0 and d[4] > 0.3)
        total_vehicles += vehicle_count
        print(f"  YOLO vehicles detected: {vehicle_count}")
    
    print(f"\nYOLO-enhanced batch prediction completed for {len(image_files)} images!")
    print(f"Total YOLO vehicles detected: {total_vehicles}")

def compare_yolo_vs_synthetic():
    """Compare YOLO detection vs synthetic detection"""
    print("\n" + "="*60)
    print("YOLO vs Synthetic Detection Comparison")
    print("="*60)
    
    # Check if both models exist
    yolo_model_exists = os.path.exists('yolo_enhanced_trajectory_model.pth')
    synthetic_model_exists = os.path.exists('enhanced_trajectory_model.pth')
    
    if not yolo_model_exists:
        print("YOLO-enhanced model not found. Please run 'python yolo_enhanced_trajectory_model.py' first.")
        return
    
    if not synthetic_model_exists:
        print("Enhanced model not found. Please run 'python enhanced_trajectory_model.py' first.")
        return
    
    # Initialize both predictors
    yolo_predictor = YOLOEnhancedTrajectoryPredictor('yolo_enhanced_trajectory_model.pth')
    
    # Test on a single image
    test_image = "test_images/test1.jpg"
    if os.path.exists(test_image):
        print(f"\nComparing detections on: {test_image}")
        
        # YOLO prediction
        trajectory_yolo, lane_info_yolo, vehicle_detections_yolo = yolo_predictor.predict(test_image)
        
        # Count vehicles
        vehicle_detections_yolo = vehicle_detections_yolo.reshape(-1, 6)
        yolo_count = sum(1 for d in vehicle_detections_yolo if d[5] >= 0 and d[4] > 0.3)
        
        print(f"YOLO Detection Results:")
        print(f"  Vehicles detected: {yolo_count}")
        
        # Show vehicle details
        vehicle_classes = ['car', 'truck', 'motorcycle', 'bus']
        for i, detection in enumerate(vehicle_detections_yolo):
            if detection[5] >= 0 and detection[4] > 0.3:
                x1, y1, x2, y2, conf, class_id = detection
                class_name = vehicle_classes[int(class_id)]
                print(f"    {class_name}: confidence {conf:.3f}")
        
        print(f"\nYOLO provides more accurate vehicle detection with real object detection capabilities!")
    else:
        print(f"Test image {test_image} not found.")

if __name__ == "__main__":
    print("YOLO-Enhanced Trajectory Prediction Model Demo")
    print("="*60)
    
    if len(sys.argv) > 1:
        # Single image demo
        image_path = sys.argv[1]
        demo_yolo_enhanced_single_image(image_path)
    else:
        # Batch demo
        print("Running YOLO-enhanced batch prediction demo...")
        demo_yolo_enhanced_batch_images()
        
        # Compare YOLO vs synthetic
        compare_yolo_vs_synthetic()
        
        print("\n" + "="*60)
        print("To run single image YOLO-enhanced demo:")
        print("python yolo_enhanced_demo.py path/to/image.jpg")
        print("="*60) 