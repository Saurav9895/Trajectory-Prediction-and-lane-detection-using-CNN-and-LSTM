#!/usr/bin/env python3
"""
Enhanced Demo script for the Trajectory Prediction Model
Shows vehicle detection, road lane visualization, and trajectory prediction
"""

import os
import sys
from enhanced_trajectory_model import EnhancedTrajectoryPredictor
import matplotlib.pyplot as plt
import numpy as np
import cv2

def demo_enhanced_single_image(image_path):
    """Enhanced demo function to predict trajectory, vehicles, and lanes for a single image"""
    
    # Check if model exists
    if not os.path.exists('enhanced_trajectory_model.pth'):
        print("Error: Enhanced model file 'enhanced_trajectory_model.pth' not found!")
        print("Please run 'python enhanced_trajectory_model.py' first to train the model.")
        return
    
    # Check if image exists
    if not os.path.exists(image_path):
        print(f"Error: Image file '{image_path}' not found!")
        return
    
    print(f"Loading enhanced model and predicting for: {image_path}")
    
    # Initialize predictor
    predictor = EnhancedTrajectoryPredictor('enhanced_trajectory_model.pth')
    
    # Make prediction
    trajectory, lane_info, vehicle_detections = predictor.predict(image_path)
    
    # Display results
    print("\n" + "="*60)
    print("ENHANCED PREDICTION RESULTS")
    print("="*60)
    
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
    
    print(f"\nVehicle Detections:")
    vehicle_detections = vehicle_detections.reshape(-1, 6)
    vehicle_classes = ['car', 'truck', 'motorcycle', 'bus']
    colors = ['blue', 'green', 'orange', 'purple']
    
    for i, detection in enumerate(vehicle_detections):
        if detection[5] >= 0 and detection[4] > 0.5:  # Valid detection with high confidence
            x1, y1, x2, y2, conf, class_id = detection
            class_name = vehicle_classes[int(class_id)]
            color = colors[int(class_id) % len(colors)]
            print(f"  Vehicle {i+1}: {class_name} at ({x1:.3f}, {y1:.3f}) to ({x2:.3f}, {y2:.3f}) - Confidence: {conf:.3f}")
    
    # Create enhanced visualization
    create_enhanced_visualization(image_path, trajectory, lane_info, vehicle_detections)
    
    print(f"\nEnhanced visualization saved as 'enhanced_demo_prediction.png'")

def create_enhanced_visualization(image_path, trajectory, lane_info, vehicle_detections):
    """Create detailed visualization with vehicle detection and road analysis"""
    
    # Load original image
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Create figure with 4 subplots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # Plot 1: Original image with all detections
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
    vehicle_classes = ['car', 'truck', 'motorcycle', 'bus']
    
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
                class_name = vehicle_classes[int(class_id)]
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
    
    ax1.set_title('Complete Analysis: Trajectory, Vehicles & Road')
    ax1.legend()
    ax1.axis('off')
    
    # Plot 2: Road visualization only
    ax2.imshow(image)
    
    # Create detailed road visualization with perspective
    y_road = np.linspace(0, h, 30)
    
    # Road surface with perspective effect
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
    
    ax2.set_title('Road Lane Detection with Perspective')
    ax2.axis('off')
    
    # Plot 3: Vehicle detection analysis
    ax3.imshow(image)
    
    # Show only vehicle detections
    for i, detection in enumerate(vehicle_detections):
        if detection[5] >= 0:  # Valid detection
            x1, y1, x2, y2, conf, class_id = detection
            if conf > 0.5:  # Only show high confidence detections
                # Scale to image coordinates
                x1_scaled, y1_scaled = x1 * w, y1 * h
                x2_scaled, y2_scaled = x2 * w, y2 * h
                
                # Draw bounding box
                rect = plt.Rectangle((x1_scaled, y1_scaled), x2_scaled-x1_scaled, y2_scaled-y1_scaled,
                                   linewidth=3, edgecolor=colors[int(class_id) % len(colors)], facecolor='none')
                ax3.add_patch(rect)
                
                # Add detailed label
                class_name = vehicle_classes[int(class_id)]
                ax3.text(x1_scaled, y1_scaled-10, f'{class_name}\nConf: {conf:.2f}', 
                        color=colors[int(class_id) % len(colors)], fontsize=10, weight='bold',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    
    ax3.set_title('Vehicle Detection Analysis')
    ax3.axis('off')
    
    # Plot 4: Trajectory and road analysis
    ax4.plot(trajectory_points[:, 0], trajectory_points[:, 1], 'ro-', linewidth=2, markersize=8)
    ax4.set_xlim(0, 1)
    ax4.set_ylim(0, 1)
    ax4.set_xlabel('Normalized X')
    ax4.set_ylabel('Normalized Y')
    ax4.set_title('Trajectory Analysis')
    ax4.grid(True)
    
    # Add comprehensive information text
    info_text = f'Road Analysis:\nLane Width: {lane_info[2]:.3f}\nConfidence: {lane_info[3]:.3f}\nRoad Center: {lane_info[4]:.3f}\nCurvature: {lane_info[5]:.3f}\n\nVehicle Count: {sum(1 for d in vehicle_detections if d[5] >= 0 and d[4] > 0.5)}'
    ax4.text(0.02, 0.98, info_text, transform=ax4.transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('enhanced_demo_prediction.png', dpi=300, bbox_inches='tight')
    plt.close()

def demo_enhanced_batch_images():
    """Enhanced demo function to predict trajectories, vehicles, and lanes for all test images"""
    
    # Check if model exists
    if not os.path.exists('enhanced_trajectory_model.pth'):
        print("Error: Enhanced model file 'enhanced_trajectory_model.pth' not found!")
        print("Please run 'python enhanced_trajectory_model.py' first to train the model.")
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
    
    print(f"Found {len(image_files)} images for enhanced batch prediction")
    
    # Initialize predictor
    predictor = EnhancedTrajectoryPredictor('enhanced_trajectory_model.pth')
    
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
        
        # Count vehicles
        vehicle_detections = vehicle_detections.reshape(-1, 6)
        vehicle_count = sum(1 for d in vehicle_detections if d[5] >= 0 and d[4] > 0.5)
        total_vehicles += vehicle_count
        print(f"  Vehicles detected: {vehicle_count}")
    
    print(f"\nEnhanced batch prediction completed for {len(image_files)} images!")
    print(f"Total vehicles detected: {total_vehicles}")

if __name__ == "__main__":
    print("Enhanced Trajectory Prediction Model Demo")
    print("="*50)
    
    if len(sys.argv) > 1:
        # Single image demo
        image_path = sys.argv[1]
        demo_enhanced_single_image(image_path)
    else:
        # Batch demo
        print("Running enhanced batch prediction demo...")
        demo_enhanced_batch_images()
        
        print("\n" + "="*50)
        print("To run single image enhanced demo:")
        print("python enhanced_demo.py path/to/image.jpg")
        print("="*50) 