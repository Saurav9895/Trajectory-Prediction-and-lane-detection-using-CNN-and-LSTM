#!/usr/bin/env python3
"""
Demo script for the Trajectory Prediction Model
Shows how to use the trained model to predict trajectories and lanes for individual images
"""

import os
import sys
from trajectory_prediction_model import TrajectoryPredictor
import matplotlib.pyplot as plt
import numpy as np

def demo_single_image(image_path):
    """Demo function to predict trajectory for a single image"""
    
    # Check if model exists
    if not os.path.exists('trajectory_model.pth'):
        print("Error: Model file 'trajectory_model.pth' not found!")
        print("Please run 'python trajectory_prediction_model.py' first to train the model.")
        return
    
    # Check if image exists
    if not os.path.exists(image_path):
        print(f"Error: Image file '{image_path}' not found!")
        return
    
    print(f"Loading model and predicting trajectory for: {image_path}")
    
    # Initialize predictor
    predictor = TrajectoryPredictor('trajectory_model.pth')
    
    # Make prediction
    trajectory, lane_info = predictor.predict(image_path)
    
    # Display results
    print("\n" + "="*50)
    print("PREDICTION RESULTS")
    print("="*50)
    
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
    
    # Create simple visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot trajectory
    ax1.plot(trajectory_points[:, 0], trajectory_points[:, 1], 'ro-', linewidth=2, markersize=8)
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.set_xlabel('Normalized X')
    ax1.set_ylabel('Normalized Y')
    ax1.set_title('Predicted Trajectory')
    ax1.grid(True)
    
    # Plot lane boundaries
    y_points = np.linspace(0, 1, 10)
    ax2.plot([lane_info[0]] * len(y_points), y_points, 'b--', linewidth=2, label='Left Lane')
    ax2.plot([lane_info[1]] * len(y_points), y_points, 'b--', linewidth=2, label='Right Lane')
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.set_xlabel('Normalized X')
    ax2.set_ylabel('Normalized Y')
    ax2.set_title('Lane Boundaries')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('demo_prediction.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"\nVisualization saved as 'demo_prediction.png'")

def demo_batch_images():
    """Demo function to predict trajectories for all test images"""
    
    # Check if model exists
    if not os.path.exists('trajectory_model.pth'):
        print("Error: Model file 'trajectory_model.pth' not found!")
        print("Please run 'python trajectory_prediction_model.py' first to train the model.")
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
    
    print(f"Found {len(image_files)} images for batch prediction")
    
    # Initialize predictor
    predictor = TrajectoryPredictor('trajectory_model.pth')
    
    # Process each image
    for i, image_file in enumerate(image_files):
        image_path = os.path.join(test_images_dir, image_file)
        print(f"\nProcessing {i+1}/{len(image_files)}: {image_file}")
        
        trajectory, lane_info = predictor.predict(image_path)
        
        # Display brief results
        trajectory_points = trajectory.reshape(-1, 2)
        print(f"  Trajectory start: ({trajectory_points[0,0]:.3f}, {trajectory_points[0,1]:.3f})")
        print(f"  Trajectory end: ({trajectory_points[-1,0]:.3f}, {trajectory_points[-1,1]:.3f})")
        print(f"  Lane width: {lane_info[2]:.3f}, Confidence: {lane_info[3]:.3f}")
    
    print(f"\nBatch prediction completed for {len(image_files)} images!")

if __name__ == "__main__":
    print("Trajectory Prediction Model Demo")
    print("="*40)
    
    if len(sys.argv) > 1:
        # Single image demo
        image_path = sys.argv[1]
        demo_single_image(image_path)
    else:
        # Batch demo
        print("Running batch prediction demo...")
        demo_batch_images()
        
        print("\n" + "="*40)
        print("To run single image demo:")
        print("python demo.py path/to/image.jpg")
        print("="*40) 