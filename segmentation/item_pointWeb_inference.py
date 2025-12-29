
"""
 Usage: python item_pointWeb_inference.py \
~/MiniMarket80/segmentation/object_segmentation_models/pointWeb_biscuit_spread_lotus_400gm_5410126116953_1000_2048_segmentation_20480_10000_model_1/pointWeb_biscuit_spread_lotus_400gm_5410126116953_1000_2048_segmentation_20480_10000_model_1.pth \
~/MiniMarket80/segmentation/object_segmentation_dataset/20480/biscuit_spread_lotus_400gm_5410126116953_1000_2048_segmentation_20480_10000.h5 \
~/MiniMarket80/segmentation/realworld_pointcloud_scenes/realworld_scene_7_cropped.pcd \
--input_size 20480 --sample_idx 17
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import h5py
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import argparse
import time
import os
import open3d as o3d

# Import the PointWeb implementation
from item_pointWeb import PointWebSeg

class SegmentationDataset:
    def __init__(self, hdf5_file):
        self.hdf5_file = hdf5_file
        with h5py.File(hdf5_file, 'r') as f:
            self.seg_points = np.array(f['seg_points'])
            self.seg_colors = np.array(f['seg_colors'])
            self.seg_labels = np.array(f['seg_labels'])
        
        self.num_samples = self.seg_points.shape[0]
        self.points_per_sample = self.seg_points.shape[1]
        
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        points = self.seg_points[idx]
        colors = self.seg_colors[idx]
        labels = self.seg_labels[idx]
        
        # Combine points and colors
        points_colors = np.concatenate([points, colors], axis=1)
        
        return points_colors, labels

def compute_iou(targets, preds, num_classes=2):
    """Compute Intersection over Union for multi-class segmentation"""
    ious = []
    for class_idx in range(num_classes):
        # Create binary masks for the current class
        pred_mask = (preds == class_idx)
        target_mask = (targets == class_idx)
        
        # Compute intersection and union
        intersection = (pred_mask & target_mask).float().sum()
        union = (pred_mask | target_mask).float().sum()
        
        # Compute IoU for this class
        class_iou = (intersection + 1e-6) / (union + 1e-6)
        ious.append(class_iou)
    
    # Return mean IoU over all classes
    return torch.mean(torch.stack(ious))

def load_model(model_path, device='cuda'):
    """Load trained PointWeb model"""
    print(f"Loading model from {model_path}")
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    
    # Extract configuration
    if 'model_config' in checkpoint:
        model_config = checkpoint['model_config']
    else:
        # Default configuration if not saved
        model_config = {
            'input_channels': 6,
            'num_classes': 2,
            'use_xyz': True
        }
        print("Warning: Model configuration not found in checkpoint, using defaults")
    
    # Create model
    model = PointWebSeg(
        c=model_config['input_channels'],
        k=model_config['num_classes'],
        use_xyz=model_config['use_xyz']
    )
    
    # Load state dict
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
    
    # Load with error handling
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as e:
        print(f"Warning: {e}")
        print("Attempting to load with strict=False")
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        if missing_keys:
            print(f"Missing keys: {missing_keys}")
        if unexpected_keys:
            print(f"Unexpected keys: {unexpected_keys}")
    
    model = model.to(device)
    model.eval()
    
    print(f"Model loaded successfully")
    print(f"Model configuration: {model_config}")
    
    return model, model_config

def load_dataset_sample(dataset_path, sample_idx):
    """Load a specific sample from the dataset"""
    with h5py.File(dataset_path, 'r') as f:
        points = np.array(f['seg_points'][sample_idx])
        colors = np.array(f['seg_colors'][sample_idx])
        labels = np.array(f['seg_labels'][sample_idx])
    return points, colors, labels

def load_real_world_point_cloud(real_world_path):
    """Load real-world point cloud from .pcd file"""
    # Read PCD file using Open3D
    pcd = o3d.io.read_point_cloud(real_world_path)
    
    # Extract points and colors
    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors)
    
    # If colors are empty, use default gray color
    if colors.size == 0:
        colors = np.ones((len(points), 3)) * 0.5
    
    return points, colors

def preprocess_pointcloud(points, colors):
    """Preprocess point cloud for inference"""
    # Combine points and colors
    pointcloud = np.concatenate([points, colors], axis=1)
    
    # Convert to tensor
    pointcloud = torch.from_numpy(pointcloud).float()
    
    # Add batch dimension
    pointcloud = pointcloud.unsqueeze(0)  # (1, N, 6)
    
    return pointcloud

def predict_single_patch(model, pointcloud, device):
    """Predict segmentation for a single patch"""
    pointcloud = pointcloud.to(device)
    
    with torch.no_grad():
        start_time = time.time()
        predictions = model(pointcloud)  # (B, N, C)
        inference_time = time.time() - start_time
        
        # Get class predictions
        pred_classes = torch.argmax(predictions, dim=2)  # (B, N)
        pred_probs = torch.softmax(predictions, dim=2)  # (B, N, C)
    
    return pred_classes.cpu().numpy(), pred_probs.cpu().numpy(), inference_time

def divide_point_cloud(points, colors, patch_size):
    """Divide point cloud into spatially adjacent patches"""
    n = len(points)
    if n == 0:
        return []
    
    # Sort points by x (primary) and y (secondary) to maintain spatial adjacency
    sorted_indices = np.lexsort((points[:, 1], points[:, 0]))
    sorted_points = points[sorted_indices]
    sorted_colors = colors[sorted_indices]
    
    patches = []
    num_full_patches = n // patch_size
    for i in range(num_full_patches):
        start = i * patch_size
        end = start + patch_size
        patches.append((sorted_points[start:end], sorted_colors[start:end], sorted_indices[start:end]))
    
    # Handle remaining points
    remaining = n % patch_size
    if remaining > 0:
        patches.append((sorted_points[num_full_patches * patch_size:], 
                       sorted_colors[num_full_patches * patch_size:], 
                       sorted_indices[num_full_patches * patch_size:]))
    
    return patches

def pad_patch(points, colors, target_size):
    """Pad a patch to the target size by duplicating points"""
    current_size = len(points)
    if current_size >= target_size:
        return points[:target_size], colors[:target_size]
    
    # Calculate how many points we need to add
    points_to_add = target_size - current_size
    
    # Create indices for duplication (cycle through existing points)
    dup_indices = np.tile(np.arange(current_size), (points_to_add // current_size) + 1)
    dup_indices = dup_indices[:points_to_add]
    
    # Duplicate points and colors
    dup_points = points[dup_indices]
    dup_colors = colors[dup_indices]
    
    # Combine original and duplicated points
    padded_points = np.vstack([points, dup_points])
    padded_colors = np.vstack([colors, dup_colors])
    
    return padded_points, padded_colors

def process_real_world_scene(model, points, colors, patch_size, device):
    """Process real-world point cloud with patch-based prediction"""
    print(f"Processing real-world scene with {len(points)} points...")
    print(f"Using patch size: {patch_size} points")
    
    # Divide point cloud into patches
    patches = divide_point_cloud(points, colors, patch_size)
    print(f"Divided into {len(patches)} patches")
    
    # Initialize arrays for predictions
    full_pred = np.zeros(len(points), dtype=int)
    full_probs = np.zeros((len(points), 2))  # Assuming 2 classes
    point_counts = np.zeros(len(points))  # For averaging overlapping predictions
    
    total_inference_time = 0
    failed_patches = 0
    padded_patches = 0
    
    # Process each patch
    for i, (patch_points, patch_colors, patch_indices) in enumerate(patches):
        if len(patch_points) == 0:
            continue
        
        try:
            # Pad patch if necessary
            if len(patch_points) < patch_size:
                patch_points, patch_colors = pad_patch(patch_points, patch_colors, patch_size)
                padded_patches += 1
            
            # Preprocess patch
            pointcloud = preprocess_pointcloud(patch_points, patch_colors)
            
            # Get prediction
            pred_labels, pred_probs, inference_time = predict_single_patch(model, pointcloud, device)
            total_inference_time += inference_time
            
            # Store predictions in original order (only for original points)
            original_patch_size = len(patch_indices)
            full_pred[patch_indices] = pred_labels[0, :original_patch_size]
            
            # Accumulate probabilities for overlapping regions
            valid_indices = patch_indices[patch_indices < len(points)]
            valid_probs = pred_probs[0, :len(valid_indices), :]
            full_probs[valid_indices] += valid_probs
            point_counts[valid_indices] += 1
            
            print(f"Processed patch {i+1}/{len(patches)}: {len(patch_points)} points, "
                  f"inference time: {inference_time:.4f}s")
                  
        except Exception as e:
            failed_patches += 1
            print(f"Failed to process patch {i+1}/{len(patches)}: {len(patch_points)} points, "
                  f"error: {str(e)}")
            # Assign default label (0) for failed patches
            full_pred[patch_indices] = 0
    
    # Average probabilities for overlapping regions
    mask = point_counts > 0
    full_probs[mask] /= point_counts[mask, np.newaxis]
    
    # Get final predictions from averaged probabilities
    full_pred = np.argmax(full_probs, axis=1)
    
    if failed_patches > 0:
        print(f"Warning: {failed_patches}/{len(patches)} patches failed to process")
    if padded_patches > 0:
        print(f"Info: {padded_patches}/{len(patches)} patches were padded to match model input size")
    
    return full_pred, full_probs, total_inference_time

def set_uniform_axis_limits(ax, points):
    """Set uniform axis limits for 3D plot with error handling"""
    if len(points) == 0:
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_zlim(-1, 1)
        return
    
    # Filter out NaN or Inf values
    valid_mask = np.isfinite(points).all(axis=1)
    if not np.any(valid_mask):
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_zlim(-1, 1)
        return
    
    valid_points = points[valid_mask]
    
    # Calculate min and max for each axis
    min_vals = np.min(valid_points, axis=0)
    max_vals = np.max(valid_points, axis=0)
    
    # Calculate the ranges for each axis
    ranges = max_vals - min_vals
    
    # Find the maximum range among all axes
    max_range = np.max(ranges)
    
    # Handle case where all points are the same
    if max_range == 0:
        max_range = 1.0
    
    # Calculate the center of the point cloud
    center = (min_vals + max_vals) / 2
    
    # Calculate the half-range for the uniform cube
    half_range = max_range / 2
    
    # Add padding
    padding = 0.1 * max_range
    half_range_with_padding = half_range + padding
    
    # Ensure the limits are finite
    if not np.isfinite(half_range_with_padding):
        half_range_with_padding = 1.0
    
    # Set the limits for all axes to form a cube
    ax.set_xlim(center[0] - half_range_with_padding, center[0] + half_range_with_padding)
    ax.set_ylim(center[1] - half_range_with_padding, center[1] + half_range_with_padding)
    ax.set_zlim(center[2] - half_range_with_padding, center[2] + half_range_with_padding)
    
    # Set equal aspect ratio
    ax.set_box_aspect([1, 1, 1])

def plot_validation_results(points, colors, pred_labels, true_labels, inference_time, input_size):
    """Plot validation results in 3 subplots with uniform scaling"""
    fig = plt.figure(figsize=(18, 6))
    
    # Original colored point cloud
    ax1 = fig.add_subplot(131, projection='3d')
    ax1.scatter(points[:, 0], points[:, 1], points[:, 2], c=colors, s=1)
    ax1.set_title('Original Colored Point Cloud')
    ax1.set_axis_off()
    set_uniform_axis_limits(ax1, points)
    
    # Predicted segmentation mask
    ax2 = fig.add_subplot(132, projection='3d')
    pred_colors = np.zeros((len(pred_labels), 3))
    pred_colors[pred_labels == 0] = [1, 0, 0]  # Red for class 0
    pred_colors[pred_labels == 1] = [0, 0, 1]  # Blue for class 1
    ax2.scatter(points[:, 0], points[:, 1], points[:, 2], c=pred_colors, s=1)
    ax2.set_title(f'Predicted Segmentation (pointWeb)\nInference Time: {inference_time:.4f}s')
    ax2.set_axis_off()
    set_uniform_axis_limits(ax2, points)
    
    # Ground truth segmentation mask
    ax3 = fig.add_subplot(133, projection='3d')
    if true_labels.ndim > 1:  # One-hot encoded
        true_classes = np.argmax(true_labels, axis=1)
    else:  # Already class indices
        true_classes = true_labels
    true_colors = np.zeros((len(true_classes), 3))
    true_colors[true_classes == 0] = [1, 0, 0]  # Red for class 0
    true_colors[true_classes == 1] = [0, 0, 1]  # Blue for class 1
    ax3.scatter(points[:, 0], points[:, 1], points[:, 2], c=true_colors, s=1)
    ax3.set_title('Ground Truth Segmentation')
    ax3.set_axis_off()
    set_uniform_axis_limits(ax3, points)
    
    plt.suptitle(f'Validation Sample (Input Size: {input_size} points)', fontsize=16)
    plt.tight_layout()
    plt.show()

def plot_real_world_results(points, colors, pred_labels, inference_time, patch_size):
    """Plot real-world point cloud and predictions with uniform scaling"""
    fig = plt.figure(figsize=(20, 10))
    
    # Original colored point cloud
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.scatter(points[:, 0], points[:, 1], points[:, 2], c=colors, s=2)
    ax1.set_title('Original Colored Point Cloud', fontsize=16, pad=20)
    ax1.set_axis_off()
    set_uniform_axis_limits(ax1, points)
    
    # Predicted segmentation mask
    ax2 = fig.add_subplot(122, projection='3d')
    pred_colors = np.zeros((len(pred_labels), 3))
    pred_colors[pred_labels == 0] = [1, 0, 0]  # Red for class 0
    pred_colors[pred_labels == 1] = [0, 0, 1]  # Blue for class 1
    ax2.scatter(points[:, 0], points[:, 1], points[:, 2], c=pred_colors, s=2)
    ax2.set_title(f'Predicted Segmentation (pointWeb)\nTotal Inference Time: {inference_time:.4f}s', 
                  fontsize=16, pad=20)
    ax2.set_axis_off()
    set_uniform_axis_limits(ax2, points)
    
    plt.suptitle(f'Real-World Scene Segmentation (Patch Size: {patch_size} points)', 
                 fontsize=20, y=0.98)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

def calculate_metrics(pred_labels, true_labels):
    """Calculate accuracy and other metrics"""
    if true_labels.ndim > 1:  # One-hot encoded
        true_classes = np.argmax(true_labels, axis=1)
    else:  # Already class indices
        true_classes = true_labels
    
    # Ensure same length
    min_len = min(len(pred_labels), len(true_classes))
    pred_labels = pred_labels[:min_len]
    true_classes = true_classes[:min_len]
    
    # Calculate accuracy
    accuracy = np.mean(pred_labels == true_classes)
    
    # Calculate per-class accuracy
    class_accuracies = {}
    for class_id in range(2):  # Assuming 2 classes
        mask = true_classes == class_id
        if np.sum(mask) > 0:
            class_acc = np.mean(pred_labels[mask] == true_classes[mask])
            class_accuracies[class_id] = class_acc
    
    return accuracy, class_accuracies

def main():
    parser = argparse.ArgumentParser(description='Evaluate pointWeb segmentation model on validation and real-world data')
    parser.add_argument('model_file', type=str, help='Path to saved model file (.pth)')
    parser.add_argument('dataset_path', type=str, help='Path to dataset HDF5 file')
    parser.add_argument('real_world_path', type=str, help='Path to real-world point cloud .pcd file')
    parser.add_argument('--input_size', type=int, required=True, help='Input size (number of points) the model was trained with')
    parser.add_argument('--sample_idx', type=int, default=0, help='Validation sample index to evaluate')
    
    args = parser.parse_args()
    
    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    print(f"Input size specified: {args.input_size} points")
    print("Model type: pointWeb")
    
    # Load model
    print(f"Loading model from {args.model_file}")
    model, model_config = load_model(args.model_file, device=device)
    
    # Load validation sample (last 10% of dataset)
    print(f"Loading validation sample from {args.dataset_path}")
    with h5py.File(args.dataset_path, 'r') as f:
        num_samples = f['seg_points'].shape[0]
        val_start = int(0.9 * num_samples)  # Start of last 10%
        val_sample_idx = val_start + args.sample_idx
        
        if val_sample_idx >= num_samples:
            val_sample_idx = num_samples - 1
            print(f"Warning: Adjusted sample index to {val_sample_idx}")
    
    points, colors, labels = load_dataset_sample(args.dataset_path, val_sample_idx)
    print(f"Validation sample has {points.shape[0]} points")
    
    # Preprocess and predict on validation sample
    pointcloud = preprocess_pointcloud(points, colors)
    pred_labels, pred_probs, inference_time = predict_single_patch(model, pointcloud, device)
    pred_labels = pred_labels[0]  # Remove batch dimension
    
    # Calculate metrics
    accuracy, class_accuracies = calculate_metrics(pred_labels, labels)
    print(f"Validation Accuracy: {accuracy:.4f}")
    for class_id, class_acc in class_accuracies.items():
        print(f"Class {class_id} Accuracy: {class_acc:.4f}")
    
    # Plot validation results
    print("Plotting validation results...")
    plot_validation_results(points, colors, pred_labels, labels, inference_time, args.input_size)
    
    # Load real-world point cloud
    print(f"Loading real-world point cloud from {args.real_world_path}")
    real_points, real_colors = load_real_world_point_cloud(args.real_world_path)
    print(f"Real-world scene has {len(real_points)} points")
    
    # Process real-world scene with specified input size
    real_pred, real_probs, real_inference_time = process_real_world_scene(
        model, real_points, real_colors, args.input_size, device
    )
    
    # Plot real-world results
    print("Plotting real-world results...")
    plot_real_world_results(real_points, real_colors, real_pred, real_inference_time, args.input_size)
    
    # Print summary statistics
    unique_preds, counts = np.unique(real_pred, return_counts=True)
    print("\nReal-world prediction summary:")
    for pred_class, count in zip(unique_preds, counts):
        percentage = (count / len(real_pred)) * 100
        print(f"Class {pred_class}: {count} points ({percentage:.2f}%)")
    
    print("Evaluation completed!")

if __name__ == "__main__":
    main()