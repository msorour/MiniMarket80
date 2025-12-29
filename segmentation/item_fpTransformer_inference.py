
"""
 Usage: python item_fpTransformer_inference.py \
~/MiniMarket80/segmentation/object_segmentation_models/fpt_biscuit_spread_lotus_400gm_5410126116953_1000_2048_segmentation_20480_10000_epoch_1_step_1125/fpt_biscuit_spread_lotus_400gm_5410126116953_1000_2048_segmentation_20480_10000_epoch_1_step_1125.pth \
~/MiniMarket80/segmentation/object_segmentation_dataset/20480/biscuit_spread_lotus_400gm_5410126116953_1000_2048_segmentation_20480_10000.h5 \
~/MiniMarket80/segmentation/realworld_pointcloud_scenes/realworld_scene_7_cropped.pcd \
--input_size 20480 --sample_idx 17
"""

import torch
import torch.nn as nn
import numpy as np
import h5py
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import argparse
import time
import os
import open3d as o3d
from item_fpTransformer import FastPointTransformer, FastPointTransformerSmall, FastPointTransformerSmaller


def load_model(model_path, device='cuda'):
    """Load the trained Fast Point Transformer model"""
    # Load the checkpoint
    checkpoint = torch.load(model_path, map_location=device)

    # Extract model configuration
    if isinstance(checkpoint, dict) and 'model_config' in checkpoint:
        config = checkpoint['model_config']
    else:
        # Default configuration if not saved
        config = {
            'num_classes': 2,
            'in_channels': 3,
            'model_size': 'base',
            'voxel_size': 0.02,
            'layers': (2, 3, 4, 6, 2, 2, 2, 2),
            'planes': (32, 64, 128, 256, 256, 128, 96, 96)
        }

    # Select model variant
    model_size = config.get('model_size', 'base')
    if model_size == 'small':
        ModelClass = FastPointTransformerSmall
    elif model_size == 'smaller':
        ModelClass = FastPointTransformerSmaller
    else:
        ModelClass = FastPointTransformer

    # Create model with saved configuration
    model_kwargs = {
        'in_channels': config.get('in_channels', 3),
        'out_channels': config.get('num_classes', 2)
    }

    layers = config.get('layers', None)
    planes = config.get('planes', None)

    if layers is not None:
        model_kwargs['layers'] = layers
    if planes is not None:
        model_kwargs['planes'] = planes

    model = ModelClass(**model_kwargs)

    # Extract model state dict from checkpoint
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint

    # Load the state dict
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)

    # Print information about missing and unexpected keys
    if missing_keys:
        print(f"Warning: Missing keys in state dict: {len(missing_keys)}")
        for key in missing_keys[:5]:
            print(f"  {key}")
        if len(missing_keys) > 5:
            print(f"  ... and {len(missing_keys) - 5} more keys")

    if unexpected_keys:
        print(f"Warning: Unexpected keys in state dict: {len(unexpected_keys)}")
        for key in unexpected_keys[:5]:
            print(f"  {key}")
        if len(unexpected_keys) > 5:
            print(f"  ... and {len(unexpected_keys) - 5} more keys")

    # Move model to device
    model = model.to(device)
    model.eval()
    model.float()

    return model, config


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


def predict(model, points, colors, voxel_size, device):
    """Get Fast Point Transformer model prediction"""
    with torch.no_grad():
        start_time = time.time()

        # Convert to tensors
        xyz = torch.from_numpy(points).float().unsqueeze(0).to(device)  # [1, N, 3]
        features = torch.from_numpy(colors).float().unsqueeze(0).to(device)  # [1, N, 3]

        # Forward pass through Fast Point Transformer
        preds = model(xyz, features, voxel_size=voxel_size)  # [1, N, num_classes]

        # Get class predictions
        pred_classes = preds.argmax(dim=2).cpu().numpy()  # [1, N]
        pred_classes = pred_classes.squeeze(0)  # [N]

        inference_time = time.time() - start_time

        return pred_classes, inference_time


def divide_point_cloud(points, patch_size):
    """Divide point cloud into spatially adjacent patches"""
    n = len(points)
    if n == 0:
        return []

    # Sort points by x (primary) and y (secondary) to maintain spatial adjacency
    sorted_indices = np.lexsort((points[:, 1], points[:, 0]))
    sorted_points = points[sorted_indices]

    patches = []
    num_full_patches = n // patch_size
    for i in range(num_full_patches):
        start = i * patch_size
        end = start + patch_size
        patches.append((sorted_points[start:end], sorted_indices[start:end]))

    # Handle remaining points
    remaining = n % patch_size
    if remaining > 0:
        patches.append((sorted_points[num_full_patches * patch_size:], 
                       sorted_indices[num_full_patches * patch_size:]))

    return patches


def pad_patch(points, colors, target_size):
    """Pad a patch to the target size by duplicating points"""
    current_size = len(points)
    if current_size >= target_size:
        return points, colors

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


def process_real_world_scene(model, points, colors, patch_size, voxel_size, device):
    """Process real-world point cloud with patch-based prediction"""
    print(f"Processing real-world scene with {len(points)} points...")
    print(f"Using patch size: {patch_size} points")

    # Divide point cloud into patches
    patches = divide_point_cloud(points, patch_size)
    print(f"Divided into {len(patches)} patches")

    # Initialize arrays for predictions
    full_pred = np.zeros(len(points), dtype=int)
    total_inference_time = 0
    failed_patches = 0
    padded_patches = 0

    # Process each patch
    for i, (patch_points, patch_indices) in enumerate(patches):
        if len(patch_points) == 0:
            continue

        # Get corresponding colors
        patch_colors = colors[patch_indices]

        # Pad the patch if necessary
        if len(patch_points) < patch_size:
            patch_points, patch_colors = pad_patch(patch_points, patch_colors, patch_size)
            padded_patches += 1
            print(f"Warning: Patch {i+1}/{len(patches)} padded from {len(patch_indices)} to {patch_size} points")

        # Get prediction
        try:
            pred_labels, inference_time = predict(model, patch_points, patch_colors, voxel_size, device)
            total_inference_time += inference_time

            # Store predictions in original order (only for original points, not padded ones)
            if len(patch_indices) == patch_size:
                full_pred[patch_indices] = pred_labels
            else:
                # If we padded the patch, only use predictions for original points
                full_pred[patch_indices] = pred_labels[:len(patch_indices)]

            print(f"Processed patch {i+1}/{len(patches)}: {len(patch_points)} points, "
                  f"inference time: {inference_time:.4f}s")
        except Exception as e:
            failed_patches += 1
            print(f"Failed to process patch {i+1}/{len(patches)}: {len(patch_points)} points, "
                  f"error: {str(e)}")
            # Assign default label (0 = alien) for failed patches
            full_pred[patch_indices] = 0

    if failed_patches > 0:
        print(f"Warning: {failed_patches}/{len(patches)} patches failed to process")
    if padded_patches > 0:
        print(f"Info: {padded_patches}/{len(patches)} patches were padded to match model input size")

    return full_pred, total_inference_time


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

    # Add a small padding (10% of the range)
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
    pred_colors[pred_labels == 0] = [1, 0, 0]  # Red for alien
    pred_colors[pred_labels == 1] = [0, 0, 1]  # Blue for target
    ax2.scatter(points[:, 0], points[:, 1], points[:, 2], c=pred_colors, s=1)
    ax2.set_title(f'Predicted Segmentation (Fast Point Transformer)\nInference Time: {inference_time:.4f}s')
    ax2.set_axis_off()
    set_uniform_axis_limits(ax2, points)

    # Ground truth segmentation mask
    ax3 = fig.add_subplot(133, projection='3d')
    true_classes = np.argmax(true_labels, axis=1)
    true_colors = np.zeros((len(true_classes), 3))
    true_colors[true_classes == 0] = [1, 0, 0]  # Red for alien
    true_colors[true_classes == 1] = [0, 0, 1]  # Blue for target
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
    pred_colors[pred_labels == 0] = [1, 0, 0]  # Red for alien
    pred_colors[pred_labels == 1] = [0, 0, 1]  # Blue for target
    ax2.scatter(points[:, 0], points[:, 1], points[:, 2], c=pred_colors, s=2)
    ax2.set_title(f'Predicted Segmentation (Fast Point Transformer)\nTotal Inference Time: {inference_time:.4f}s', 
                  fontsize=16, pad=20)
    ax2.set_axis_off()
    set_uniform_axis_limits(ax2, points)

    plt.suptitle(f'Real-World Scene Segmentation (Patch Size: {patch_size} points)', fontsize=20, y=0.98)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()


def main():
    parser = argparse.ArgumentParser(description='Evaluate Fast Point Transformer segmentation model on validation and real-world data')
    parser.add_argument('model_file', type=str, help='Path to saved model file (.pth)')
    parser.add_argument('dataset_path', type=str, help='Path to dataset HDF5 file')
    parser.add_argument('real_world_path', type=str, help='Path to real-world point cloud .pcd file')
    parser.add_argument('--input_size', type=int, required=True, help='Input size (number of points) the model was trained with')
    parser.add_argument('--sample_idx', type=int, default=0, help='Validation sample index to evaluate')
    parser.add_argument('--voxel_size', type=float, default=None, help='Voxel size for quantization (auto-detected from model if not provided)')

    args = parser.parse_args()

    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    print(f"Input size specified: {args.input_size} points")
    print("Model type: Fast Point Transformer")

    # Load model
    print(f"Loading model from {args.model_file}")
    model, config = load_model(args.model_file, device=device)
    model.eval()

    # Get voxel size from config or use provided value
    voxel_size = args.voxel_size if args.voxel_size is not None else config.get('voxel_size', 0.02)

    print("\nModel Configuration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    print(f"  voxel_size: {voxel_size}")

    # Load validation sample (last 10% of dataset)
    print(f"\nLoading validation sample from {args.dataset_path}")
    with h5py.File(args.dataset_path, 'r') as f:
        num_samples = f['seg_points'].shape[0]
        val_start = int(0.9 * num_samples)  # Start of last 10%
        val_sample_idx = val_start + args.sample_idx

    points, colors, labels = load_dataset_sample(args.dataset_path, val_sample_idx)
    print(f"Validation sample has {points.shape[0]} points")

    # Predict
    pred_labels, inference_time = predict(model, points, colors, voxel_size, device)

    # Plot validation results
    print("Plotting validation results...")
    plot_validation_results(points, colors, pred_labels, labels, inference_time, args.input_size)

    # Load real-world point cloud
    print(f"\nLoading real-world point cloud from {args.real_world_path}")
    real_points, real_colors = load_real_world_point_cloud(args.real_world_path)
    print(f"Real-world scene has {len(real_points)} points")

    # Process real-world scene with specified input size
    real_pred, real_inference_time = process_real_world_scene(
        model, real_points, real_colors, args.input_size, voxel_size, device
    )

    # Plot real-world results
    print("Plotting real-world results...")
    plot_real_world_results(real_points, real_colors, real_pred, real_inference_time, args.input_size)

    print("\nEvaluation completed!")


if __name__ == "__main__":
    main()