
"""
 Usage: python item_pointMLP_inference.py \
~/MiniMarket80/segmentation/object_segmentation_models/pointMLP_biscuit_spread_lotus_400gm_5410126116953_1000_2048_segmentation_20480_10000_model_1/pointMLP_biscuit_spread_lotus_400gm_5410126116953_1000_2048_segmentation_20480_10000_model_1.pth \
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

from item_pointMLP import PointMLP, pointMLP, ConvBNReLU1D, PointNetFeaturePropagation, PreExtraction, PosExtraction, LocalGrouper, get_activation


class CustomPointMLP(PointMLP):
    """Custom PointMLP class that preserves the exact architecture from training"""
    
    def __init__(self, num_classes=50, points=2048, embed_dim=64, groups=1, res_expansion=1.0,
                 activation="relu", bias=True, use_xyz=True, normalize="anchor",
                 dim_expansion=[2, 2, 2, 2], pre_blocks=[2, 2, 2, 2], pos_blocks=[2, 2, 2, 2],
                 k_neighbors=[32, 32, 32, 32], reducers=[4, 4, 4, 4],
                 de_dims=[512, 256, 128, 128], de_blocks=[2, 2, 2, 2],
                 gmp_dim=64, cls_dim=64, **kwargs):
        """
        PointMLP Segmentation Model with custom initialization to preserve architecture
        """
        super(PointMLP, self).__init__()
        self.stages = len(pre_blocks)
        self.class_num = num_classes
        self.points = points
        self.embedding = ConvBNReLU1D(6, embed_dim, bias=bias, activation=activation)
        
        assert len(pre_blocks) == len(k_neighbors) == len(reducers) == len(pos_blocks) == len(dim_expansion), \
            "Please check stage number consistent for pre_blocks, pos_blocks k_neighbors, reducers."
        
        self.local_grouper_list = nn.ModuleList()
        self.pre_blocks_list = nn.ModuleList()
        self.pos_blocks_list = nn.ModuleList()
        last_channel = embed_dim
        anchor_points = self.points
        en_dims = [last_channel]
        
        # Building Encoder
        for i in range(len(pre_blocks)):
            out_channel = last_channel * dim_expansion[i]
            pre_block_num = pre_blocks[i]
            pos_block_num = pos_blocks[i]
            kneighbor = k_neighbors[i]
            reduce = reducers[i]
            anchor_points = anchor_points // reduce
            
            # Append local_grouper_list
            local_grouper = LocalGrouper(last_channel, anchor_points, kneighbor, use_xyz, normalize)
            self.local_grouper_list.append(local_grouper)
            
            # Append pre_block_list
            pre_block_module = PreExtraction(last_channel, out_channel, pre_block_num, groups=groups,
                                             res_expansion=res_expansion,
                                             bias=bias, activation=activation, use_xyz=use_xyz)
            self.pre_blocks_list.append(pre_block_module)
            
            # Append pos_block_list
            pos_block_module = PosExtraction(out_channel, pos_block_num, groups=groups,
                                             res_expansion=res_expansion, bias=bias, activation=activation)
            self.pos_blocks_list.append(pos_block_module)

            last_channel = out_channel
            en_dims.append(last_channel)

        # Building Decoder - Custom implementation to preserve architecture
        self.decode_list = nn.ModuleList()
        en_dims.reverse()
        
        # Use the provided de_dims directly without modification
        # The first element of de_dims should be the last encoder dimension
        print(f"Using de_dims: {de_dims}")
        print(f"Using en_dims: {en_dims}")
        
        # Verify dimensions
        assert len(de_dims) == len(en_dims), f"de_dims length {len(de_dims)} != en_dims length {len(en_dims)}"
        assert len(de_blocks) == len(en_dims) - 1, f"de_blocks length {len(de_blocks)} != en_dims length - 1 {len(en_dims) - 1}"
        
        # Create decoder stages
        for i in range(len(en_dims) - 1):
            self.decode_list.append(
                PointNetFeaturePropagation(de_dims[i] + en_dims[i + 1], de_dims[i + 1],
                                           blocks=de_blocks[i], groups=groups, res_expansion=res_expansion,
                                           bias=bias, activation=activation)
            )

        self.act = get_activation(activation)

        # Class label mapping
        self.cls_map = nn.Sequential(
            ConvBNReLU1D(16, cls_dim, bias=bias, activation=activation),
            ConvBNReLU1D(cls_dim, cls_dim, bias=bias, activation=activation)
        )
        
        # Global max pooling mapping
        self.gmp_map_list = nn.ModuleList()
        for en_dim in en_dims:
            self.gmp_map_list.append(ConvBNReLU1D(en_dim, gmp_dim, bias=bias, activation=activation))
        self.gmp_map_end = ConvBNReLU1D(gmp_dim * len(en_dims), gmp_dim, bias=bias, activation=activation)

        # Classifier
        self.classifier = nn.Sequential(
            nn.Conv1d(gmp_dim + cls_dim + de_dims[-1], 128, 1, bias=bias),
            nn.BatchNorm1d(128),
            nn.Dropout(),
            nn.Conv1d(128, num_classes, 1, bias=bias)
        )
        self.en_dims = en_dims


def load_model(model_path, num_classes=2, device='cuda'):
    """Load the trained PointMLP model"""
    
    # Load the checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    print(f"Checkpoint keys: {list(checkpoint.keys())}")
    
    # Extract model configuration if available
    if 'model_config' in checkpoint:
        model_config = checkpoint['model_config']
        print("Loaded model configuration from checkpoint")
        print(f"Model config: {model_config}")
        
        # Calculate the number of stages from dim_expansion
        num_stages = len(model_config['dim_expansion'])
        print(f"Number of stages: {num_stages}")
        
        # Calculate expected en_dims length (should be num_stages + 1)
        expected_en_dims_length = num_stages + 1
        print(f"Expected en_dims length: {expected_en_dims_length}")
        
        # For inference, we need to preserve the exact architecture from training
        print(f"Using original de_dims: {model_config['de_dims']} (length: {len(model_config['de_dims'])})")
        print(f"Using original de_blocks: {model_config['de_blocks']} (length: {len(model_config['de_blocks'])})")
        
        # Verify the configuration
        print(f"Final configuration check:")
        print(f"  dim_expansion length: {len(model_config['dim_expansion'])}")
        print(f"  de_dims length: {len(model_config['de_dims'])}")
        print(f"  de_blocks length: {len(model_config['de_blocks'])}")
        
    else:
        # Use default configuration
        model_config = {
            'points': 20480,
            'embed_dim': 64,
            'groups': 1,
            'res_expansion': 1.0,
            'activation': 'relu',
            'bias': True,
            'use_xyz': True,
            'normalize': 'anchor',
            'dim_expansion': [2, 2, 2, 2],
            'pre_blocks': [2, 2, 2, 2],
            'pos_blocks': [2, 2, 2, 2],
            'k_neighbors': [32, 32, 32, 32],
            'reducers': [4, 4, 4, 4],
            'de_dims': [1024, 512, 256, 128, 128],  # Use the original dimensions from checkpoint
            'de_blocks': [2, 2, 2, 2],
            'gmp_dim': 64,
            'cls_dim': 64,
        }
        print("Using default model configuration")
    
    # Create CustomPointMLP model with the exact configuration from training
    try:
        model = CustomPointMLP(
            num_classes=num_classes,
            points=model_config['points'],
            embed_dim=model_config['embed_dim'],
            groups=model_config['groups'],
            res_expansion=model_config['res_expansion'],
            activation=model_config['activation'],
            bias=model_config['bias'],
            use_xyz=model_config['use_xyz'],
            normalize=model_config['normalize'],
            dim_expansion=model_config['dim_expansion'],
            pre_blocks=model_config['pre_blocks'],
            pos_blocks=model_config['pos_blocks'],
            k_neighbors=model_config['k_neighbors'],
            reducers=model_config['reducers'],
            de_dims=model_config['de_dims'],
            de_blocks=model_config['de_blocks'],
            gmp_dim=model_config['gmp_dim'],
            cls_dim=model_config['cls_dim']
        )
        print("Model created successfully")
    except Exception as e:
        print(f"Error creating model: {str(e)}")
        import traceback
        traceback.print_exc()
        print("Trying with simplified configuration...")
        # Fallback: use pointMLP function with minimal parameters
        model = pointMLP(num_classes=num_classes)
        # Update the model configuration to match the pointMLP defaults
        model_config['de_dims'] = [512, 256, 128, 128]  # Make sure this matches the trained model
        model_config['de_blocks'] = [2, 2, 2, 2]      # Make sure this matches the trained model
    
    # Load state dict
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
        print("Loaded model_state_dict from checkpoint")
    else:
        state_dict = checkpoint
        print("Loaded checkpoint directly as state_dict")
    
    # Load state dict with strict=False to allow partial loading
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    
    if missing_keys:
        print(f"Warning: Missing keys in state dict: {missing_keys}")
    if unexpected_keys:
        print(f"Warning: Unexpected keys in state dict: {unexpected_keys}")
    
    model = model.to(device)
    model.eval()
    
    return model


def load_dataset_sample(dataset_path, sample_idx):
    """Load a specific sample from the dataset"""
    with h5py.File(dataset_path, 'r') as f:
        points = np.array(f['seg_points'][sample_idx])
        colors = np.array(f['seg_colors'][sample_idx])
        labels = np.array(f['seg_labels'][sample_idx])
    return points, colors, labels


def load_real_world_point_cloud(real_world_path):
    """Load real-world point cloud from .pcd file"""
    pcd = o3d.io.read_point_cloud(real_world_path)
    
    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors)
    
    if colors.size == 0:
        colors = np.ones((len(points), 3)) * 0.5
    
    return points, colors


def preprocess_for_pointmlp(points, colors, device):
    """
    Preprocess points and colors for PointMLP model
    
    Args:
        points: numpy array [N, 3]
        colors: numpy array [N, 3]
        device: torch device
    Returns:
        points_tensor: [1, 3, N]
        normals_tensor: [1, 3, N]
        cls_label: [1, 16]
    """
    # Convert to tensors and add batch dimension
    points_tensor = torch.from_numpy(points).float().unsqueeze(0).to(device)  # [1, N, 3]
    colors_tensor = torch.from_numpy(colors).float().unsqueeze(0).to(device)  # [1, N, 3]
    
    # Transpose to [1, 3, N] format
    points_tensor = points_tensor.permute(0, 2, 1)
    normals_tensor = colors_tensor.permute(0, 2, 1)
    
    # Create dummy class label
    cls_label = torch.zeros(1, 16, device=device)
    
    return points_tensor, normals_tensor, cls_label


def predict(model, points, normals, cls_label, device):
    """Get PointMLP model prediction"""
    with torch.no_grad():
        start_time = time.time()
        
        # Forward pass
        logits = model(points, normals, cls_label)
        
        # Get class predictions
        pred_classes = torch.argmax(logits, dim=2).cpu().numpy()
        pred_classes = pred_classes.flatten()
        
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
    
    points_to_add = target_size - current_size
    
    dup_indices = np.tile(np.arange(current_size), (points_to_add // current_size) + 1)
    dup_indices = dup_indices[:points_to_add]
    
    dup_points = points[dup_indices]
    dup_colors = colors[dup_indices]
    
    padded_points = np.vstack([points, dup_points])
    padded_colors = np.vstack([colors, dup_colors])
    
    return padded_points, padded_colors


def process_real_world_scene(model, points, colors, patch_size, device):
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
        
        # Pad the patch if needed
        if len(patch_points) < patch_size:
            patch_points, patch_colors = pad_patch(patch_points, patch_colors, patch_size)
            padded_patches += 1
            print(f"Warning: Patch {i+1}/{len(patches)} padded from {len(patch_points)-patch_size} to {patch_size} points")
        
        # Preprocess patch
        try:
            points_tensor, normals_tensor, cls_label = preprocess_for_pointmlp(
                patch_points, patch_colors, device
            )
            
            # Get prediction
            pred_labels, inference_time = predict(model, points_tensor, normals_tensor, cls_label, device)
            total_inference_time += inference_time
            
            # Store predictions in original order (only for original points, not padded ones)
            if len(patch_indices) == patch_size:
                full_pred[patch_indices] = pred_labels
            else:
                full_pred[patch_indices] = pred_labels[:len(patch_indices)]
            
            print(f"Processed patch {i+1}/{len(patches)}: {len(patch_points)} points, "
                  f"inference time: {inference_time:.4f}s")
        except Exception as e:
            failed_patches += 1
            print(f"Failed to process patch {i+1}/{len(patches)}: {len(patch_points)} points, "
                  f"error: {str(e)}")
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
    
    min_vals = np.min(valid_points, axis=0)
    max_vals = np.max(valid_points, axis=0)
    ranges = max_vals - min_vals
    max_range = np.max(ranges)
    
    if max_range == 0:
        max_range = 1.0
    
    center = (min_vals + max_vals) / 2
    half_range = max_range / 2
    padding = 0.1 * max_range
    half_range_with_padding = half_range + padding
    
    if not np.isfinite(half_range_with_padding):
        half_range_with_padding = 1.0
    
    ax.set_xlim(center[0] - half_range_with_padding, center[0] + half_range_with_padding)
    ax.set_ylim(center[1] - half_range_with_padding, center[1] + half_range_with_padding)
    ax.set_zlim(center[2] - half_range_with_padding, center[2] + half_range_with_padding)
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
    ax2.set_title(f'Predicted Segmentation (PointMLP)\nInference Time: {inference_time:.4f}s')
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
    ax2.set_title(f'Predicted Segmentation (pointMLP)\nTotal Inference Time: {inference_time:.4f}s', fontsize=16, pad=20)
    ax2.set_axis_off()
    set_uniform_axis_limits(ax2, points)
    
    plt.suptitle(f'Real-World Scene Segmentation (Patch Size: {patch_size} points)', fontsize=20, y=0.98)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()


def main():
    parser = argparse.ArgumentParser(description='Evaluate pointMLP segmentation model on validation and real-world data')
    parser.add_argument('model_file', type=str, help='Path to saved model file (.pth)')
    parser.add_argument('dataset_path', type=str, help='Path to dataset HDF5 file')
    parser.add_argument('real_world_path', type=str, help='Path to real-world point cloud .pcd file')
    parser.add_argument('--input_size', type=int, required=True, help='Input size (number of points) the model was trained with')
    parser.add_argument('--sample_idx', type=int, default=0, help='Validation sample index to evaluate')
    parser.add_argument('--num_classes', type=int, default=2, help='Number of segmentation classes')
    
    args = parser.parse_args()
    
    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    print(f"Input size specified: {args.input_size} points")
    print("Model type: pointMLP")
    
    # Load model
    print(f"Loading model from {args.model_file}")
    model = load_model(args.model_file, num_classes=args.num_classes, device=device)
    model.eval()
    
    # Load validation sample (last 10% of dataset)
    print(f"Loading validation sample from {args.dataset_path}")
    with h5py.File(args.dataset_path, 'r') as f:
        num_samples = f['seg_points'].shape[0]
        val_start = int(0.9 * num_samples)
        val_sample_idx = val_start + args.sample_idx
    
    points, colors, labels = load_dataset_sample(args.dataset_path, val_sample_idx)
    print(f"Validation sample has {points.shape[0]} points")
    
    # Preprocess and predict
    points_tensor, normals_tensor, cls_label = preprocess_for_pointmlp(points, colors, device)
    pred_labels, inference_time = predict(model, points_tensor, normals_tensor, cls_label, device)
    
    # Plot validation results
    print("Plotting validation results...")
    plot_validation_results(points, colors, pred_labels, labels, inference_time, args.input_size)
    
    # Load real-world point cloud
    print(f"Loading real-world point cloud from {args.real_world_path}")
    real_points, real_colors = load_real_world_point_cloud(args.real_world_path)
    print(f"Real-world scene has {len(real_points)} points")
    
    # Process real-world scene with specified input size
    real_pred, real_inference_time = process_real_world_scene(
        model, real_points, real_colors, args.input_size, device
    )
    
    # Plot real-world results
    print("Plotting real-world results...")
    plot_real_world_results(real_points, real_colors, real_pred, real_inference_time, args.input_size)
    
    print("Evaluation completed!")


if __name__ == "__main__":
    main()