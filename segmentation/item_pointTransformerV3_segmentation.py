# python item_pointTransformerV3_segmentation.py ~/MiniMarket80/segmentation/object_segmentation_dataset/20480/biscuit_spread_lotus_400gm_5410126116953_1000_2048_segmentation_20480_10000.h5 ~/MiniMarket80/segmentation/object_segmentation_models/ --batch_size 8 --epochs 1


import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchmetrics.classification import MulticlassMatthewsCorrCoef
from torch.utils.data import DataLoader, Dataset
import numpy as np
import h5py
import argparse
import os
import time
import csv
import shutil
import math

# Import the consolidated Point Transformer V3 implementation
from item_pointTransformerV3 import PointTransformerV3, Point

# ============================================================================
# CONFIGURATION PARAMETERS - Modify these as needed
# ============================================================================

# Model Configuration
MODEL_CONFIG = {
    'in_channels': 6,  # points + colors (3 + 3)
    'order': ("z", "z-trans"),  # Use simpler orders for faster processing
    'stride': (2, 2, 2),  # 3 strides for 4 encoder stages
    'enc_depths': (2, 2, 2, 2),  # 4 encoder stages
    'enc_channels': (64, 128, 256, 512),
    'enc_num_head': (2, 4, 8, 16),
    'enc_patch_size': (2048, 1024, 512, 256),
    'dec_depths': (1, 1, 1),  # 3 decoder stages
    'dec_channels': (256, 128, 64),
    'dec_num_head': (8, 4, 2),
    'dec_patch_size': (512, 1024, 2048),
    'mlp_ratio': 4,
    'qkv_bias': True,
    'drop_path': 0.01,  # Reduced for stability
    'pre_norm': True,
    'enable_rpe': False,  # Disable for faster processing
    'enable_flash': False,  # Disable Flash Attention
    'upcast_attention': True,  # Enable when not using Flash Attention
    'upcast_softmax': True,   # Enable when not using Flash Attention
    'cls_mode': False,
    'pdnorm_bn': False,
    'pdnorm_ln': False,
    'pdnorm_decouple': True,
    'pdnorm_adaptive': False,
    'pdnorm_affine': True,
    'pdnorm_conditions': ("ScanNet", "S3DIS", "Structured3D"),
}

# Training Configuration
TRAINING_CONFIG = {
    'learning_rate': 0.001,
    'weight_decay': 1e-4,
    'scheduler_base_lr': 0.0001,
    'scheduler_max_lr': 0.01,
    'scheduler_step_size_up': 2000,
    'gradient_clip_max_norm': 1.0,
    'train_split_ratio': 0.9,  # 90% for training, 10% for validation
    'cooldown_time': 60,  # seconds between epochs
}

# Loss Configuration
LOSS_CONFIG = {
    'focal_gamma': 1,
    'use_dice_loss': True,
    'class_weights': None,  # Will be set to uniform if None
}

# Data Configuration
DATA_CONFIG = {
    'grid_size': 0.005,  # Voxel grid size for Point Transformer
    'shuffle_train': True,
    'shuffle_val': False,
}

# ============================================================================
# DATASET CLASS
# ============================================================================

class SegmentationDataset(Dataset):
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

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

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

class SegmentationLoss(nn.Module):
    """Custom loss function for segmentation with Point Transformer"""
    def __init__(self, alpha=None, gamma=2, dice=True, num_classes=2):
        super().__init__()
        self.gamma = gamma
        self.dice = dice
        self.num_classes = num_classes
        
        if alpha is None:
            alpha = torch.ones(num_classes)
        self.alpha = torch.tensor(alpha, dtype=torch.float32)  # Ensure float32
        
        self.ce_loss = nn.CrossEntropyLoss(weight=self.alpha)
        
    def forward(self, preds, targets, pred_choice=None):
        # preds shape: (batch_size, num_points, num_classes)
        # targets shape: (batch_size, num_points)
        
        # Reshape predictions and targets for cross entropy calculation
        # Flatten the batch and points dimensions
        batch_size, num_points, num_classes = preds.shape
        preds_flat = preds.reshape(-1, num_classes)  # (batch_size * num_points, num_classes)
        targets_flat = targets.reshape(-1)  # (batch_size * num_points)
        
        # Cross entropy loss
        ce_loss = self.ce_loss(preds_flat, targets_flat)
        
        # Focal loss component
        if self.gamma > 0:
            log_softmax = F.log_softmax(preds_flat, dim=-1)
            softmax = F.softmax(preds_flat, dim=-1)
            
            # Gather the probabilities of the true classes
            targets_one_hot = F.one_hot(targets_flat, num_classes=self.num_classes)
            true_class_probs = torch.sum(softmax * targets_one_hot, dim=-1)
            
            focal_weight = (1 - true_class_probs) ** self.gamma
            focal_loss = -torch.sum(focal_weight * torch.sum(targets_one_hot * log_softmax, dim=-1)) / len(targets_flat)
            
            ce_loss = focal_loss
        
        # Dice loss component
        dice_loss = 0
        if self.dice and pred_choice is not None:
            for class_idx in range(self.num_classes):
                pred_mask = (pred_choice == class_idx).float()
                target_mask = (targets == class_idx).float()
                
                intersection = (pred_mask * target_mask).sum()
                union = pred_mask.sum() + target_mask.sum() + 1e-6
                
                dice_loss += 1 - (2 * intersection) / union
            
            dice_loss /= self.num_classes
        
        total_loss = ce_loss
        if self.dice:
            total_loss += dice_loss
        
        return total_loss

def save_metrics_to_csv(metrics, csv_path):
    """Save metrics dictionary to a CSV file"""
    with open(csv_path, 'w', newline='') as csvfile:
        fieldnames = ['epoch', 'train_loss', 'train_accuracy', 'train_mcc', 'train_iou', 
                     'valid_loss', 'valid_accuracy', 'valid_mcc', 'valid_iou', 'epoch_time']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        
        for epoch in range(1, len(metrics['train_loss']) + 1):
            row = {
                'epoch': epoch,
                'train_loss': metrics['train_loss'][epoch-1],
                'train_accuracy': metrics['train_accuracy'][epoch-1],
                'train_mcc': metrics['train_mcc'][epoch-1],
                'train_iou': metrics['train_iou'][epoch-1],
                'valid_loss': metrics['valid_loss'][epoch-1],
                'valid_accuracy': metrics['valid_accuracy'][epoch-1],
                'valid_mcc': metrics['valid_mcc'][epoch-1],
                'valid_iou': metrics['valid_iou'][epoch-1],
                'epoch_time': metrics['epoch_time'][epoch-1] if 'epoch_time' in metrics else 0
            }
            writer.writerow(row)

def prepare_point_data(batch_points, batch_labels, batch_idx, grid_size=0.05):
    """
    Prepare point cloud data in the format expected by Point Transformer V3
    """
    batch_size, num_points, feat_dim = batch_points.shape
    
    # Flatten the batch
    all_points = batch_points.reshape(-1, feat_dim)
    all_labels = batch_labels.reshape(-1)
    
    # Create batch indices
    batch_indices = []
    for i in range(batch_size):
        batch_indices.extend([i] * num_points)
    batch_indices = torch.tensor(batch_indices, device=batch_points.device)
    
    # Separate coordinates and features
    coords = all_points[:, :3]  # x, y, z coordinates
    features = all_points    # Use all features (6 channels: 3 coords + 3 colors)
    
    # Create point dictionary
    point_dict = {
        'coord': coords.float(),  # Ensure float32
        'feat': features.float(),  # Ensure float32
        'batch': batch_indices,
        'grid_size': grid_size
    }
    
    return point_dict, all_labels

# ============================================================================
# MAIN TRAINING FUNCTION
# ============================================================================

def main():
    # Set up argument parser
    parser = argparse.ArgumentParser(description='Train Point Transformer V3 for segmentation')
    parser.add_argument('dataset_path', type=str, help='Path to segmentation dataset HDF5 file')
    parser.add_argument('model_save_path', type=str, help='Path to save trained models')
    parser.add_argument('--batch_size', type=int, default=2, help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=2, help='Number of epochs to train')
    parser.add_argument('--metrics_dir', type=str, default='./metrics', help='Directory to save metrics')
    parser.add_argument('--num_classes', type=int, default=2, help='Number of segmentation classes')
    parser.add_argument('--grid_size', type=float, default=None, help='Voxel grid size for Point Transformer')
    parser.add_argument('--learning_rate', type=float, default=None, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=None, help='Weight decay')
    parser.add_argument('--drop_path', type=float, default=None, help='Drop path rate')
    parser.add_argument('--enable_flash', action='store_true', help='Enable Flash Attention')
    parser.add_argument('--enable_rpe', action='store_true', help='Enable Relative Position Encoding')
    
    args = parser.parse_args()
    
    # Update configurations with command line arguments
    if args.grid_size is not None:
        DATA_CONFIG['grid_size'] = args.grid_size
    if args.learning_rate is not None:
        TRAINING_CONFIG['learning_rate'] = args.learning_rate
    if args.weight_decay is not None:
        TRAINING_CONFIG['weight_decay'] = args.weight_decay
    if args.drop_path is not None:
        MODEL_CONFIG['drop_path'] = args.drop_path
    if args.enable_flash:
        MODEL_CONFIG['enable_flash'] = True
        MODEL_CONFIG['upcast_attention'] = False
        MODEL_CONFIG['upcast_softmax'] = False
    if args.enable_rpe:
        MODEL_CONFIG['enable_rpe'] = True
    
    # Update model config with num_classes
    MODEL_CONFIG['num_classes'] = args.num_classes
    
    # Set loss config class weights
    if LOSS_CONFIG['class_weights'] is None:
        LOSS_CONFIG['class_weights'] = np.ones(args.num_classes)
    
    # Create directories if they don't exist
    os.makedirs(args.model_save_path, exist_ok=True)
    os.makedirs(args.metrics_dir, exist_ok=True)
    
    # Load dataset
    dataset = SegmentationDataset(args.dataset_path)
    num_samples = dataset.num_samples
    points_per_sample = dataset.points_per_sample
    
    # Sequential split: first 90% for training, last 10% for validation
    train_size = int(TRAINING_CONFIG['train_split_ratio'] * num_samples)
    val_size = num_samples - train_size
    
    # Create sequential subsets
    train_indices = list(range(train_size))
    val_indices = list(range(train_size, num_samples))
    
    train_dataset = torch.utils.data.Subset(dataset, train_indices)
    val_dataset = torch.utils.data.Subset(dataset, val_indices)
    
    # Create data loaders
    train_dataloader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=DATA_CONFIG['shuffle_train']
    )
    val_dataloader = DataLoader(
        val_dataset, 
        batch_size=args.batch_size, 
        shuffle=DATA_CONFIG['shuffle_val']
    )
    
    # Get dataset name from file path
    dataset_name = os.path.basename(args.dataset_path).replace('.h5', '')
    
    # Initialize metrics file
    metrics_path = os.path.join(args.metrics_dir, f"{dataset_name}_metrics.csv")
    
    # Print dataset information
    print("="*50)
    print("DATASET INFORMATION")
    print("="*50)
    print(f"Dataset file: {args.dataset_path}")
    print(f"Dataset name: {dataset_name}")
    print(f"Total samples: {num_samples}")
    print(f"Points per sample: {points_per_sample}")
    print(f"Training samples: {train_size} ({train_size/num_samples*100:.1f}%)")
    print(f"Validation samples: {val_size} ({val_size/num_samples*100:.1f}%)")
    print(f"Batch size: {args.batch_size}")
    print(f"Number of epochs: {args.epochs}")
    print(f"Number of classes: {args.num_classes}")
    print(f"Grid size: {DATA_CONFIG['grid_size']}")
    print("="*50)
    
    # Print model configuration
    print("MODEL CONFIGURATION")
    print("="*50)
    for key, value in MODEL_CONFIG.items():
        print(f"{key}: {value}")
    print("="*50)
    
    # Print training configuration
    print("TRAINING CONFIGURATION")
    print("="*50)
    for key, value in TRAINING_CONFIG.items():
        print(f"{key}: {value}")
    print("="*50)
    
    # Initialize model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Point Transformer V3 model with segmentation head
    model = PointTransformerV3(**MODEL_CONFIG).to(device)
    
    # Set model to float32
    model.float()
    
    # Print model information
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params:,} total, {trainable_params:,} trainable")
    
    # Loss and optimizer
    criterion = SegmentationLoss(
        alpha=LOSS_CONFIG['class_weights'], 
        gamma=LOSS_CONFIG['focal_gamma'], 
        dice=LOSS_CONFIG['use_dice_loss'], 
        num_classes=args.num_classes
    ).to(device)
    
    optimizer = optim.Adam(
        model.parameters(), 
        lr=TRAINING_CONFIG['learning_rate'], 
        weight_decay=TRAINING_CONFIG['weight_decay']
    )
    
    scheduler = torch.optim.lr_scheduler.CyclicLR(
        optimizer, 
        base_lr=TRAINING_CONFIG['scheduler_base_lr'], 
        max_lr=TRAINING_CONFIG['scheduler_max_lr'], 
        step_size_up=TRAINING_CONFIG['scheduler_step_size_up'], 
        cycle_momentum=False
    )
    
    # Metrics
    mcc_metric = MulticlassMatthewsCorrCoef(num_classes=args.num_classes).to(device)
    
    # Track best model and all saved models
    best_iou = 0.0
    saved_models = []  # List to store paths of all saved models
    
    # Initialize metrics storage
    train_loss = []
    train_accuracy = []
    train_mcc = []
    train_iou = []
    valid_loss = []
    valid_accuracy = []
    valid_mcc = []
    valid_iou = []
    epoch_times = []  # Store time for each epoch
    
    # Track total training time
    total_training_start_time = time.time()
    
    # Training loop
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        print("-"*50)
        
        # Start timing the epoch
        epoch_start_time = time.time()
        
        # Training phase
        model.train()
        _train_loss = []
        _train_accuracy = []
        _train_mcc = []
        _train_iou = []
        
        num_train_batches = len(train_dataloader)
        for i, (batch_points, batch_labels) in enumerate(train_dataloader):
            # Move data to device
            batch_points = batch_points.to(device).float()  # Ensure float32
            batch_labels = batch_labels.to(device)
            
            # Convert labels from one-hot to class indices
            if batch_labels.dim() == 3:  # One-hot encoded
                batch_labels = torch.argmax(batch_labels, dim=2)
            else:
                # Ensure labels are long type
                batch_labels = batch_labels.long()
            
            # Prepare point data for Point Transformer
            point_dict, flat_labels = prepare_point_data(
                batch_points, batch_labels, i, grid_size=DATA_CONFIG['grid_size']
            )
            
            optimizer.zero_grad()
            
            # Forward pass through Point Transformer
            logits = model(point_dict)
            
            # Check for NaN or Inf in logits
            if torch.isnan(logits).any() or torch.isinf(logits).any():
                print(f"Warning: NaN or Inf in logits at batch {i}, epoch {epoch}")
                print(f"Logits min: {logits.min().item()}, max: {logits.max().item()}")
                continue
            
            # Reshape predictions to match original point structure
            batch_size, num_points = batch_labels.shape
            preds_reshaped = logits.reshape(batch_size, num_points, -1)
            
            # Get predicted classes
            pred_choice = torch.argmax(preds_reshaped, dim=2)
            
            # Compute loss
            loss = criterion(preds_reshaped, batch_labels, pred_choice)
            
            # Check for abnormal loss values
            if torch.isnan(loss) or torch.isinf(loss) or loss > 1000:
                print(f"Warning: Abnormal loss value: {loss.item()} at batch {i}, epoch {epoch}")
                continue
            
            # Backward pass
            loss.backward()
            
            # Add gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=TRAINING_CONFIG['gradient_clip_max_norm'])
            
            optimizer.step()
            scheduler.step()
            
            # Metrics
            correct = pred_choice.eq(batch_labels.data).cpu().sum()
            accuracy = correct / float(batch_size * num_points)
            mcc = mcc_metric(preds_reshaped.transpose(2, 1), batch_labels)
            iou = compute_iou(batch_labels, pred_choice, args.num_classes)  # Pass num_classes
            
            _train_loss.append(loss.item())
            _train_accuracy.append(accuracy)
            _train_mcc.append(mcc.item())
            _train_iou.append(iou.item())
            
            if (i + 1) % 100 == 0 or i == num_train_batches - 1:
                print(f'\t [{epoch}: {i+1}/{num_train_batches}] ' \
                      + f'train loss: {loss.item():.4f} ' \
                      + f'accuracy: {accuracy:.4f} ' \
                      + f'mcc: {mcc.item():.4f} ' \
                      + f'iou: {iou.item():.4f}')
        
        # Average training metrics
        train_loss.append(np.mean(_train_loss))
        train_accuracy.append(np.mean(_train_accuracy))
        train_mcc.append(np.mean(_train_mcc))
        train_iou.append(np.mean(_train_iou))
        
        # Calculate and store epoch time
        epoch_time = time.time() - epoch_start_time
        epoch_times.append(epoch_time)
        
        print(f'Train Loss: {train_loss[-1]:.4f} | ' \
              + f'Train Accuracy: {train_accuracy[-1]:.4f} | ' \
              + f'Train MCC: {train_mcc[-1]:.4f} | ' \
              + f'Train IOU: {train_iou[-1]:.4f} | ' \
              + f'Epoch Time: {epoch_time:.2f}s')
        
        # Validation phase
        model.eval()
        _valid_loss = []
        _valid_accuracy = []
        _valid_mcc = []
        _valid_iou = []
        
        num_val_batches = len(val_dataloader)
        with torch.no_grad():
            for i, (batch_points, batch_labels) in enumerate(val_dataloader):
                # Move data to device
                batch_points = batch_points.to(device).float()  # Ensure float32
                batch_labels = batch_labels.to(device)
                
                # Convert labels from one-hot to class indices
                if batch_labels.dim() == 3:  # One-hot encoded
                    batch_labels = torch.argmax(batch_labels, dim=2)
                else:
                    # Ensure labels are long type
                    batch_labels = batch_labels.long()
                
                # Prepare point data for Point Transformer
                point_dict, flat_labels = prepare_point_data(
                    batch_points, batch_labels, i, grid_size=DATA_CONFIG['grid_size']
                )
                
                # Forward pass through Point Transformer
                logits = model(point_dict)
                
                # Reshape predictions to match original point structure
                batch_size, num_points = batch_labels.shape
                preds_reshaped = logits.reshape(batch_size, num_points, -1)
                
                # Get predicted classes
                pred_choice = torch.argmax(preds_reshaped, dim=2)
                
                # Compute loss
                loss = criterion(preds_reshaped, batch_labels, pred_choice)
                
                # Metrics
                correct = pred_choice.eq(batch_labels.data).cpu().sum()
                accuracy = correct / float(batch_size * num_points)
                mcc = mcc_metric(preds_reshaped.transpose(2, 1), batch_labels)
                iou = compute_iou(batch_labels, pred_choice, args.num_classes)  # Pass num_classes
                
                _valid_loss.append(loss.item())
                _valid_accuracy.append(accuracy)
                _valid_mcc.append(mcc.item())
                _valid_iou.append(iou.item())
                
                if (i + 1) % 100 == 0 or i == num_val_batches - 1:
                    print(f'\t [{epoch}: {i+1}/{num_val_batches}] ' \
                          + f'val loss: {loss.item():.4f} ' \
                          + f'accuracy: {accuracy:.4f} ' \
                          + f'mcc: {mcc.item():.4f} ' \
                          + f'iou: {iou.item():.4f}')
        
        # Average validation metrics
        valid_loss.append(np.mean(_valid_loss))
        valid_accuracy.append(np.mean(_valid_accuracy))
        valid_mcc.append(np.mean(_valid_mcc))
        valid_iou.append(np.mean(_valid_iou))
        
        print(f'Valid Loss: {valid_loss[-1]:.4f} | ' \
              + f'Valid Accuracy: {valid_accuracy[-1]:.4f} | ' \
              + f'Valid MCC: {valid_mcc[-1]:.4f} | ' \
              + f'Valid IOU: {valid_iou[-1]:.4f}')
        
        # Save model if it's the best so far
        if valid_iou[-1] >= best_iou:
            best_iou = valid_iou[-1]
            model_name = f"point_transformer_v3_{dataset_name}_model_{epoch}.pth"
            model_folder = os.path.join(args.model_save_path, model_name.replace('.pth', ''))
            
            # Create model folder
            os.makedirs(model_folder, exist_ok=True)
            
            # Save model
            model_path = os.path.join(model_folder, model_name)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_iou': best_iou,
                'train_loss': train_loss,
                'valid_loss': valid_loss,
                'model_config': MODEL_CONFIG,
                'training_config': TRAINING_CONFIG,
                'loss_config': LOSS_CONFIG,
                'data_config': DATA_CONFIG,
            }, model_path)
            print(f"Saved best model to {model_path}")
            
            # Save metrics
            metrics = {
                'train_loss': train_loss,
                'train_accuracy': train_accuracy,
                'train_mcc': train_mcc,
                'train_iou': train_iou,
                'valid_loss': valid_loss,
                'valid_accuracy': valid_accuracy,
                'valid_mcc': valid_mcc,
                'valid_iou': valid_iou,
                'epoch_time': epoch_times,
                'best_iou': best_iou,
                'best_epoch': epoch,
                'num_samples': num_samples,
                'num_points_per_sample': points_per_sample,
                'batch_size': args.batch_size,
                'epochs': args.epochs,
                'num_classes': args.num_classes,
                'grid_size': DATA_CONFIG['grid_size']
            }
            
            # Save metrics as CSV in the model directory
            save_metrics_to_csv(metrics, os.path.join(model_folder, 'metrics.csv'))
            
            # Save model configuration
            model_config_info = {
                "model": "Point Transformer V3",
                "input_channels": MODEL_CONFIG['in_channels'],
                "num_classes": args.num_classes,
                "encoder_depths": MODEL_CONFIG['enc_depths'],
                "encoder_channels": MODEL_CONFIG['enc_channels'],
                "decoder_depths": MODEL_CONFIG['dec_depths'],
                "decoder_channels": MODEL_CONFIG['dec_channels'],
                "mlp_ratio": MODEL_CONFIG['mlp_ratio'],
                "grid_size": DATA_CONFIG['grid_size'],
                "learning_rate": TRAINING_CONFIG['learning_rate'],
                "weight_decay": TRAINING_CONFIG['weight_decay'],
                "drop_path": MODEL_CONFIG['drop_path'],
                "enable_flash": MODEL_CONFIG['enable_flash'],
                "enable_rpe": MODEL_CONFIG['enable_rpe'],
            }
            
            with open(os.path.join(model_folder, "model_config.txt"), 'w') as f:
                for key, value in model_config_info.items():
                    f.write(f"{key}: {value}\n")
            
            # Save dataset information
            dataset_info = {
                "Dataset file": args.dataset_path,
                "Dataset name": dataset_name,
                "Total samples": num_samples,
                "Points per sample": points_per_sample,
                "Training samples": train_size,
                "Validation samples": val_size,
                "Batch size": args.batch_size,
                "Epochs": args.epochs,
                "Number of classes": args.num_classes,
                "Best validation IoU": valid_iou[-1],
                "Model saved at epoch": epoch,
                "Split type": f"Sequential (first {TRAINING_CONFIG['train_split_ratio']*100:.0f}% train, last {(1-TRAINING_CONFIG['train_split_ratio'])*100:.0f}% val)",
                "Grid size": DATA_CONFIG['grid_size']
            }
            
            with open(os.path.join(model_folder, "dataset_info.txt"), 'w') as f:
                for key, value in dataset_info.items():
                    f.write(f"{key}: {value}\n")
            
            # Add to list of saved models
            saved_models.append(model_folder)
            
            print(f"Saved metrics and configuration to {model_folder}")
        
        # Pause to cool down (optional)
        time.sleep(TRAINING_CONFIG['cooldown_time'])
    
    # Calculate total training time
    total_training_time = time.time() - total_training_start_time
    
    # After all epochs, update all saved model folders with the complete metrics
    print("\nUpdating all saved model folders with complete metrics...")
    for model_folder in saved_models:
        final_metrics = {
            'train_loss': train_loss,
            'train_accuracy': train_accuracy,
            'train_mcc': train_mcc,
            'train_iou': train_iou,
            'valid_loss': valid_loss,
            'valid_accuracy': valid_accuracy,
            'valid_mcc': valid_mcc,
            'valid_iou': valid_iou,
            'epoch_time': epoch_times,
            'best_iou': best_iou,
            'best_epoch': epoch,
            'num_samples': num_samples,
            'num_points_per_sample': points_per_sample,
            'batch_size': args.batch_size,
            'epochs': args.epochs,
            'num_classes': args.num_classes,
            'total_training_time': total_training_time
        }
        
        save_metrics_to_csv(final_metrics, os.path.join(model_folder, 'metrics.csv'))
        print(f"Updated {model_folder}")
    
    # Save final metrics
    final_metrics_filename = f"point_transformer_v3_{dataset_name}_metrics.csv"
    final_metrics_path = os.path.join(args.metrics_dir, final_metrics_filename)
    final_metrics = {
        'train_loss': train_loss,
        'train_accuracy': train_accuracy,
        'train_mcc': train_mcc,
        'train_iou': train_iou,
        'valid_loss': valid_loss,
        'valid_accuracy': valid_accuracy,
        'valid_mcc': valid_mcc,
        'valid_iou': valid_iou,
        'epoch_time': epoch_times,
        'best_iou': best_iou,
        'best_epoch': epoch,
        'num_samples': num_samples,
        'num_points_per_sample': points_per_sample,
        'batch_size': args.batch_size,
        'epochs': args.epochs,
        'num_classes': args.num_classes,
        'total_training_time': total_training_time
    }
    save_metrics_to_csv(final_metrics, final_metrics_path)
    
    print("\nTraining completed successfully!")
    print(f"Total training time: {total_training_time:.2f} seconds ({total_training_time/60:.2f} minutes)")
    print(f"Complete metrics saved to: {final_metrics_path}")
    print(f"Best validation IoU: {best_iou:.4f}")
    print(f"Split type: Sequential (first {TRAINING_CONFIG['train_split_ratio']*100:.0f}% for training, last {(1-TRAINING_CONFIG['train_split_ratio'])*100:.0f}% for validation)")
    print(f"Model: Point Transformer V3 with {total_params:,} parameters")

if __name__ == "__main__":
    main()