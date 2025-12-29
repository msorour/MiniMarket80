# python item_pointMLP_segmentation.py ~/MiniMarket80/segmentation/object_segmentation_dataset/20480/biscuit_spread_lotus_400gm_5410126116953_1000_2048_segmentation_20480_10000.h5 ~/MiniMarket80/segmentation/object_segmentation_models/ --batch_size 8 --epochs 1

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
import math

# Import the consolidated PointMLP implementation
from item_pointMLP import PointMLP, pointMLP


# ============================================================================
# CONFIGURATION PARAMETERS - Modify these as needed
# ============================================================================

# Model Architecture Parameters
MODEL_CONFIG = {
    'points': 2048,              # Number of input points
    'embed_dim': 64,             # Embedding dimension
    'groups': 1,                 # Number of groups for convolution
    'res_expansion': 1.0,        # Expansion ratio for residual blocks
    'activation': 'relu',        # Activation function
    'bias': True,                # Whether to use bias
    'use_xyz': True,             # Whether to use xyz coordinates
    'normalize': 'anchor',       # Normalization method ('center' or 'anchor')
    'dim_expansion': [2, 2, 2, 2],      # Dimension expansion ratios
    'pre_blocks': [2, 2, 2, 2],         # Pre-extraction blocks per stage
    'pos_blocks': [2, 2, 2, 2],         # Position extraction blocks per stage
    'k_neighbors': [32, 32, 32, 32],    # K-neighbors per stage
    'reducers': [4, 4, 4, 4],           # Reduction factors per stage
    'de_dims': [512, 256, 128],         # Decoder dimensions (3 elements for 3 decoder stages)
    'de_blocks': [2, 2, 2],            # Decoder blocks per stage
    'gmp_dim': 64,               # Global max pooling dimension
    'cls_dim': 64,               # Class label dimension
}

# Training Parameters
TRAINING_CONFIG = {
    'batch_size': 8,             # Batch size for training
    'epochs': 50,                # Number of training epochs
    'learning_rate': 0.001,      # Initial learning rate
    'weight_decay': 1e-4,        # Weight decay for optimizer
    'scheduler_type': 'cyclic',  # 'cyclic', 'step', or 'cosine'
    'base_lr': 0.0001,          # Base learning rate for cyclic scheduler
    'max_lr': 0.01,             # Max learning rate for cyclic scheduler
    'step_size_up': 2000,       # Step size up for cyclic scheduler
    'train_split': 0.9,         # Training split ratio
    'num_workers': 4,           # Number of data loading workers
    'pin_memory': True,         # Pin memory for faster data transfer
}

# Loss Function Parameters
LOSS_CONFIG = {
    'use_focal_loss': True,      # Whether to use focal loss
    'focal_gamma': 2,            # Gamma parameter for focal loss
    'use_dice_loss': True,       # Whether to use dice loss
    'class_weights': None,       # Class weights (None for equal weights)
}

# Data Augmentation Parameters
AUGMENTATION_CONFIG = {
    'use_augmentation': False,   # Whether to use data augmentation
    'random_rotation': False,    # Random rotation augmentation
    'random_jitter': False,      # Random jitter augmentation
    'random_scale': False,       # Random scale augmentation
}

# ============================================================================


class SegmentationDataset(Dataset):
    """Dataset class for point cloud segmentation"""
    
    def __init__(self, hdf5_file, augment=False):
        self.hdf5_file = hdf5_file
        with h5py.File(hdf5_file, 'r') as f:
            self.seg_points = np.array(f['seg_points'])
            self.seg_colors = np.array(f['seg_colors'])
            self.seg_labels = np.array(f['seg_labels'])
        
        self.num_samples = self.seg_points.shape[0]
        self.points_per_sample = self.seg_points.shape[1]
        self.augment = augment
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        points = self.seg_points[idx]
        colors = self.seg_colors[idx]
        labels = self.seg_labels[idx]
        
        # Apply augmentation if enabled
        if self.augment and AUGMENTATION_CONFIG['use_augmentation']:
            points, colors = self.augment_data(points, colors)
        
        return points, colors, labels
    
    def augment_data(self, points, colors):
        """Apply data augmentation"""
        if AUGMENTATION_CONFIG['random_rotation']:
            # Random rotation around z-axis
            theta = np.random.uniform(0, 2 * np.pi)
            rotation_matrix = np.array([
                [np.cos(theta), -np.sin(theta), 0],
                [np.sin(theta), np.cos(theta), 0],
                [0, 0, 1]
            ])
            points = points @ rotation_matrix.T
        
        if AUGMENTATION_CONFIG['random_jitter']:
            # Random jitter
            points += np.random.normal(0, 0.02, size=points.shape)
        
        if AUGMENTATION_CONFIG['random_scale']:
            # Random scale
            scale = np.random.uniform(0.8, 1.2)
            points *= scale
        
        return points, colors


def compute_iou(targets, preds, num_classes=2):
    """Compute Intersection over Union for multi-class segmentation"""
    ious = []
    for class_idx in range(num_classes):
        pred_mask = (preds == class_idx)
        target_mask = (targets == class_idx)
        
        intersection = (pred_mask & target_mask).float().sum()
        union = (pred_mask | target_mask).float().sum()
        
        class_iou = (intersection + 1e-6) / (union + 1e-6)
        ious.append(class_iou)
    
    return torch.mean(torch.stack(ious))


class SegmentationLoss(nn.Module):
    """Custom loss function for segmentation"""
    
    def __init__(self, alpha=None, gamma=2, dice=True, num_classes=2):
        super().__init__()
        self.gamma = gamma
        self.dice = dice
        self.num_classes = num_classes
        
        if alpha is None:
            alpha = torch.ones(num_classes)
        self.alpha = torch.tensor(alpha, dtype=torch.float32)
        
        self.ce_loss = nn.CrossEntropyLoss(weight=self.alpha)
    
    def forward(self, preds, targets, pred_choice=None):
        """
        Compute loss
        
        Args:
            preds: predictions [B, N, num_classes]
            targets: ground truth labels [B, N]
            pred_choice: predicted class indices [B, N]
        """
        batch_size, num_points, num_classes = preds.shape
        preds_flat = preds.reshape(-1, num_classes)
        targets_flat = targets.reshape(-1)
        
        # Cross entropy loss
        ce_loss = self.ce_loss(preds_flat, targets_flat)
        
        # Focal loss component
        if LOSS_CONFIG['use_focal_loss'] and self.gamma > 0:
            log_softmax = F.log_softmax(preds_flat, dim=-1)
            softmax = F.softmax(preds_flat, dim=-1)
            
            targets_one_hot = F.one_hot(targets_flat, num_classes=self.num_classes)
            true_class_probs = torch.sum(softmax * targets_one_hot, dim=-1)
            
            focal_weight = (1 - true_class_probs) ** self.gamma
            focal_loss = -torch.sum(focal_weight * torch.sum(targets_one_hot * log_softmax, dim=-1)) / len(targets_flat)
            
            ce_loss = focal_loss
        
        # Dice loss component
        dice_loss = 0
        if LOSS_CONFIG['use_dice_loss'] and self.dice and pred_choice is not None:
            for class_idx in range(self.num_classes):
                pred_mask = (pred_choice == class_idx).float()
                target_mask = (targets == class_idx).float()
                
                intersection = (pred_mask * target_mask).sum()
                union = pred_mask.sum() + target_mask.sum() + 1e-6
                
                dice_loss += 1 - (2 * intersection) / union
            
            dice_loss /= self.num_classes
        
        total_loss = ce_loss
        if LOSS_CONFIG['use_dice_loss']:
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


def prepare_batch_data(batch_points, batch_colors, batch_labels):
    """
    Prepare batch data for PointMLP model
    
    Args:
        batch_points: [B, N, 3]
        batch_colors: [B, N, 3]
        batch_labels: [B, N] or [B, N, num_classes]
    Returns:
        points: [B, 3, N]
        normals: [B, 3, N] (using colors as normals)
        labels: [B, N]
    """
    # Transpose to [B, 3, N] format
    points = batch_points.permute(0, 2, 1)
    normals = batch_colors.permute(0, 2, 1)
    
    # Convert labels from one-hot to class indices if needed
    if batch_labels.dim() == 3:
        labels = torch.argmax(batch_labels, dim=2)
    else:
        labels = batch_labels.long()
    
    return points, normals, labels


def main():
    # Set up argument parser
    parser = argparse.ArgumentParser(description='Train pointMLP for segmentation')
    parser.add_argument('dataset_path', type=str, help='Path to segmentation dataset HDF5 file')
    parser.add_argument('model_save_path', type=str, help='Path to save trained models')
    parser.add_argument('--batch_size', type=int, default=TRAINING_CONFIG['batch_size'], 
                        help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=TRAINING_CONFIG['epochs'], 
                        help='Number of epochs to train')
    parser.add_argument('--metrics_dir', type=str, default='./metrics', 
                        help='Directory to save metrics')
    parser.add_argument('--num_classes', type=int, default=2, 
                        help='Number of segmentation classes')
    
    args = parser.parse_args()
    
    # Create directories if they don't exist
    os.makedirs(args.model_save_path, exist_ok=True)
    os.makedirs(args.metrics_dir, exist_ok=True)
    
    # Load dataset
    dataset = SegmentationDataset(args.dataset_path, augment=AUGMENTATION_CONFIG['use_augmentation'])
    num_samples = dataset.num_samples
    points_per_sample = dataset.points_per_sample
    
    # Sequential split: first 90% for training, last 10% for validation
    train_size = int(TRAINING_CONFIG['train_split'] * num_samples)
    val_size = num_samples - train_size
    
    train_indices = list(range(train_size))
    val_indices = list(range(train_size, num_samples))
    
    train_dataset = torch.utils.data.Subset(dataset, train_indices)
    val_dataset = torch.utils.data.Subset(dataset, val_indices)
    
    # Create data loaders
    train_dataloader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True,
        num_workers=TRAINING_CONFIG['num_workers'],
        pin_memory=TRAINING_CONFIG['pin_memory']
    )
    val_dataloader = DataLoader(
        val_dataset, 
        batch_size=args.batch_size, 
        shuffle=False,
        num_workers=TRAINING_CONFIG['num_workers'],
        pin_memory=TRAINING_CONFIG['pin_memory']
    )
    
    # Get dataset name from file path
    dataset_name = os.path.basename(args.dataset_path).replace('.h5', '')
    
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
    print("="*50)
    
    # Initialize model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Create PointMLP model with configuration
    model = PointMLP(
        num_classes=args.num_classes,
        points=MODEL_CONFIG['points'],
        embed_dim=MODEL_CONFIG['embed_dim'],
        groups=MODEL_CONFIG['groups'],
        res_expansion=MODEL_CONFIG['res_expansion'],
        activation=MODEL_CONFIG['activation'],
        bias=MODEL_CONFIG['bias'],
        use_xyz=MODEL_CONFIG['use_xyz'],
        normalize=MODEL_CONFIG['normalize'],
        dim_expansion=MODEL_CONFIG['dim_expansion'],
        pre_blocks=MODEL_CONFIG['pre_blocks'],
        pos_blocks=MODEL_CONFIG['pos_blocks'],
        k_neighbors=MODEL_CONFIG['k_neighbors'],
        reducers=MODEL_CONFIG['reducers'],
        de_dims=MODEL_CONFIG['de_dims'],
        de_blocks=MODEL_CONFIG['de_blocks'],
        gmp_dim=MODEL_CONFIG['gmp_dim'],
        cls_dim=MODEL_CONFIG['cls_dim']
    ).to(device)
    
    # Print model information
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params:,} total, {trainable_params:,} trainable")
    
    # Loss and optimizer
    class_weights = LOSS_CONFIG['class_weights']
    if class_weights is None:
        class_weights = np.ones(args.num_classes)
    
    criterion = SegmentationLoss(
        alpha=class_weights, 
        gamma=LOSS_CONFIG['focal_gamma'], 
        dice=LOSS_CONFIG['use_dice_loss'], 
        num_classes=args.num_classes
    ).to(device)
    
    optimizer = optim.Adam(
        model.parameters(), 
        lr=TRAINING_CONFIG['learning_rate'], 
        weight_decay=TRAINING_CONFIG['weight_decay']
    )
    
    # Learning rate scheduler
    if TRAINING_CONFIG['scheduler_type'] == 'cyclic':
        scheduler = torch.optim.lr_scheduler.CyclicLR(
            optimizer, 
            base_lr=TRAINING_CONFIG['base_lr'], 
            max_lr=TRAINING_CONFIG['max_lr'], 
            step_size_up=TRAINING_CONFIG['step_size_up'], 
            cycle_momentum=False
        )
    elif TRAINING_CONFIG['scheduler_type'] == 'step':
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    elif TRAINING_CONFIG['scheduler_type'] == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    else:
        scheduler = None
    
    # Metrics
    mcc_metric = MulticlassMatthewsCorrCoef(num_classes=args.num_classes).to(device)
    
    # Track best model
    best_iou = 0.0
    saved_models = []
    
    # Initialize metrics storage
    train_loss = []
    train_accuracy = []
    train_mcc = []
    train_iou = []
    valid_loss = []
    valid_accuracy = []
    valid_mcc = []
    valid_iou = []
    epoch_times = []
    
    # Track total training time
    total_training_start_time = time.time()
    
    # Training loop
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        print("-"*50)
        
        epoch_start_time = time.time()
        
        # Training phase
        model.train()
        _train_loss = []
        _train_accuracy = []
        _train_mcc = []
        _train_iou = []
        
        num_train_batches = len(train_dataloader)
        for i, (batch_points, batch_colors, batch_labels) in enumerate(train_dataloader):
            # Move data to device
            batch_points = batch_points.to(device).float()
            batch_colors = batch_colors.to(device).float()
            batch_labels = batch_labels.to(device)
            
            # Prepare data for PointMLP
            points, normals, labels = prepare_batch_data(batch_points, batch_colors, batch_labels)
            
            # Create dummy class labels (16-dimensional one-hot encoding)
            # For simplicity, we use zeros. In practice, this should be actual class labels
            cls_label = torch.zeros(points.shape[0], 16, device=device)
            
            optimizer.zero_grad()
            
            # Forward pass
            logits = model(points, normals, cls_label)
            
            # Get predicted classes
            pred_choice = torch.argmax(logits, dim=2)
            
            # Compute loss
            loss = criterion(logits, labels, pred_choice)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            if scheduler is not None and TRAINING_CONFIG['scheduler_type'] == 'cyclic':
                scheduler.step()
            
            # Metrics
            correct = pred_choice.eq(labels.data).cpu().sum()
            accuracy = correct / float(labels.numel())
            mcc = mcc_metric(logits.transpose(2, 1), labels)
            iou = compute_iou(labels, pred_choice, args.num_classes)
            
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
        
        # Step scheduler (for non-cyclic schedulers)
        if scheduler is not None and TRAINING_CONFIG['scheduler_type'] != 'cyclic':
            scheduler.step()
        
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
            for i, (batch_points, batch_colors, batch_labels) in enumerate(val_dataloader):
                batch_points = batch_points.to(device).float()
                batch_colors = batch_colors.to(device).float()
                batch_labels = batch_labels.to(device)
                
                points, normals, labels = prepare_batch_data(batch_points, batch_colors, batch_labels)
                cls_label = torch.zeros(points.shape[0], 16, device=device)
                
                logits = model(points, normals, cls_label)
                pred_choice = torch.argmax(logits, dim=2)
                loss = criterion(logits, labels, pred_choice)
                
                correct = pred_choice.eq(labels.data).cpu().sum()
                accuracy = correct / float(labels.numel())
                mcc = mcc_metric(logits.transpose(2, 1), labels)
                iou = compute_iou(labels, pred_choice, args.num_classes)
                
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
            model_name = f"pointMLP_{dataset_name}_model_{epoch}.pth"
            model_folder = os.path.join(args.model_save_path, model_name.replace('.pth', ''))
            
            os.makedirs(model_folder, exist_ok=True)
            
            model_path = os.path.join(model_folder, model_name)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
                'best_iou': best_iou,
                'train_loss': train_loss,
                'valid_loss': valid_loss,
                'model_config': MODEL_CONFIG,
                'training_config': TRAINING_CONFIG,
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
            }
            save_metrics_to_csv(metrics, os.path.join(model_folder, 'metrics.csv'))
            
            # Save configuration
            with open(os.path.join(model_folder, "model_config.txt"), 'w') as f:
                f.write("MODEL CONFIGURATION\n")
                f.write("="*50 + "\n")
                for key, value in MODEL_CONFIG.items():
                    f.write(f"{key}: {value}\n")
                f.write("\nTRAINING CONFIGURATION\n")
                f.write("="*50 + "\n")
                for key, value in TRAINING_CONFIG.items():
                    f.write(f"{key}: {value}\n")
                f.write("\nLOSS CONFIGURATION\n")
                f.write("="*50 + "\n")
                for key, value in LOSS_CONFIG.items():
                    f.write(f"{key}: {value}\n")
            
            saved_models.append(model_folder)
    
    # Calculate total training time
    total_training_time = time.time() - total_training_start_time
    
    # Save final metrics
    final_metrics_filename = f"pointMLP_{dataset_name}_metrics.csv"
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
    }
    save_metrics_to_csv(final_metrics, final_metrics_path)
    
    print("\nTraining completed successfully!")
    print(f"Total training time: {total_training_time:.2f} seconds ({total_training_time/60:.2f} minutes)")
    print(f"Complete metrics saved to: {final_metrics_path}")
    print(f"Best validation IoU: {best_iou:.4f}")
    print(f"Model: pointMLP with {total_params:,} parameters")


if __name__ == "__main__":
    main()