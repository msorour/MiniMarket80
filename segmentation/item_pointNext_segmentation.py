# python item_pointNext_segmentation.py ~/MiniMarket80/segmentation/object_segmentation_dataset/20480/biscuit_spread_lotus_400gm_5410126116953_1000_2048_segmentation_20480_10000.h5 ~/MiniMarket80/segmentation/object_segmentation_models/ --batch_size 4 --epochs 1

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

# Import the PointNeXt implementation
from item_pointNext import PointNeXt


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
    """Custom loss function for segmentation with PointNeXt"""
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
        # preds shape: (batch_size, num_classes, num_points)
        # targets shape: (batch_size, num_points)
        
        # Reshape predictions and targets for cross entropy calculation
        batch_size, num_classes, num_points = preds.shape
        preds_flat = preds.permute(0, 2, 1).reshape(-1, num_classes)  # (batch_size * num_points, num_classes)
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


def main():
    # Set up argument parser
    parser = argparse.ArgumentParser(description='Train PointNeXt for segmentation')
    parser.add_argument('dataset_path', type=str, help='Path to segmentation dataset HDF5 file')
    parser.add_argument('model_save_path', type=str, help='Path to save trained models')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=1, help='Number of epochs to train')
    parser.add_argument('--metrics_dir', type=str, default='./metrics', help='Directory to save metrics')
    parser.add_argument('--num_classes', type=int, default=2, help='Number of segmentation classes')
    
    # PointNeXt model configuration parameters
    parser.add_argument('--in_channels', type=int, default=6, help='Input feature channels (3 for xyz + 3 for rgb)')
    parser.add_argument('--use_xyz', type=bool, default=True, help='Use xyz coordinates as features')
    parser.add_argument('--use_knn', type=bool, default=False, help='Use KNN instead of ball query')
    parser.add_argument('--use_res', type=bool, default=True, help='Use residual connections (InvResMLP)')
    parser.add_argument('--expansion', type=int, default=4, help='Expansion ratio for InvResMLP')
    
    # Encoder configuration
    parser.add_argument('--enc_npoints', type=int, nargs='+', default=[2048, 512, 128, 32], help='Number of points in each encoder layer')
    parser.add_argument('--enc_radius', type=float, nargs='+', default=[0.02, 0.05, 0.1, 0.3], help='Radius for ball query in each encoder layer')
    parser.add_argument('--enc_nsample', type=int, nargs='+', default=[32, 32, 32, 32], help='Number of samples in each ball in encoder')
    
    # Training hyperparameters
    parser.add_argument('--lr', type=float, default=0.001, help='Initial learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay')
    parser.add_argument('--dropout', type=float, default=0.5, help='Dropout rate')
    parser.add_argument('--focal_gamma', type=float, default=2.0, help='Focal loss gamma parameter')
    parser.add_argument('--use_dice_loss', type=bool, default=True, help='Use dice loss')
    
    # Learning rate scheduler
    parser.add_argument('--scheduler', type=str, default='cyclic', choices=['cyclic', 'step', 'cosine'], 
                        help='Learning rate scheduler type')
    parser.add_argument('--step_size', type=int, default=20, help='Step size for StepLR scheduler')
    parser.add_argument('--gamma_scheduler', type=float, default=0.5, help='Gamma for StepLR scheduler')
    
    args = parser.parse_args()
    
    # Create directories if they don't exist
    os.makedirs(args.model_save_path, exist_ok=True)
    os.makedirs(args.metrics_dir, exist_ok=True)
    
    # Load dataset
    dataset = SegmentationDataset(args.dataset_path)
    num_samples = dataset.num_samples
    points_per_sample = dataset.points_per_sample
    
    # Sequential split: first 90% for training, last 10% for validation
    train_size = int(0.9 * num_samples)
    val_size = num_samples - train_size
    
    # Create sequential subsets
    train_indices = list(range(train_size))
    val_indices = list(range(train_size, num_samples))
    
    train_dataset = torch.utils.data.Subset(dataset, train_indices)
    val_dataset = torch.utils.data.Subset(dataset, val_indices)
    
    # Create data loaders
    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Get dataset name from file path
    dataset_name = os.path.basename(args.dataset_path).replace('.h5', '')
    
    # Initialize metrics file
    metrics_path = os.path.join(args.metrics_dir, f"{dataset_name}_pointnext_metrics.csv")
    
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
    
    # Print model configuration
    print("\nMODEL CONFIGURATION")
    print("="*50)
    print(f"Model: PointNeXt")
    print(f"Input channels: {args.in_channels}")
    print(f"Use XYZ: {args.use_xyz}")
    print(f"Use KNN: {args.use_knn}")
    print(f"Use Residual: {args.use_res}")
    print(f"Expansion: {args.expansion}")
    print(f"Encoder npoints: {args.enc_npoints}")
    print(f"Encoder radius: {args.enc_radius}")
    print(f"Encoder nsample: {args.enc_nsample}")
    print("="*50)
    
    # Initialize model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")
    
    # Define encoder channels based on number of encoder layers
    num_enc_layers = len(args.enc_npoints)
    enc_channels = [
        [64, 64, 128],
        [128, 128, 256],
        [256, 256, 512],
        [512, 512, 1024]
    ][:num_enc_layers]
    
    # Define decoder channels
    dec_channels = [
        [256, 256],
        [256, 256],
        [256, 128],
        [128, 128, 128]
    ][:num_enc_layers]
    
    # PointNeXt model
    model = PointNeXt(
        num_classes=args.num_classes,
        in_channels=args.in_channels,
        use_xyz=args.use_xyz,
        use_knn=args.use_knn,
        use_res=args.use_res,
        expansion=args.expansion,
        enc_npoints=args.enc_npoints,
        enc_radius=args.enc_radius,
        enc_nsample=args.enc_nsample,
        enc_channels=enc_channels,
        dec_channels=dec_channels
    ).to(device)
    
    # Set model to float32
    model.float()
    
    # Print model information
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params:,} total, {trainable_params:,} trainable")
    
    # Loss and optimizer
    criterion = SegmentationLoss(
        alpha=np.ones(args.num_classes), 
        gamma=args.focal_gamma, 
        dice=args.use_dice_loss, 
        num_classes=args.num_classes
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # Learning rate scheduler
    if args.scheduler == 'cyclic':
        scheduler = torch.optim.lr_scheduler.CyclicLR(
            optimizer, base_lr=args.lr/10, max_lr=args.lr, 
            step_size_up=2000, cycle_momentum=False
        )
    elif args.scheduler == 'step':
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=args.step_size, gamma=args.gamma_scheduler
        )
    else:  # cosine
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs
        )
    
    # Metrics
    mcc_metric = MulticlassMatthewsCorrCoef(num_classes=args.num_classes).to(device)
    
    # Track best model and all saved models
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
            batch_points = batch_points.to(device).float()
            batch_labels = batch_labels.to(device)
            
            # Convert labels from one-hot to class indices
            if batch_labels.dim() == 3:  # One-hot encoded
                batch_labels = torch.argmax(batch_labels, dim=2)
            else:
                batch_labels = batch_labels.long()
            
            # Separate coordinates and features
            # batch_points shape: [B, N, 6] (3 coords + 3 colors)
            xyz = batch_points[:, :, :3]  # [B, N, 3]
            features = batch_points[:, :, 3:]  # [B, N, 3]
            
            optimizer.zero_grad()
            
            # Forward pass through PointNeXt
            # Model expects [B, 3, N] for xyz and [B, C, N] for features
            xyz = xyz.permute(0, 2, 1)  # [B, 3, N]
            features = features.permute(0, 2, 1)  # [B, C, N]
            
            preds = model(xyz, features)  # [B, num_classes, N]
            
            # Check for NaN or Inf in predictions
            if torch.isnan(preds).any() or torch.isinf(preds).any():
                print(f"Warning: NaN or Inf in predictions at batch {i}, epoch {epoch}")
                print(f"Preds min: {preds.min().item()}, max: {preds.max().item()}")
                continue
            
            # Get predicted classes
            pred_choice = torch.argmax(preds, dim=1)  # [B, N]
            
            # Compute loss
            loss = criterion(preds, batch_labels, pred_choice)
            
            # Check for abnormal loss values
            if torch.isnan(loss) or torch.isinf(loss) or loss > 1000:
                print(f"Warning: Abnormal loss value: {loss.item()} at batch {i}, epoch {epoch}")
                continue
            
            # Backward pass
            loss.backward()
            
            # Add gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            if args.scheduler == 'cyclic':
                scheduler.step()
            
            # Metrics
            batch_size, num_points = batch_labels.shape
            correct = pred_choice.eq(batch_labels.data).cpu().sum()
            accuracy = correct / float(batch_size * num_points)
            
            # Reshape for MCC calculation
            preds_for_mcc = preds.permute(0, 2, 1).reshape(-1, args.num_classes)
            labels_for_mcc = batch_labels.reshape(-1)
            mcc = mcc_metric(preds_for_mcc, labels_for_mcc)
            
            iou = compute_iou(batch_labels, pred_choice, args.num_classes)
            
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
        
        # Step scheduler for non-cyclic schedulers
        if args.scheduler != 'cyclic':
            scheduler.step()
        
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
                batch_points = batch_points.to(device).float()
                batch_labels = batch_labels.to(device)
                
                # Convert labels from one-hot to class indices
                if batch_labels.dim() == 3:  # One-hot encoded
                    batch_labels = torch.argmax(batch_labels, dim=2)
                else:
                    batch_labels = batch_labels.long()
                
                # Separate coordinates and features
                xyz = batch_points[:, :, :3]  # [B, N, 3]
                features = batch_points[:, :, 3:]  # [B, N, 3]
                
                # Forward pass through PointNeXt
                xyz = xyz.permute(0, 2, 1)  # [B, 3, N]
                features = features.permute(0, 2, 1)  # [B, C, N]
                
                preds = model(xyz, features)  # [B, num_classes, N]
                
                # Get predicted classes
                pred_choice = torch.argmax(preds, dim=1)  # [B, N]
                
                # Compute loss
                loss = criterion(preds, batch_labels, pred_choice)
                
                # Metrics
                batch_size, num_points = batch_labels.shape
                correct = pred_choice.eq(batch_labels.data).cpu().sum()
                accuracy = correct / float(batch_size * num_points)
                
                # Reshape for MCC calculation
                preds_for_mcc = preds.permute(0, 2, 1).reshape(-1, args.num_classes)
                labels_for_mcc = batch_labels.reshape(-1)
                mcc = mcc_metric(preds_for_mcc, labels_for_mcc)
                
                iou = compute_iou(batch_labels, pred_choice, args.num_classes)
                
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
            model_name = f"pointnext_{dataset_name}_model_{epoch}.pth"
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
                'model_config': {
                    'num_classes': args.num_classes,
                    'in_channels': args.in_channels,
                    'use_xyz': args.use_xyz,
                    'use_knn': args.use_knn,
                    'use_res': args.use_res,
                    'expansion': args.expansion,
                    'enc_npoints': args.enc_npoints,
                    'enc_radius': args.enc_radius,
                    'enc_nsample': args.enc_nsample,
                    'enc_channels': enc_channels,
                    'dec_channels': dec_channels
                }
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
                'num_classes': args.num_classes
            }
            
            # Save metrics as CSV in the model directory
            save_metrics_to_csv(metrics, os.path.join(model_folder, 'metrics.csv'))
            
            # Save model configuration
            model_config = {
                "model": "PointNeXt",
                "input_channels": args.in_channels,
                "num_classes": args.num_classes,
                "use_xyz": args.use_xyz,
                "use_knn": args.use_knn,
                "use_residual": args.use_res,
                "expansion": args.expansion,
                "encoder_npoints": args.enc_npoints,
                "encoder_radius": args.enc_radius,
                "encoder_nsample": args.enc_nsample,
                "encoder_channels": enc_channels,
                "decoder_channels": dec_channels
            }
            
            with open(os.path.join(model_folder, "model_config.txt"), 'w') as f:
                for key, value in model_config.items():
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
                "Split type": "Sequential (first 90% train, last 10% val)"
            }
            
            with open(os.path.join(model_folder, "dataset_info.txt"), 'w') as f:
                for key, value in dataset_info.items():
                    f.write(f"{key}: {value}\n")
            
            # Add to list of saved models
            saved_models.append(model_folder)
            
            print(f"Saved metrics and configuration to {model_folder}")
    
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
    final_metrics_filename = f"pointnext_{dataset_name}_metrics.csv"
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
    print("Split type: Sequential (first 90% for training, last 10% for validation)")
    print(f"Model: PointNeXt with {total_params:,} parameters")


if __name__ == "__main__":
    main()