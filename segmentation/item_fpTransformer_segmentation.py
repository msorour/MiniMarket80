# python item_fpTransformer_segmentation.py ~/MiniMarket80/segmentation/object_segmentation_dataset/20480/biscuit_spread_lotus_400gm_5410126116953_1000_2048_segmentation_20480_10000.h5 ~/MiniMarket80/segmentation/object_segmentation_models/ --batch_size 8 --epochs 1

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

# Import the Fast Point Transformer implementation
from item_fpTransformer import FastPointTransformer, FastPointTransformerSmall, FastPointTransformerSmaller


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


class LinearWarmupCosineAnnealingLR(torch.optim.lr_scheduler._LRScheduler):
    """
    Linear warmup followed by cosine annealing learning rate scheduler.
    Matches the original FPT implementation.
    """
    def __init__(self, optimizer, warmup_steps, max_steps, eta_min=0, last_epoch=-1):
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.eta_min = eta_min
        super(LinearWarmupCosineAnnealingLR, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_steps:
            # Linear warmup
            alpha = self.last_epoch / self.warmup_steps
            return [base_lr * alpha for base_lr in self.base_lrs]
        else:
            # Cosine annealing
            progress = (self.last_epoch - self.warmup_steps) / (self.max_steps - self.warmup_steps)
            return [
                self.eta_min + (base_lr - self.eta_min) * 0.5 * (1 + math.cos(math.pi * progress))
                for base_lr in self.base_lrs
            ]


def save_metrics_to_csv(metrics, csv_path):
    """Save metrics dictionary to a CSV file"""
    with open(csv_path, 'w', newline='') as csvfile:
        fieldnames = ['step', 'train_loss', 'train_accuracy', 'train_mcc', 'train_iou', 
                      'valid_loss', 'valid_accuracy', 'valid_mcc', 'valid_iou', 'step_time']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for step_idx in range(len(metrics['train_loss'])):
            row = {
                'step': step_idx + 1,
                'train_loss': metrics['train_loss'][step_idx],
                'train_accuracy': metrics['train_accuracy'][step_idx],
                'train_mcc': metrics['train_mcc'][step_idx],
                'train_iou': metrics['train_iou'][step_idx],
                'valid_loss': metrics['valid_loss'][step_idx] if step_idx < len(metrics['valid_loss']) else '',
                'valid_accuracy': metrics['valid_accuracy'][step_idx] if step_idx < len(metrics['valid_accuracy']) else '',
                'valid_mcc': metrics['valid_mcc'][step_idx] if step_idx < len(metrics['valid_mcc']) else '',
                'valid_iou': metrics['valid_iou'][step_idx] if step_idx < len(metrics['valid_iou']) else '',
                'step_time': metrics['step_time'][step_idx] if 'step_time' in metrics and step_idx < len(metrics['step_time']) else ''
            }
            writer.writerow(row)


def main():
    # Set up argument parser
    parser = argparse.ArgumentParser(description='Train Fast Point Transformer for segmentation')
    parser.add_argument('dataset_path', type=str, help='Path to segmentation dataset HDF5 file')
    parser.add_argument('model_save_path', type=str, help='Path to save trained models')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size for training (default: 8)')
    parser.add_argument('--epochs', type=int, default=None, help='Number of training epochs')
    parser.add_argument('--max_steps', type=int, default=None, help='Maximum training steps (overrides epochs if set)')
    parser.add_argument('--metrics_dir', type=str, default='./metrics', help='Directory to save metrics')
    parser.add_argument('--num_classes', type=int, default=2, help='Number of segmentation classes')

    # Fast Point Transformer model configuration parameters
    parser.add_argument('--in_channels', type=int, default=3, help='Input feature channels (3 for RGB, 0 for no features)')
    parser.add_argument('--model_size', type=str, default='base', choices=['base', 'small', 'smaller'], 
                        help='Model size variant')
    parser.add_argument('--voxel_size', type=float, default=0.02, help='Voxel size for quantization (default: 0.02 for ScanNet)')

    # Architecture parameters
    parser.add_argument('--layers', type=int, nargs='+', default=None, 
                        help='Number of blocks in each stage (8 values)')
    parser.add_argument('--planes', type=int, nargs='+', default=None, 
                        help='Feature dimensions for each stage (8 values)')

    # Training hyperparameters (matching original FPT)
    parser.add_argument('--lr', type=float, default=0.1, help='Initial learning rate (default: 0.1 for SGD)')
    parser.add_argument('--momentum', type=float, default=0.9, help='SGD momentum (default: 0.9)')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay (default: 1e-4)')
    parser.add_argument('--warmup_steps_ratio', type=float, default=0.1, help='Warmup steps ratio (default: 0.1)')
    parser.add_argument('--eta_min', type=float, default=0.0, help='Minimum learning rate for cosine annealing')

    # Validation and logging
    parser.add_argument('--val_every_n_steps', type=int, default=None, help='Validate every N steps (default: auto-calculated)')
    parser.add_argument('--log_every_n_steps', type=int, default=100, help='Log every N steps')
    parser.add_argument('--save_every_n_steps', type=int, default=None, help='Save checkpoint every N steps (default: auto-calculated)')

    args = parser.parse_args()

    # Validate that either epochs or max_steps is provided
    if args.epochs is None and args.max_steps is None:
        parser.error("Either --epochs or --max_steps must be specified")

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

    # Calculate steps per epoch
    steps_per_epoch = len(train_dataloader)

    # Calculate max_steps from epochs if not provided
    if args.max_steps is None:
        args.max_steps = args.epochs * steps_per_epoch
        print(f"Calculated max_steps: {args.max_steps} ({args.epochs} epochs × {steps_per_epoch} steps/epoch)")
    else:
        args.epochs = args.max_steps // steps_per_epoch
        print(f"Training for {args.max_steps} steps (approximately {args.epochs} epochs)")

    # Auto-calculate validation and save intervals if not provided
    if args.val_every_n_steps is None:
        args.val_every_n_steps = steps_per_epoch  # Validate once per epoch

    if args.save_every_n_steps is None:
        args.save_every_n_steps = steps_per_epoch * 5  # Save every 5 epochs

    # Get dataset name from file path
    dataset_name = os.path.basename(args.dataset_path).replace('.h5', '')

    # Initialize metrics file
    metrics_path = os.path.join(args.metrics_dir, f"{dataset_name}_fpt_metrics.csv")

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
    print(f"Steps per epoch: {steps_per_epoch}")
    print(f"Number of epochs: {args.epochs}")
    print(f"Maximum steps: {args.max_steps}")
    print(f"Number of classes: {args.num_classes}")
    print("="*50)

    # Print model configuration
    print("\nMODEL CONFIGURATION")
    print("="*50)
    print(f"Model: Fast Point Transformer ({args.model_size})")
    print(f"Input channels: {args.in_channels}")
    print(f"Voxel size: {args.voxel_size}")
    if args.layers:
        print(f"Layers: {args.layers}")
    if args.planes:
        print(f"Planes: {args.planes}")
    print("="*50)

    # Print training configuration
    print("\nTRAINING CONFIGURATION (Original FPT Parameters)")
    print("="*50)
    print(f"Optimizer: SGD")
    print(f"Learning rate: {args.lr}")
    print(f"Momentum: {args.momentum}")
    print(f"Weight decay: {args.weight_decay}")
    print(f"Scheduler: LinearWarmupCosineAnnealing")
    print(f"Warmup steps ratio: {args.warmup_steps_ratio}")
    print(f"Warmup steps: {int(args.warmup_steps_ratio * args.max_steps)}")
    print(f"Loss: CrossEntropyLoss")
    print(f"Validate every: {args.val_every_n_steps} steps (~{args.val_every_n_steps/steps_per_epoch:.1f} epochs)")
    print(f"Save checkpoint every: {args.save_every_n_steps} steps (~{args.save_every_n_steps/steps_per_epoch:.1f} epochs)")
    print("="*50)

    # Initialize model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")

    # Select model variant
    if args.model_size == 'small':
        ModelClass = FastPointTransformerSmall
    elif args.model_size == 'smaller':
        ModelClass = FastPointTransformerSmaller
    else:
        ModelClass = FastPointTransformer

    # Create model
    model_kwargs = {
        'in_channels': args.in_channels,
        'out_channels': args.num_classes
    }

    if args.layers is not None:
        model_kwargs['layers'] = tuple(args.layers)
    if args.planes is not None:
        model_kwargs['planes'] = tuple(args.planes)

    model = ModelClass(**model_kwargs).to(device)

    # Set model to float32
    model.float()

    # Print model information
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params:,} total, {trainable_params:,} trainable")

    # Loss function (original FPT uses simple CrossEntropyLoss)
    criterion = nn.CrossEntropyLoss(ignore_index=255)

    # Optimizer (original FPT uses SGD)
    optimizer = optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay
    )

    # Learning rate scheduler (original FPT uses LinearWarmupCosineAnnealing)
    warmup_steps = int(args.warmup_steps_ratio * args.max_steps)
    scheduler = LinearWarmupCosineAnnealingLR(
        optimizer,
        warmup_steps=warmup_steps,
        max_steps=args.max_steps,
        eta_min=args.eta_min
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
    step_times = []

    # Track total training time
    total_training_start_time = time.time()

    # Training loop (step-based, not epoch-based)
    global_step = 0
    train_iter = iter(train_dataloader)
    current_epoch = 0

    print(f"\nStarting training for {args.epochs} epochs ({args.max_steps} steps)...")
    print("="*50)

    while global_step < args.max_steps:
        model.train()
        step_start_time = time.time()

        # Get next batch
        try:
            batch_points, batch_labels = next(train_iter)
        except StopIteration:
            # Restart iterator when epoch ends
            current_epoch += 1
            train_iter = iter(train_dataloader)
            batch_points, batch_labels = next(train_iter)
            print(f"\n--- Epoch {current_epoch}/{args.epochs} completed ---\n")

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
        features = batch_points[:, :, 3:3+args.in_channels]  # [B, N, in_channels]

        optimizer.zero_grad()

        # Forward pass through Fast Point Transformer
        # Note: FPT processes one sample at a time in current implementation
        batch_preds = []
        for b in range(xyz.shape[0]):
            xyz_single = xyz[b:b+1]  # [1, N, 3]
            features_single = features[b:b+1]  # [1, N, in_channels]

            preds_single = model(xyz_single, features_single, voxel_size=args.voxel_size)  # [1, N, num_classes]
            batch_preds.append(preds_single)

        preds = torch.cat(batch_preds, dim=0)  # [B, N, num_classes]

        # Check for NaN or Inf in predictions
        if torch.isnan(preds).any() or torch.isinf(preds).any():
            print(f"Warning: NaN or Inf in predictions at step {global_step}")
            print(f"Preds min: {preds.min().item()}, max: {preds.max().item()}")
            continue

        # Get predicted classes
        pred_choice = torch.argmax(preds, dim=2)  # [B, N]

        # Reshape for loss calculation
        preds_flat = preds.reshape(-1, args.num_classes)  # [B*N, num_classes]
        labels_flat = batch_labels.reshape(-1)  # [B*N]

        # Compute loss
        loss = criterion(preds_flat, labels_flat)

        # Check for abnormal loss values
        if torch.isnan(loss) or torch.isinf(loss) or loss > 1000:
            print(f"Warning: Abnormal loss value: {loss.item()} at step {global_step}")
            continue

        # Backward pass
        loss.backward()

        # Add gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        scheduler.step()

        # Metrics
        batch_size, num_points = batch_labels.shape
        correct = pred_choice.eq(batch_labels.data).cpu().sum()
        accuracy = correct / float(batch_size * num_points)

        # MCC calculation
        mcc = mcc_metric(preds_flat, labels_flat)

        iou = compute_iou(batch_labels, pred_choice, args.num_classes)

        train_loss.append(loss.item())
        train_accuracy.append(accuracy.item())
        train_mcc.append(mcc.item())
        train_iou.append(iou.item())

        step_time = time.time() - step_start_time
        step_times.append(step_time)

        global_step += 1

        # Logging
        if global_step % args.log_every_n_steps == 0:
            current_lr = scheduler.get_last_lr()[0]
            epoch_progress = (global_step % steps_per_epoch) / steps_per_epoch * 100
            print(f'Epoch [{current_epoch+1}/{args.epochs}] Step [{global_step}/{args.max_steps}] ({epoch_progress:.1f}%) ' \
                  + f'Loss: {loss.item():.4f} ' \
                  + f'Acc: {accuracy:.4f} ' \
                  + f'MCC: {mcc.item():.4f} ' \
                  + f'IoU: {iou.item():.4f} ' \
                  + f'LR: {current_lr:.6f} ' \
                  + f'Time: {step_time:.2f}s')

        # Validation
        if global_step % args.val_every_n_steps == 0:
            print(f"\nValidation at step {global_step} (Epoch {current_epoch+1})...")
            model.eval()
            _valid_loss = []
            _valid_accuracy = []
            _valid_mcc = []
            _valid_iou = []

            with torch.no_grad():
                for batch_points, batch_labels in val_dataloader:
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
                    features = batch_points[:, :, 3:3+args.in_channels]  # [B, N, in_channels]

                    # Forward pass through Fast Point Transformer
                    batch_preds = []
                    for b in range(xyz.shape[0]):
                        xyz_single = xyz[b:b+1]  # [1, N, 3]
                        features_single = features[b:b+1]  # [1, N, in_channels]

                        preds_single = model(xyz_single, features_single, voxel_size=args.voxel_size)  # [1, N, num_classes]
                        batch_preds.append(preds_single)

                    preds = torch.cat(batch_preds, dim=0)  # [B, N, num_classes]

                    # Get predicted classes
                    pred_choice = torch.argmax(preds, dim=2)  # [B, N]

                    # Reshape for loss calculation
                    preds_flat = preds.reshape(-1, args.num_classes)
                    labels_flat = batch_labels.reshape(-1)

                    # Compute loss
                    loss = criterion(preds_flat, labels_flat)

                    # Metrics
                    batch_size, num_points = batch_labels.shape
                    correct = pred_choice.eq(batch_labels.data).cpu().sum()
                    accuracy = correct / float(batch_size * num_points)

                    mcc = mcc_metric(preds_flat, labels_flat)
                    iou = compute_iou(batch_labels, pred_choice, args.num_classes)

                    _valid_loss.append(loss.item())
                    _valid_accuracy.append(accuracy.item())
                    _valid_mcc.append(mcc.item())
                    _valid_iou.append(iou.item())

            # Average validation metrics
            val_loss_avg = np.mean(_valid_loss)
            val_acc_avg = np.mean(_valid_accuracy)
            val_mcc_avg = np.mean(_valid_mcc)
            val_iou_avg = np.mean(_valid_iou)

            valid_loss.append(val_loss_avg)
            valid_accuracy.append(val_acc_avg)
            valid_mcc.append(val_mcc_avg)
            valid_iou.append(val_iou_avg)

            print(f'Validation - Loss: {val_loss_avg:.4f} | ' \
                  + f'Acc: {val_acc_avg:.4f} | ' \
                  + f'MCC: {val_mcc_avg:.4f} | ' \
                  + f'IoU: {val_iou_avg:.4f}\n')

            # Save model if it's the best so far
            if val_iou_avg >= best_iou:
                best_iou = val_iou_avg
                model_name = f"fpt_{dataset_name}_epoch_{current_epoch+1}_step_{global_step}.pth"
                model_folder = os.path.join(args.model_save_path, model_name.replace('.pth', ''))

                # Create model folder
                os.makedirs(model_folder, exist_ok=True)

                # Save model
                model_path = os.path.join(model_folder, model_name)
                torch.save({
                    'epoch': current_epoch + 1,
                    'step': global_step,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'best_iou': best_iou,
                    'train_loss': train_loss,
                    'valid_loss': valid_loss,
                    'model_config': {
                        'num_classes': args.num_classes,
                        'in_channels': args.in_channels,
                        'model_size': args.model_size,
                        'voxel_size': args.voxel_size,
                        'layers': model.layers,
                        'planes': model.planes
                    }
                }, model_path)
                print(f"✓ Saved best model to {model_path}\n")

                # Save model configuration
                model_config = {
                    "model": f"Fast Point Transformer ({args.model_size})",
                    "input_channels": args.in_channels,
                    "num_classes": args.num_classes,
                    "voxel_size": args.voxel_size,
                    "layers": str(model.layers),
                    "planes": str(model.planes),
                    "init_dim": model.INIT_DIM,
                    "enc_dim": model.ENC_DIM,
                    "optimizer": "SGD",
                    "learning_rate": args.lr,
                    "momentum": args.momentum,
                    "weight_decay": args.weight_decay,
                    "scheduler": "LinearWarmupCosineAnnealing",
                    "warmup_steps": warmup_steps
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
                    "Max steps": args.max_steps,
                    "Number of classes": args.num_classes,
                    "Best validation IoU": val_iou_avg,
                    "Model saved at epoch": current_epoch + 1,
                    "Model saved at step": global_step,
                    "Split type": "Sequential (first 90% train, last 10% val)"
                }

                with open(os.path.join(model_folder, "dataset_info.txt"), 'w') as f:
                    for key, value in dataset_info.items():
                        f.write(f"{key}: {value}\n")

                # Add to list of saved models
                saved_models.append(model_folder)

        # Periodic checkpoint saving
        if global_step % args.save_every_n_steps == 0:
            checkpoint_name = f"fpt_{dataset_name}_checkpoint_epoch_{current_epoch+1}_step_{global_step}.pth"
            checkpoint_path = os.path.join(args.model_save_path, checkpoint_name)
            torch.save({
                'epoch': current_epoch + 1,
                'step': global_step,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_iou': best_iou,
            }, checkpoint_path)
            print(f"✓ Saved checkpoint to {checkpoint_path}")

    # Calculate total training time
    total_training_time = time.time() - total_training_start_time

    # Save final metrics
    final_metrics_filename = f"fpt_{dataset_name}_metrics.csv"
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
        'step_time': step_times,
        'best_iou': best_iou,
        'num_samples': num_samples,
        'num_points_per_sample': points_per_sample,
        'batch_size': args.batch_size,
        'epochs': args.epochs,
        'max_steps': args.max_steps,
        'num_classes': args.num_classes,
        'total_training_time': total_training_time
    }
    save_metrics_to_csv(final_metrics, final_metrics_path)

    print("\n" + "="*50)
    print("TRAINING COMPLETED!")
    print("="*50)
    print(f"Total training time: {total_training_time:.2f} seconds ({total_training_time/3600:.2f} hours)")
    print(f"Total epochs: {current_epoch + 1}")
    print(f"Total steps: {global_step}")
    print(f"Complete metrics saved to: {final_metrics_path}")
    print(f"Best validation IoU: {best_iou:.4f}")
    print(f"Model: Fast Point Transformer with {total_params:,} parameters")
    print("="*50)


if __name__ == "__main__":
    main()