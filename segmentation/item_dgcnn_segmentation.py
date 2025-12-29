# python item_dgcnn_segmentation.py ~/MiniMarket80/segmentation/object_segmentation_dataset/20480/biscuit_spread_lotus_400gm_5410126116953_1000_2048_segmentation_20480_10000.h5 ~/MiniMarket80/segmentation/object_segmentation_models/ --batch_size 8 --epochs 1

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

from item_dgcnn import DGCNN_seg, SegmentationLoss, compute_iou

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
        
        points_colors = np.concatenate([points, colors], axis=1)
        
        return points_colors, labels

def save_metrics_to_csv(metrics, csv_path):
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
    parser = argparse.ArgumentParser(description='Train DGCNN for segmentation')
    parser.add_argument('dataset_path', type=str, help='Path to segmentation dataset HDF5 file')
    parser.add_argument('model_save_path', type=str, help='Path to save trained models')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs to train')
    parser.add_argument('--metrics_dir', type=str, default='./metrics', help='Directory to save metrics')
    parser.add_argument('--num_classes', type=int, default=2, help='Number of segmentation classes')
    parser.add_argument('--k', type=int, default=20, help='Number of nearest neighbors for DGCNN')
    parser.add_argument('--emb_dims', type=int, default=1024, help='Embedding dimensions for DGCNN')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--dropout', type=float, default=0.5, help='Dropout rate')
    parser.add_argument('--use_sgd', action='store_true', help='Use SGD optimizer instead of Adam')
    
    args = parser.parse_args()
    
    os.makedirs(args.model_save_path, exist_ok=True)
    os.makedirs(args.metrics_dir, exist_ok=True)
    
    dataset = SegmentationDataset(args.dataset_path)
    num_samples = dataset.num_samples
    points_per_sample = dataset.points_per_sample
    
    train_size = int(0.9 * num_samples)
    val_size = num_samples - train_size
    
    train_indices = list(range(train_size))
    val_indices = list(range(train_size, num_samples))
    
    train_dataset = torch.utils.data.Subset(dataset, train_indices)
    val_dataset = torch.utils.data.Subset(dataset, val_indices)
    
    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    dataset_name = os.path.basename(args.dataset_path).replace('.h5', '')
    metrics_path = os.path.join(args.metrics_dir, f"{dataset_name}_metrics.csv")
    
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
    print(f"DGCNN k: {args.k}")
    print(f"DGCNN embedding dimensions: {args.emb_dims}")
    print("="*50)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    class Args:
        def __init__(self):
            self.k = args.k
            self.emb_dims = args.emb_dims
            self.dropout = args.dropout
    
    model_args = Args()
    model = DGCNN_seg(model_args, num_classes=args.num_classes).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params:,} total, {trainable_params:,} trainable")
    
    criterion = SegmentationLoss(alpha=np.ones(args.num_classes), gamma=1, dice=True, num_classes=args.num_classes).to(device)
    
    if args.use_sgd:
        optimizer = optim.SGD(model.parameters(), lr=args.lr*100, momentum=0.9, weight_decay=1e-4)
    else:
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    
    scheduler = torch.optim.lr_scheduler.CyclicLR(
        optimizer, base_lr=0.0001, max_lr=0.01, 
        step_size_up=2000, cycle_momentum=False
    )
    
    mcc_metric = MulticlassMatthewsCorrCoef(num_classes=args.num_classes).to(device)
    
    best_iou = 0.0
    saved_models = []
    
    train_loss = []
    train_accuracy = []
    train_mcc = []
    train_iou = []
    valid_loss = []
    valid_accuracy = []
    valid_mcc = []
    valid_iou = []
    epoch_times = []
    
    total_training_start_time = time.time()
    
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        print("-"*50)
        
        epoch_start_time = time.time()
        
        model.train()
        _train_loss = []
        _train_accuracy = []
        _train_mcc = []
        _train_iou = []
        
        num_train_batches = len(train_dataloader)
        for i, (batch_points, batch_labels) in enumerate(train_dataloader):
            batch_points = batch_points.to(device).float()
            batch_labels = batch_labels.to(device)
            
            if batch_labels.dim() == 3:
                batch_labels = torch.argmax(batch_labels, dim=2)
            else:
                batch_labels = batch_labels.long()
            
            batch_points = batch_points.permute(0, 2, 1)
            
            optimizer.zero_grad()
            
            logits = model(batch_points)
            
            if torch.isnan(logits).any() or torch.isinf(logits).any():
                print(f"Warning: NaN or Inf in logits at batch {i}, epoch {epoch}")
                continue
            
            pred_choice = torch.argmax(logits, dim=2)
            
            loss = criterion(logits, batch_labels, pred_choice)
            
            if torch.isnan(loss) or torch.isinf(loss) or loss > 1000:
                print(f"Warning: Abnormal loss value: {loss.item()} at batch {i}, epoch {epoch}")
                continue
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            scheduler.step()
            
            correct = pred_choice.eq(batch_labels.data).cpu().sum()
            accuracy = correct / float(batch_labels.shape[0] * batch_labels.shape[1])
            mcc = mcc_metric(logits.transpose(2, 1), batch_labels)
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
        
        train_loss.append(np.mean(_train_loss))
        train_accuracy.append(np.mean(_train_accuracy))
        train_mcc.append(np.mean(_train_mcc))
        train_iou.append(np.mean(_train_iou))
        
        epoch_time = time.time() - epoch_start_time
        epoch_times.append(epoch_time)
        
        print(f'Train Loss: {train_loss[-1]:.4f} | ' \
              + f'Train Accuracy: {train_accuracy[-1]:.4f} | ' \
              + f'Train MCC: {train_mcc[-1]:.4f} | ' \
              + f'Train IOU: {train_iou[-1]:.4f} | ' \
              + f'Epoch Time: {epoch_time:.2f}s')
        
        model.eval()
        _valid_loss = []
        _valid_accuracy = []
        _valid_mcc = []
        _valid_iou = []
        
        num_val_batches = len(val_dataloader)
        with torch.no_grad():
            for i, (batch_points, batch_labels) in enumerate(val_dataloader):
                batch_points = batch_points.to(device).float()
                batch_labels = batch_labels.to(device)
                
                if batch_labels.dim() == 3:
                    batch_labels = torch.argmax(batch_labels, dim=2)
                else:
                    batch_labels = batch_labels.long()
                
                batch_points = batch_points.permute(0, 2, 1)
                
                logits = model(batch_points)
                
                pred_choice = torch.argmax(logits, dim=2)
                
                loss = criterion(logits, batch_labels, pred_choice)
                
                correct = pred_choice.eq(batch_labels.data).cpu().sum()
                accuracy = correct / float(batch_labels.shape[0] * batch_labels.shape[1])
                mcc = mcc_metric(logits.transpose(2, 1), batch_labels)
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
        
        valid_loss.append(np.mean(_valid_loss))
        valid_accuracy.append(np.mean(_valid_accuracy))
        valid_mcc.append(np.mean(_valid_mcc))
        valid_iou.append(np.mean(_valid_iou))
        
        print(f'Valid Loss: {valid_loss[-1]:.4f} | ' \
              + f'Valid Accuracy: {valid_accuracy[-1]:.4f} | ' \
              + f'Valid MCC: {valid_mcc[-1]:.4f} | ' \
              + f'Valid IOU: {valid_iou[-1]:.4f}')
        
        if valid_iou[-1] >= best_iou:
            best_iou = valid_iou[-1]
            model_name = f"dgcnn_{dataset_name}_model_{epoch}.pth"
            model_folder = os.path.join(args.model_save_path, model_name.replace('.pth', ''))
            
            os.makedirs(model_folder, exist_ok=True)
            
            model_path = os.path.join(model_folder, model_name)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_iou': best_iou,
                'train_loss': train_loss,
                'valid_loss': valid_loss
            }, model_path)
            print(f"Saved best model to {model_path}")
            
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
                'k': args.k,
                'emb_dims': args.emb_dims
            }
            
            save_metrics_to_csv(metrics, os.path.join(model_folder, 'metrics.csv'))
            
            model_config = {
                "model": "DGCNN",
                "input_channels": 6,
                "num_classes": args.num_classes,
                "k": args.k,
                "emb_dims": args.emb_dims,
                "dropout": args.dropout
            }
            
            with open(os.path.join(model_folder, "model_config.txt"), 'w') as f:
                for key, value in model_config.items():
                    f.write(f"{key}: {value}\n")
            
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
            
            saved_models.append(model_folder)
            
            print(f"Saved metrics and configuration to {model_folder}")
        
        time.sleep(60)
    
    total_training_time = time.time() - total_training_start_time
    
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
            'k': args.k,
            'emb_dims': args.emb_dims,
            'total_training_time': total_training_time
        }
        
        save_metrics_to_csv(final_metrics, os.path.join(model_folder, 'metrics.csv'))
        print(f"Updated {model_folder}")
    
    final_metrics_filename = f"dgcnn_{dataset_name}_metrics.csv"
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
        'k': args.k,
        'emb_dims': args.emb_dims,
        'total_training_time': total_training_time
    }
    save_metrics_to_csv(final_metrics, final_metrics_path)
    
    print("\nTraining completed successfully!")
    print(f"Total training time: {total_training_time:.2f} seconds ({total_training_time/60:.2f} minutes)")
    print(f"Complete metrics saved to: {final_metrics_path}")
    print(f"Best validation IoU: {best_iou:.4f}")
    print("Split type: Sequential (first 90% for training, last 10% for validation)")
    print(f"Model: DGCNN with {total_params:,} parameters")

if __name__ == "__main__":
    main()