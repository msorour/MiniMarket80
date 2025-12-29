import argparse
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import re

def clean_tensor_string(x):
    """Extract numeric value from tensor string"""
    if isinstance(x, str):
        # Find all numbers in the string
        numbers = re.findall(r"tensor\((\d+\.\d+)\)", x)
        if numbers:
            # Take the first number found
            return float(numbers[0])
        else:
            # If no tensor pattern, try to convert the whole string
            try:
                return float(x)
            except:
                return np.nan
    return x

def clean_metrics_data(df):
    """Clean the metrics data by converting tensor strings to floats"""
    # Columns that should be numeric
    numeric_columns = ['loss', 'accuracy', 'mcc', 'iou']
    
    for col in numeric_columns:
        if col in df.columns:
            # Apply cleaning function to each cell
            df[col] = df[col].apply(clean_tensor_string)
            # Convert to numeric, coercing errors to NaN
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    return df

def plot_mean_metrics(metrics_file, output_dir=None):
    """Plot mean metrics per epoch from CSV file"""
    # Read metrics from CSV
    df = pd.read_csv(metrics_file)
    
    # Clean the data
    df = clean_metrics_data(df)
    
    # Create output directory if not provided
    if output_dir is None:
        output_dir = os.path.dirname(metrics_file)
    os.makedirs(output_dir, exist_ok=True)
    
    # Get dataset name from file path
    dataset_name = os.path.basename(metrics_file).replace('_metrics.csv', '')
    
    # Group by epoch and phase, then compute mean for each metric
    grouped = df.groupby(['epoch', 'phase']).mean().reset_index()
    
    # Separate training and validation metrics
    train_df = grouped[grouped['phase'] == 'train']
    val_df = grouped[grouped['phase'] == 'val']
    
    # Get all epochs
    epochs = sorted(df['epoch'].unique())
    
    # Create figure with subplots
    fig, axs = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(f'Mean Metrics Evolution - {dataset_name}', fontsize=16)
    
    # Plot loss
    axs[0, 0].plot(train_df['epoch'], train_df['loss'], 'b-o', label='Train Loss', markersize=6)
    axs[0, 0].plot(val_df['epoch'], val_df['loss'], 'r-o', label='Val Loss', markersize=6)
    axs[0, 0].set_title('Mean Loss per Epoch')
    axs[0, 0].set_xlabel('Epoch')
    axs[0, 0].set_ylabel('Loss')
    axs[0, 0].legend()
    axs[0, 0].grid(True, alpha=0.3)
    
    # Plot accuracy
    axs[0, 1].plot(train_df['epoch'], train_df['accuracy'], 'b-o', label='Train Accuracy', markersize=6)
    axs[0, 1].plot(val_df['epoch'], val_df['accuracy'], 'r-o', label='Val Accuracy', markersize=6)
    axs[0, 1].set_title('Mean Accuracy per Epoch')
    axs[0, 1].set_xlabel('Epoch')
    axs[0, 1].set_ylabel('Accuracy')
    axs[0, 1].legend()
    axs[0, 1].grid(True, alpha=0.3)
    
    # Plot MCC
    axs[1, 0].plot(train_df['epoch'], train_df['mcc'], 'b-o', label='Train MCC', markersize=6)
    axs[1, 0].plot(val_df['epoch'], val_df['mcc'], 'r-o', label='Val MCC', markersize=6)
    axs[1, 0].set_title('Mean Matthews Correlation Coefficient per Epoch')
    axs[1, 0].set_xlabel('Epoch')
    axs[1, 0].set_ylabel('MCC')
    axs[1, 0].legend()
    axs[1, 0].grid(True, alpha=0.3)
    
    # Plot IoU
    axs[1, 1].plot(train_df['epoch'], train_df['iou'], 'b-o', label='Train IoU', markersize=6)
    axs[1, 1].plot(val_df['epoch'], val_df['iou'], 'r-o', label='Val IoU', markersize=6)
    axs[1, 1].set_title('Mean Intersection over Union per Epoch')
    axs[1, 1].set_xlabel('Epoch')
    axs[1, 1].set_ylabel('IoU')
    axs[1, 1].legend()
    axs[1, 1].grid(True, alpha=0.3)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save figure
    output_path = os.path.join(output_dir, f"{dataset_name}_mean_metrics_plot.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved mean metrics plot to {output_path}")
    
    # Show plot
    plt.show()

def print_summary_statistics(metrics_file):
    """Print summary statistics for the metrics"""
    # Read metrics from CSV
    df = pd.read_csv(metrics_file)
    
    # Clean the data
    df = clean_metrics_data(df)
    
    # Group by epoch and phase, then compute mean and std
    grouped = df.groupby(['epoch', 'phase']).agg({
        'loss': ['mean', 'std'],
        'accuracy': ['mean', 'std'],
        'mcc': ['mean', 'std'],
        'iou': ['mean', 'std']
    }).reset_index()
    
    # Flatten multi-level columns
    grouped.columns = ['_'.join(col).strip() if col[1] else col[0] for col in grouped.columns.values]
    
    print("\nSummary Statistics (Mean ± Std per Epoch):")
    print("="*80)
    
    for epoch in sorted(df['epoch'].unique()):
        print(f"\nEpoch {epoch}:")
        print("-" * 40)
        
        train_data = grouped[(grouped['epoch'] == epoch) & (grouped['phase'] == 'train')]
        val_data = grouped[(grouped['epoch'] == epoch) & (grouped['phase'] == 'val')]
        
        if not train_data.empty:
            train_row = train_data.iloc[0]
            print(f"Train - Loss: {train_row['loss_mean']:.4f} ± {train_row['loss_std']:.4f} | "
                  f"Accuracy: {train_row['accuracy_mean']:.4f} ± {train_row['accuracy_std']:.4f} | "
                  f"MCC: {train_row['mcc_mean']:.4f} ± {train_row['mcc_std']:.4f} | "
                  f"IoU: {train_row['iou_mean']:.4f} ± {train_row['iou_std']:.4f}")
        
        if not val_data.empty:
            val_row = val_data.iloc[0]
            print(f"Val   - Loss: {val_row['loss_mean']:.4f} ± {val_row['loss_std']:.4f} | "
                  f"Accuracy: {val_row['accuracy_mean']:.4f} ± {val_row['accuracy_std']:.4f} | "
                  f"MCC: {val_row['mcc_mean']:.4f} ± {val_row['mcc_std']:.4f} | "
                  f"IoU: {val_row['iou_mean']:.4f} ± {val_row['iou_std']:.4f}")

def main():
    parser = argparse.ArgumentParser(description='Plot mean metrics from CSV file')
    parser.add_argument('metrics_file', type=str, help='Path to metrics CSV file')
    parser.add_argument('--output_dir', type=str, default=None, help='Directory to save plots')
    parser.add_argument('--print_stats', action='store_true', help='Print summary statistics')
    
    args = parser.parse_args()
    
    if args.print_stats:
        print_summary_statistics(args.metrics_file)
    
    plot_mean_metrics(args.metrics_file, args.output_dir)

if __name__ == "__main__":
    main()