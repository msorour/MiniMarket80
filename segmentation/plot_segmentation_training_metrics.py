
# python plot_segmentation_training_metrics.py /path/to/metrics/dataset_name_metrics.csv --output_dir /path/to/plots/

import argparse
import pandas as pd
import matplotlib.pyplot as plt
import os

def plot_metrics(metrics_file, output_dir=None):
    """Plot training and validation metrics from CSV file"""
    # Read metrics from CSV
    df = pd.read_csv(metrics_file)
    
    # Create output directory if not provided
    if output_dir is None:
        output_dir = os.path.dirname(metrics_file)
    os.makedirs(output_dir, exist_ok=True)
    
    # Get dataset name from file path
    dataset_name = os.path.basename(metrics_file).replace('_metrics.csv', '')
    
    # Separate training and validation metrics
    train_df = df[df['phase'] == 'train']
    val_df = df[df['phase'] == 'val']
    
    # Create figure with subplots
    fig, axs = plt.subplots(4, 1, figsize=(10, 16))
    
    # Plot loss
    axs[0].plot(train_df['batch'], train_df['loss'], 'b-', label='Train Loss', alpha=0.7)
    axs[0].plot(val_df['batch'], val_df['loss'], 'r-', label='Val Loss', alpha=0.7)
    axs[0].set_title('Loss Evolution')
    axs[0].set_xlabel('Batch')
    axs[0].set_ylabel('Loss')
    axs[0].legend()
    axs[0].grid(True, alpha=0.3)
    
    # Plot accuracy
    axs[1].plot(train_df['batch'], train_df['accuracy'], 'b-', label='Train Accuracy', alpha=0.7)
    axs[1].plot(val_df['batch'], val_df['accuracy'], 'r-', label='Val Accuracy', alpha=0.7)
    axs[1].set_title('Accuracy Evolution')
    axs[1].set_xlabel('Batch')
    axs[1].set_ylabel('Accuracy')
    axs[1].legend()
    axs[1].grid(True, alpha=0.3)
    
    # Plot MCC
    axs[2].plot(train_df['batch'], train_df['mcc'], 'b-', label='Train MCC', alpha=0.7)
    axs[2].plot(val_df['batch'], val_df['mcc'], 'r-', label='Val MCC', alpha=0.7)
    axs[2].set_title('Matthews Correlation Coefficient Evolution')
    axs[2].set_xlabel('Batch')
    axs[2].set_ylabel('MCC')
    axs[2].legend()
    axs[2].grid(True, alpha=0.3)
    
    # Plot IoU
    axs[3].plot(train_df['batch'], train_df['iou'], 'b-', label='Train IoU', alpha=0.7)
    axs[3].plot(val_df['batch'], val_df['iou'], 'r-', label='Val IoU', alpha=0.7)
    axs[3].set_title('Intersection over Union Evolution')
    axs[3].set_xlabel('Batch')
    axs[3].set_ylabel('IoU')
    axs[3].legend()
    axs[3].grid(True, alpha=0.3)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save figure
    output_path = os.path.join(output_dir, f"{dataset_name}_metrics_plot.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved metrics plot to {output_path}")
    
    # Show plot
    plt.show()

def main():
    parser = argparse.ArgumentParser(description='Plot training metrics from CSV file')
    parser.add_argument('metrics_file', type=str, help='Path to metrics CSV file')
    parser.add_argument('--output_dir', type=str, default=None, help='Directory to save plots')
    
    args = parser.parse_args()
    
    plot_metrics(args.metrics_file, args.output_dir)

if __name__ == "__main__":
    main()