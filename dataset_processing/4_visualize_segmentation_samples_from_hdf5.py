# python 4_visualize_segmentation_samples_from_hdf5.py ~/MiniMarket80/segmentation/object_segmentation_dataset/20480/biscuit_spread_lotus_400gm_5410126116953_1000_2048_segmentation_20480_10000.h5  --axes_font_size 28 --point_size 3.0

import numpy as np
import h5py
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import argparse
import sys
import matplotlib.ticker as ticker

class SegmentationVisualizer:
    def __init__(self, hdf5_file, axes_font_size=34, point_size=3):
        self.hdf5_file = hdf5_file
        self.current_index = 0
        # Force font size to be within 24-34 range
        self.axes_font_size = max(24, min(34, axes_font_size))
        self.point_size = point_size
        self.running = True
        
        # Initialize tick position controls
        self.tick_positions = {
            'x': {'horizontal': 'center', 'vertical': 'center', 'pad': 15},
            'y': {'horizontal': 'center', 'vertical': 'bottom', 'pad': 15},  # Changed to 'bottom' to move upward
            'z': {'horizontal': 'center', 'vertical': 'center', 'pad': 15}
        }
        
        self.load_data()
        
        # Set up the figure and subplots with specified size
        self.fig = plt.figure(figsize=(18, 8))
        self.ax1 = self.fig.add_subplot(121, projection='3d')
        self.ax2 = self.fig.add_subplot(122, projection='3d')
        
        # Connect keyboard events
        self.fig.canvas.mpl_connect('key_press_event', self.on_key_press)
        # Connect resize event
        self.fig.canvas.mpl_connect('resize_event', self.on_resize)
        
        # Initialize plots
        self.update_visualization()
        
    def load_data(self):
        """Load segmentation data from HDF5 file"""
        with h5py.File(self.hdf5_file, 'r') as f:
            self.seg_points = np.array(f['seg_points'], dtype=np.float64)  # Ensure double precision
            self.seg_colors = np.array(f['seg_colors'])
            self.seg_labels = np.array(f['seg_labels'])
        
        self.num_samples = self.seg_points.shape[0]
        self.points_per_sample = self.seg_points.shape[1]
        print(f"Loaded {self.num_samples} samples from {self.hdf5_file}")
        
    def update_visualization(self):
        """Update both subplots with current sample"""
        # Clear previous plots
        self.ax1.clear()
        self.ax2.clear()
        
        # Get current sample data
        points = self.seg_points[self.current_index]
        colors = self.seg_colors[self.current_index]
        labels = self.seg_labels[self.current_index]
        
        # Filter out padding points (where all coordinates are zero)
        non_zero_mask = np.any(points != 0, axis=1)
        points_filtered = points[non_zero_mask]
        colors_filtered = colors[non_zero_mask]
        labels_filtered = labels[non_zero_mask]
        
        # Configure axes for both subplots with increased padding for large fonts
        for ax in [self.ax1, self.ax2]:
            # Set axes labels with optimized font size and significantly increased padding
            ax.set_xlabel('X', fontsize=self.axes_font_size, labelpad=30)  # Increased padding
            ax.set_ylabel('Y', fontsize=self.axes_font_size, labelpad=50)  # Significantly increased padding
            ax.set_zlabel('Z', fontsize=self.axes_font_size, labelpad=50)  # Significantly increased padding
            
            # Set tick label font size with optimized padding for large fonts
            ax.tick_params(axis='x', which='major', labelsize=self.axes_font_size, pad=self.tick_positions['x']['pad'])
            ax.tick_params(axis='y', which='major', labelsize=self.axes_font_size, pad=self.tick_positions['y']['pad'])
            ax.tick_params(axis='z', which='major', labelsize=self.axes_font_size, pad=self.tick_positions['z']['pad'])
        
        # Left subplot: Original colored point cloud
        self.ax1.scatter(
            points_filtered[:, 0], points_filtered[:, 1], points_filtered[:, 2],
            c=colors_filtered, s=self.point_size, alpha=0.8
        )
        self.ax1.set_title('Original Colored Point Cloud', fontsize=self.axes_font_size + 4, pad=30)
        
        # Right subplot: Segmentation mask
        # Create color array based on labels
        mask_colors = np.zeros((len(labels_filtered), 3))
        # Target points (label [1, 0]) -> Red
        mask_colors[labels_filtered[:, 0] == 1] = [1, 0, 0]
        # Alien points (label [0, 1]) -> Blue
        mask_colors[labels_filtered[:, 1] == 1] = [0, 0, 1]
        
        self.ax2.scatter(
            points_filtered[:, 0], points_filtered[:, 1], points_filtered[:, 2],
            c=mask_colors, s=self.point_size, alpha=0.8
        )
        self.ax2.set_title('Segmentation Mask (Red: Target, Blue: Alien)', fontsize=self.axes_font_size + 4, pad=30)
        
        # Set uniform axis limits for both subplots
        self.set_uniform_axis_limits(points_filtered)
        
        # Configure optimized ticks for both subplots - THIS MUST BE CALLED AFTER SETTING AXIS LIMITS
        self.configure_optimized_ticks(points_filtered)
        
        # Apply tick label alignments
        self.apply_tick_alignments()
        
        # Add sample information
        target_count = np.sum(labels_filtered[:, 0] == 1)
        alien_count = np.sum(labels_filtered[:, 1] == 1)
        padding_count = self.points_per_sample - target_count - alien_count
        
        self.fig.suptitle(
            f"Sample {self.current_index + 1}/{self.num_samples} | "
            f"Target: {target_count} | Alien: {alien_count} | Padding: {padding_count} | "
            f"Point Size: {self.point_size} | Font Size: {self.axes_font_size}",
            fontsize=self.axes_font_size + 4, y=0.95
        )
        
        # Redraw the figure
        self.fig.canvas.draw()
        
    def set_uniform_axis_limits(self, points):
        """Set uniform axis limits for both subplots with true 1:1:1 scaling"""
        if len(points) == 0:
            return
            
        # Calculate min and max for each axis
        min_vals = np.min(points, axis=0)
        max_vals = np.max(points, axis=0)
        
        # Calculate the ranges for each axis
        ranges = max_vals - min_vals
        
        # Find the maximum range among all axes
        max_range = np.max(ranges)
        
        # Calculate the center of the point cloud
        center = (min_vals + max_vals) / 2
        
        # Calculate the half-range for the uniform cube
        half_range = max_range / 2
        
        # Add a small padding (10% of the range)
        padding = 0.1 * max_range
        half_range_with_padding = half_range + padding
        
        # Set the limits for both subplots to form a cube
        for ax in [self.ax1, self.ax2]:
            ax.set_xlim(center[0] - half_range_with_padding, center[0] + half_range_with_padding)
            ax.set_ylim(center[1] - half_range_with_padding, center[1] + half_range_with_padding)
            ax.set_zlim(center[2] - half_range_with_padding, center[2] + half_range_with_padding)
            
            # Set equal aspect ratio to ensure 1:1:1 scaling
            ax.set_box_aspect([1, 1, 1])
            
            # Set the aspect ratio of the data to be equal
            ax.set_aspect('equal')
            
            # Set the zoom to ensure the entire point cloud is visible
            ax.dist = 10  # Distance from the plot (smaller = closer)
            
    def configure_optimized_ticks(self, points):
        """Configure tick spacing optimized for font sizes 24-34 for both subplots"""
        if len(points) == 0:
            return
            
        # Calculate data range
        min_vals = np.min(points, axis=0)
        max_vals = np.max(points, axis=0)
        data_range = np.max(max_vals - min_vals)
        
        # For large fonts (24-34), use fewer ticks to prevent overlap
        optimal_tick_count = self.calculate_optimized_tick_count(data_range)
        
        # Set the tick locators for each axis in both subplots
        for ax in [self.ax1, self.ax2]:
            # All axes use calculated optimal tick count
            ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=optimal_tick_count))
            ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=optimal_tick_count))
            ax.zaxis.set_major_locator(ticker.MaxNLocator(nbins=optimal_tick_count))
        
        # Smart formatting based on data range
        self.configure_smart_tick_formatting(data_range)
        
    def calculate_optimized_tick_count(self, data_range):
        """Calculate optimal number of ticks specifically for font sizes 24-34"""
        # For large fonts (24-34), use fewer ticks to prevent overlap
        if data_range < 1.0:
            # Small range: 3-4 ticks
            base_ticks = 4
        elif data_range < 10.0:
            # Medium range: 3 ticks
            base_ticks = 3
        else:
            # Large range: 2-3 ticks
            base_ticks = 3
        
        # Adjust based on figure size
        fig_width = self.fig.get_size_inches()[0]
        if fig_width > 22:
            base_ticks = min(base_ticks + 1, 4)
        elif fig_width < 18:
            base_ticks = max(base_ticks - 1, 2)
            
        return base_ticks
    
    def configure_smart_tick_formatting(self, data_range):
        """Apply smart number formatting based on data range for both subplots with double precision"""
        if data_range > 1000:
            # Very large numbers - use scientific notation with double precision
            formatter = ticker.FuncFormatter(lambda x, p: f'{x:.8e}')
        elif data_range > 100:
            # Large numbers - use integers
            formatter = ticker.FuncFormatter(lambda x, p: f'{x:.0f}')
        elif data_range > 10:
            # Medium numbers - use 1 decimal
            formatter = ticker.FuncFormatter(lambda x, p: f'{x:.1f}')
        elif data_range > 1:
            # Small numbers - use 2 decimals
            formatter = ticker.FuncFormatter(lambda x, p: f'{x:.2f}')
        else:
            # Very small numbers - use double precision or scientific
            if data_range < 0.01:
                formatter = ticker.FuncFormatter(lambda x, p: f'{x:.8e}')
            else:
                formatter = ticker.FuncFormatter(lambda x, p: f'{x:.2f}')  # Double precision
        
        # Apply to both subplots
        for ax in [self.ax1, self.ax2]:
            ax.xaxis.set_major_formatter(formatter)
            ax.yaxis.set_major_formatter(formatter)
            ax.zaxis.set_major_formatter(formatter)
    
    def apply_tick_alignments(self):
        """Apply current tick label alignments to both subplots"""
        for ax in [self.ax1, self.ax2]:
            # Apply X-axis alignments
            for label in ax.get_xticklabels():
                label.set_horizontalalignment(self.tick_positions['x']['horizontal'])
                label.set_verticalalignment(self.tick_positions['x']['vertical'])
            
            # Apply Y-axis alignments
            for label in ax.get_yticklabels():
                label.set_horizontalalignment(self.tick_positions['y']['horizontal'])
                label.set_verticalalignment(self.tick_positions['y']['vertical'])
            
            # Apply Z-axis alignments
            for label in ax.get_zticklabels():
                label.set_horizontalalignment(self.tick_positions['z']['horizontal'])
                label.set_verticalalignment(self.tick_positions['z']['vertical'])
    
    def update_ticks_on_resize(self):
        """Update tick configuration when figure is resized"""
        # Get current sample data to recalculate data range
        points = self.seg_points[self.current_index]
        non_zero_mask = np.any(points != 0, axis=1)
        points_filtered = points[non_zero_mask]
        
        if len(points_filtered) > 0:
            self.configure_optimized_ticks(points_filtered)
            self.apply_tick_alignments()
            self.fig.canvas.draw_idle()
        
    def on_resize(self, event):
        """Handle figure resize events"""
        self.update_ticks_on_resize()
        
    def next_sample(self):
        """Move to next sample"""
        self.current_index = (self.current_index + 1) % self.num_samples
        self.update_visualization()
        
    def prev_sample(self):
        """Move to previous sample"""
        self.current_index = (self.current_index - 1) % self.num_samples
        self.update_visualization()
        
    def on_key_press(self, event):
        """Handle keyboard events"""
        if event.key == 'right':
            self.next_sample()
        elif event.key == 'left':
            self.prev_sample()
        elif event.key == 'q':
            self.running = False
            plt.close('all')
        elif event.key == 'up':
            # Increase point size
            self.point_size = min(self.point_size + 0.5, 15)
            self.update_visualization()
        elif event.key == 'down':
            # Decrease point size
            self.point_size = max(self.point_size - 0.5, 1)
            self.update_visualization()
        elif event.key == 'f':
            # Increase font size (capped at 34)
            self.axes_font_size = min(self.axes_font_size + 1, 34)
            self.update_visualization()
        elif event.key == 'd':
            # Decrease font size (capped at 24)
            self.axes_font_size = max(self.axes_font_size - 1, 24)
            self.update_visualization()
        elif event.key == 'r':
            # Reset view and ticks
            points = self.seg_points[self.current_index]
            non_zero_mask = np.any(points != 0, axis=1)
            points_filtered = points[non_zero_mask]
            if len(points_filtered) > 0:
                self.set_uniform_axis_limits(points_filtered)
                self.configure_optimized_ticks(points_filtered)
                self.apply_tick_alignments()
                self.fig.canvas.draw()
        
        # Tick position controls
        elif event.key == 'x':
            # Cycle X-axis horizontal alignment
            self.cycle_alignment('x', 'horizontal')
        elif event.key == 'X':
            # Cycle X-axis vertical alignment
            self.cycle_alignment('x', 'vertical')
        elif event.key == 'y':
            # Cycle Y-axis horizontal alignment
            self.cycle_alignment('y', 'horizontal')
        elif event.key == 'Y':
            # Cycle Y-axis vertical alignment
            self.cycle_alignment('y', 'vertical')
        elif event.key == 'z':
            # Cycle Z-axis horizontal alignment
            self.cycle_alignment('z', 'horizontal')
        elif event.key == 'Z':
            # Cycle Z-axis vertical alignment
            self.cycle_alignment('z', 'vertical')
        elif event.key == 'p':
            # Increase padding for all axes
            for axis in ['x', 'y', 'z']:
                self.tick_positions[axis]['pad'] = min(self.tick_positions[axis]['pad'] + 2, 50)
            self.update_visualization()
        elif event.key == 'P':
            # Decrease padding for all axes
            for axis in ['x', 'y', 'z']:
                self.tick_positions[axis]['pad'] = max(self.tick_positions[axis]['pad'] - 2, 5)
            self.update_visualization()
        # Specific Y-axis controls
        elif event.key == 'u':
            # Move Y-axis ticks upward (increase vertical offset)
            self.adjust_y_axis_vertical_offset(1)
        elif event.key == 'U':
            # Move Y-axis ticks downward (decrease vertical offset)
            self.adjust_y_axis_vertical_offset(-1)
    
    def cycle_alignment(self, axis, direction):
        """Cycle through alignment options for a specific axis and direction"""
        if direction == 'horizontal':
            options = ['center', 'left', 'right']
            current = self.tick_positions[axis]['horizontal']
            idx = (options.index(current) + 1) % len(options)
            self.tick_positions[axis]['horizontal'] = options[idx]
        else:  # vertical
            options = ['center', 'top', 'bottom']
            current = self.tick_positions[axis]['vertical']
            idx = (options.index(current) + 1) % len(options)
            self.tick_positions[axis]['vertical'] = options[idx]
        
        self.apply_tick_alignments()
        self.fig.canvas.draw()
        print(f"Updated {axis}-axis {direction} alignment to: {self.tick_positions[axis][direction]}")
    
    def adjust_y_axis_vertical_offset(self, direction):
        """Adjust Y-axis tick label vertical position"""
        # Get current vertical alignment
        current_alignment = self.tick_positions['y']['vertical']
        
        # We'll adjust the vertical alignment to move labels up or down
        if direction > 0:  # Move upward
            if current_alignment == 'center':
                self.tick_positions['y']['vertical'] = 'bottom'
            elif current_alignment == 'top':
                self.tick_positions['y']['vertical'] = 'center'
            # If already 'bottom', we can't move further up with alignment
        else:  # Move downward
            if current_alignment == 'center':
                self.tick_positions['y']['vertical'] = 'top'
            elif current_alignment == 'bottom':
                self.tick_positions['y']['vertical'] = 'center'
            # If already 'top', we can't move further down with alignment
        
        # Apply the changes
        self.apply_tick_alignments()
        self.fig.canvas.draw()
        print(f"Adjusted Y-axis vertical alignment to: {self.tick_positions['y']['vertical']}")
            
    def run(self):
        """Run the visualization"""
        print("\nVisualization Controls:")
        print("  Right Arrow (→) : Next sample")
        print("  Left Arrow (←)  : Previous sample")
        print("  Up Arrow (↑)    : Increase point size")
        print("  Down Arrow (↓)  : Decrease point size")
        print("  f               : Increase font size (max: 34)")
        print("  d               : Decrease font size (min: 24)")
        print("  r               : Reset view and tick spacing")
        print("  q               : Quit")
        print("\nTick Position Controls:")
        print("  x/X             : Cycle X-axis horizontal/vertical alignment")
        print("  y/Y             : Cycle Y-axis horizontal/vertical alignment")
        print("  z/Z             : Cycle Z-axis horizontal/vertical alignment")
        print("  p               : Increase tick padding for all axes")
        print("  P               : Decrease tick padding for all axes")
        print("  u               : Move Y-axis ticks upward")
        print("  U               : Move Y-axis ticks downward")
        print(f"\nCurrent font size: {self.axes_font_size} (24-34)")
        print("\nUse the mouse to rotate the 3D view in each subplot.")
        print("Make sure the plot window is in focus for keyboard controls to work.")
        print("\nNote: The visualization uses uniform 1:1:1 scaling across all axes.")
        print("Values are displayed with double precision where appropriate.")
        print("Y-axis ticks are positioned upward by default.")
        
        plt.tight_layout()
        plt.ion()
        plt.show()
        
        # Keep the plot window open
        while self.running:
            plt.pause(0.1)  # Small pause to allow event processing
            
        # Ensure all plots are closed
        plt.close('all')

def main():
    parser = argparse.ArgumentParser(description='Visualize segmentation dataset')
    parser.add_argument('hdf5_file', type=str, 
                        help='Path to the HDF5 segmentation dataset')
    parser.add_argument('--axes_font_size', type=int, default=34, choices=range(24, 35),
                        help='Font size for axes labels and ticks (24-34, default: 34)')
    parser.add_argument('--point_size', type=float, default=3.0,
                        help='Size of points in the point cloud visualization (default: 3.0)')
    
    args = parser.parse_args()
    
    try:
        visualizer = SegmentationVisualizer(
            args.hdf5_file, 
            axes_font_size=args.axes_font_size,
            point_size=args.point_size
        )
        visualizer.run()
    except Exception as e:
        print(f"Error: {e}")
        print("\nMake sure to provide a valid HDF5 file with 'seg_points', 'seg_colors', and 'seg_labels' datasets")
        print("\nExample usage:")
        print("python visualize_segmentation.py shampoo_segmentation_2048_100.h5")
        print("python visualize_segmentation.py shampoo_segmentation_2048_100.h5 --axes_font_size 28 --point_size 3.0")
        sys.exit(1)

if __name__ == "__main__":
    main()