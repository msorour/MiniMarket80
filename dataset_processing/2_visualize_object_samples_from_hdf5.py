# Point Cloud Visualization Script 

# Purpose:
# This script visualizes point cloud samples from HDF5 files with interactive navigation and uniform scaling across all axes to preserve true 3D proportions. 

# How It Works: 

#      Data Loading:
#          Reads HDF5 file containing point clouds and colors
#          Extracts point_clouds and color_clouds datasets
         
#      Visualization Setup:
#          Creates 3D scatter plot using Matplotlib
#          Calculates overall bounding box for all samples
#          Sets uniform axis limits to ensure 1:1:1 aspect ratio
         
#      Interactive Navigation:
#          Displays current sample with original colors
#          Supports keyboard navigation:
#              Right arrow (→): Next sample
#              Left arrow (←): Previous sample
#              'q': Quit
             
#          Allows mouse interaction for 3D view manipulation
         
#      Uniform Scaling:
#          Computes global bounding box containing all samples
#          Sets identical axis limits for X, Y, and Z
#          Uses set_box_aspect([1,1,1]) for true proportions
         
     

# Key Features: 

#      Preserves original point colors
#      Maintains consistent scale across all samples
#      Smooth navigation between samples
#      Mouse-controlled 3D view (rotate, zoom, pan)
#      Real-time sample information display
     

# Usage Example: 
# python 2_visualize_object_samples_from_hdf5.py \
#   /path/to/output/shampoo_100_1024_1234567890123.h5

# python 2_visualize_object_samples_from_hdf5.py ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/biscuit_spread_lotus_400gm_5410126116953_1000_2048.h5 --axes_font_size 22 --point_size 10


# Navigation Controls: 

#      Click on plot window to give it focus
#      Use keyboard:
#          Right Arrow (→): Next sample
#          Left Arrow (←): Previous sample
#          q: Quit visualization
         
#      Use mouse:
#          Left-click + drag: Rotate view
#          Right-click + drag: Zoom
#          Middle-click + drag: Pan


import numpy as np
import h5py
import sys
import argparse
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.ticker as ticker

class PointCloudVisualizer:
    def __init__(self, hdf5_file, axes_font_size=20, point_size=2):
        self.hdf5_file = hdf5_file
        self.current_index = 0
        self.running = True
        # Force font size to be within 18-22 range
        self.axes_font_size = max(18, min(22, axes_font_size))
        self.point_size = point_size
        
        self.load_data()
        
        # Calculate overall bounding box for all samples
        self.calculate_overall_bounding_box()
        
        # Set up the figure and 3D axis with optimized size for large fonts
        self.fig = plt.figure(figsize=(10, 8))
        self.ax = self.fig.add_subplot(111, projection='3d')
        
        # Set axes labels with optimized font size and increased padding for Y and Z
        self.ax.set_xlabel('X', fontsize=self.axes_font_size, labelpad=25)
        self.ax.set_ylabel('Y', fontsize=self.axes_font_size, labelpad=30)  # Increased for Y
        self.ax.set_zlabel('Z', fontsize=self.axes_font_size, labelpad=30)  # Increased for Z
        self.ax.set_title('Point Cloud Visualization', fontsize=self.axes_font_size + 2, pad=20)
        
        # Set tick label font size with optimized padding
        self.ax.tick_params(axis='both', which='major', labelsize=self.axes_font_size, pad=10)
        
        # Initialize the scatter plot with optimized point size
        points = self.point_clouds[self.current_index]
        colors = self.color_clouds[self.current_index]
        self.scatter = self.ax.scatter(
            points[:, 0], points[:, 1], points[:, 2],
            c=colors, s=self.point_size, alpha=0.8
        )
        
        # Set uniform axis limits based on overall bounding box
        self.set_uniform_axis_limits()
        
        # Configure optimized tick spacing for font sizes 18-22
        self.configure_optimized_ticks()
        
        # Add text for sample info with optimized positioning
        self.info_text = self.ax.text2D(0.05, 1.08, "", transform=self.ax.transAxes, 
                                       fontsize=self.axes_font_size, 
                                       bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
        self.update_info_text()
        
        # Connect keyboard events
        self.fig.canvas.mpl_connect('key_press_event', self.on_key_press)
        # Connect resize event
        self.fig.canvas.mpl_connect('resize_event', self.on_resize)
        
    def load_data(self):
        """Load point cloud and color data from HDF5 file"""
        with h5py.File(self.hdf5_file, 'r') as f:
            self.point_clouds = np.array(f['point_clouds'])
            self.color_clouds = np.array(f['color_clouds'])
        
        self.num_samples = self.point_clouds.shape[0]
        print(f"Loaded {self.num_samples} samples from {self.hdf5_file}")
        
    def calculate_overall_bounding_box(self):
        """Calculate the overall bounding box that contains all samples"""
        # Initialize min and max with the first sample
        points = self.point_clouds[0]
        min_vals = np.min(points, axis=0)
        max_vals = np.max(points, axis=0)
        
        # Update min and max with all other samples
        for i in range(1, self.num_samples):
            points = self.point_clouds[i]
            min_vals = np.minimum(min_vals, np.min(points, axis=0))
            max_vals = np.maximum(max_vals, np.max(points, axis=0))
        
        # Add padding optimized for large fonts
        padding = 0.15 * (max_vals - min_vals)
        self.min_vals = min_vals - padding
        self.max_vals = max_vals + padding
        
        # Calculate the center and size of the bounding box
        self.center = (self.min_vals + self.max_vals) / 2
        self.size = np.max(self.max_vals - self.min_vals)
        
    def set_uniform_axis_limits(self):
        """Set uniform axis limits to ensure equal scaling"""
        # Calculate the half-size of the cube
        half_size = self.size / 2
        
        # Set the limits to form a cube centered at the center of the bounding box
        self.ax.set_xlim(self.center[0] - half_size, self.center[0] + half_size)
        self.ax.set_ylim(self.center[1] - half_size, self.center[1] + half_size)
        self.ax.set_zlim(self.center[2] - half_size, self.center[2] + half_size)
        
        # Set equal aspect ratio
        self.ax.set_box_aspect([1, 1, 1])
        
    def configure_optimized_ticks(self):
        """Configure tick spacing optimized for font sizes 18-22"""
        # For font sizes 18-22, use fewer ticks with smart formatting
        optimal_tick_count = self.calculate_optimized_tick_count()
        
        # Set the tick locators for each axis
        self.ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=optimal_tick_count, min_n_ticks=3))
        self.ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=optimal_tick_count, min_n_ticks=3))
        self.ax.zaxis.set_major_locator(ticker.MaxNLocator(nbins=optimal_tick_count, min_n_ticks=3))
        
        # Smart formatting based on data range
        self.configure_smart_tick_formatting()
        
        # Adjust tick label padding specifically for Y and Z axes
        self.ax.tick_params(axis='y', which='major', pad=12)  # Increased for Y axis
        self.ax.tick_params(axis='z', which='major', pad=12)  # Increased for Z axis
        
    def calculate_optimized_tick_count(self):
        """Calculate optimal number of ticks specifically for font sizes 18-22"""
        # For large fonts (18-22), use fewer ticks to prevent overlap
        # Base number on data range with conservative limits
        data_range = self.axes_font_size
        
        if data_range < 1.0:
            # Small range: 4-5 ticks
            base_ticks = 5
        elif data_range < 10.0:
            # Medium range: 4 ticks
            base_ticks = 4
        else:
            # Large range: 3 ticks
            base_ticks = 3
        
        # Adjust based on figure size
        fig_width = self.fig.get_size_inches()[0]
        if fig_width > 14:
            base_ticks = min(base_ticks + 1, 5)
        elif fig_width < 10:
            base_ticks = max(base_ticks - 1, 3)
            
        return base_ticks
    
    def configure_smart_tick_formatting(self):
        """Apply smart number formatting based on data range"""
        data_range = self.size
        
        if data_range > 1000:
            # Very large numbers - use scientific notation
            formatter = ticker.FuncFormatter(lambda x, p: f'{x:.1e}')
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
            # Very small numbers - use 3 decimals or scientific
            if data_range < 0.01:
                formatter = ticker.FuncFormatter(lambda x, p: f'{x:.1e}')
            else:
                formatter = ticker.FuncFormatter(lambda x, p: f'{x:.2f}')
        
        self.ax.xaxis.set_major_formatter(formatter)
        self.ax.yaxis.set_major_formatter(formatter)
        self.ax.zaxis.set_major_formatter(formatter)
        
    def update_ticks_on_resize(self):
        """Update tick configuration when figure is resized"""
        self.configure_optimized_ticks()
        self.fig.canvas.draw_idle()
        
    def on_resize(self, event):
        """Handle figure resize events"""
        self.update_ticks_on_resize()
        
    def update_info_text(self):
        """Update the information text"""
        points = self.point_clouds[self.current_index]
        self.info_text.set_text(
            f"Sample {self.current_index + 1}/{self.num_samples} | "
            f"Points: {points.shape[0]} | "
            f"Point Size: {self.point_size} | "
            f"Font: {self.axes_font_size}"
        )
        
    def update_visualization(self):
        """Update the visualization with current sample"""
        # Get current sample
        points = self.point_clouds[self.current_index]
        colors = self.color_clouds[self.current_index]
        
        # Remove the old scatter plot
        self.scatter.remove()
        
        # Create a new scatter plot with current point size
        self.scatter = self.ax.scatter(
            points[:, 0], points[:, 1], points[:, 2],
            c=colors, s=self.point_size, alpha=0.8
        )
        
        # Update info text
        self.update_info_text()
        
        # Redraw the figure
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        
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
            self.point_size = min(self.point_size + 0.5, 10)
            self.update_visualization()
        elif event.key == 'down':
            # Decrease point size
            self.point_size = max(self.point_size - 0.5, 0.5)
            self.update_visualization()
        elif event.key == 'f':
            # Increase font size (capped at 22)
            self.axes_font_size = min(self.axes_font_size + 1, 22)
            self.update_font_sizes()
        elif event.key == 'd':
            # Decrease font size (capped at 18)
            self.axes_font_size = max(self.axes_font_size - 1, 18)
            self.update_font_sizes()
        elif event.key == 'r':
            # Reset view and ticks
            self.set_uniform_axis_limits()
            self.configure_optimized_ticks()
            self.fig.canvas.draw()
        elif event.key == 'y':
            # Increase Y and Z label spacing
            self.increase_yz_spacing()
        elif event.key == 'h':
            # Decrease Y and Z label spacing
            self.decrease_yz_spacing()
            
    def increase_yz_spacing(self):
        """Increase spacing for Y and Z axis labels"""
        current_y_pad = self.ax.yaxis.label.get_pad()
        current_z_pad = self.ax.zaxis.label.get_pad()
        
        new_pad = min(current_y_pad + 5, 50)  # Cap at 50
        self.ax.set_ylabel('Y', fontsize=self.axes_font_size, labelpad=new_pad)
        self.ax.set_zlabel('Z', fontsize=self.axes_font_size, labelpad=new_pad)
        
        # Also increase tick padding
        self.ax.tick_params(axis='y', which='major', pad=min(current_y_pad + 3, 20))
        self.ax.tick_params(axis='z', which='major', pad=min(current_z_pad + 3, 20))
        
        self.fig.canvas.draw()
        print(f"Y/Z label spacing increased to {new_pad}")
        
    def decrease_yz_spacing(self):
        """Decrease spacing for Y and Z axis labels"""
        current_y_pad = self.ax.yaxis.label.get_pad()
        current_z_pad = self.ax.zaxis.label.get_pad()
        
        new_pad = max(current_y_pad - 5, 15)  # Minimum 15
        self.ax.set_ylabel('Y', fontsize=self.axes_font_size, labelpad=new_pad)
        self.ax.set_zlabel('Z', fontsize=self.axes_font_size, labelpad=new_pad)
        
        # Also decrease tick padding
        self.ax.tick_params(axis='y', which='major', pad=max(current_y_pad - 3, 8))
        self.ax.tick_params(axis='z', which='major', pad=max(current_z_pad - 3, 8))
        
        self.fig.canvas.draw()
        print(f"Y/Z label spacing decreased to {new_pad}")
            
    def update_font_sizes(self):
        """Update all font sizes in the plot with optimized spacing"""
        # Update axes labels with increased padding for Y and Z
        self.ax.set_xlabel('X', fontsize=self.axes_font_size, labelpad=15)
        self.ax.set_ylabel('Y', fontsize=self.axes_font_size, labelpad=30)  # Increased for Y
        self.ax.set_zlabel('Z', fontsize=self.axes_font_size, labelpad=30)  # Increased for Z
        self.ax.set_title('Point Cloud Visualization', fontsize=self.axes_font_size + 2, pad=20)
        
        # Update tick labels with optimized padding
        self.ax.tick_params(axis='both', which='major', labelsize=self.axes_font_size, pad=10)
        self.ax.tick_params(axis='y', which='major', pad=12)  # Increased for Y axis
        self.ax.tick_params(axis='z', which='major', pad=12)  # Increased for Z axis
        
        # Update info text
        self.info_text.set_fontsize(self.axes_font_size)
        self.update_info_text()
        
        # Reconfigure ticks for the new font size
        self.configure_optimized_ticks()
        
        # Redraw the figure
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        
    def run(self):
        """Run the visualization"""
        print("\nVisualization Controls:")
        print("  Right Arrow (→) : Next sample")
        print("  Left Arrow (←)  : Previous sample")
        print("  Up Arrow (↑)    : Increase point size")
        print("  Down Arrow (↓)  : Decrease point size")
        print("  f               : Increase font size (max: 22)")
        print("  d               : Decrease font size (min: 18)")
        print("  y               : Increase Y/Z label spacing")
        print("  h               : Decrease Y/Z label spacing")
        print("  r               : Reset view and tick spacing")
        print("  q               : Quit")
        print(f"\nCurrent font size: {self.axes_font_size} (optimized for 18-22 range)")
        print("Y and Z axis labels have increased spacing to prevent overlap with axes.")
        print("Tick spacing is automatically optimized for large, readable fonts.")
        print("\nUse the mouse to rotate the 3D view.")
        print("Make sure the plot window is in focus for keyboard controls to work.")
        print("\nNote: The visualization uses uniform scaling across all axes.")
        
        # Show the plot
        plt.ion()  # Turn on interactive mode
        plt.show()
        
        # Keep the plot window open
        while self.running:
            plt.pause(0.1)  # Small pause to allow event processing
            
        # Ensure all plots are closed
        plt.close('all')

def main():
    parser = argparse.ArgumentParser(description='Visualize point cloud samples from HDF5 file')
    parser.add_argument('hdf5_file', type=str, 
                        help='Path to the HDF5 file containing point cloud samples')
    parser.add_argument('--axes_font_size', type=int, default=20,
                        help='Font size for axes labels and ticks (default: 20, range: 18-22)')
    parser.add_argument('--point_size', type=float, default=2.0,
                        help='Size of points in the point cloud visualization (default: 2.0)')
    parser.add_argument('--yz_label_pad', type=float, default=30,
                        help='Padding for Y and Z axis labels (default: 30)')
    
    args = parser.parse_args()
    
    try:
        visualizer = PointCloudVisualizer(
            args.hdf5_file, 
            axes_font_size=args.axes_font_size,
            point_size=args.point_size
        )
        visualizer.run()
    except Exception as e:
        print(f"Error: {e}")
        print("\nMake sure to provide a valid HDF5 file with 'point_clouds' and 'color_clouds' datasets")
        print("\nExample usage:")
        print("python visualize_samples.py object_100_1024_123456789.h5")
        print("python visualize_samples.py object_100_1024_123456789.h5 --axes_font_size 20 --point_size 2.0")
        sys.exit(1)

if __name__ == "__main__":
    main()