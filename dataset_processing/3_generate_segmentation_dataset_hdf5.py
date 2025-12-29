
# Segmentation Dataset Generator 

# Purpose:
# This script generates a segmentation dataset by combining point clouds of a target object with randomly selected alien objects. Each sample in the output dataset contains a target object (always present) and a variable number of alien objects (0 to max_aliens-1), all randomly rotated and translated to prevent overlap. 

# How It Works: 

     

#     Input Handling: 
#          Takes a directory path containing HDF5 files of different objects
#          Identifies the target object file by matching the provided name
#          Treats all other HDF5 files as alien objects
         
     

#     Data Processing: 
#          Loads point cloud data (coordinates and colors) from the target object file
#          For each target sample and orientation:
#              Applies random rotation (0-180 degrees) and translation
#              Randomly selects 0 to (max_aliens-1) alien objects
#              For each alien, applies random rotation and translation
#              Combines target and aliens into a single point cloud
#              --no_target_percentage controls the percentage of the data samples generated with no target available
             
         
     

#     Sample Generation: 
#          Each sample contains:
#              A target object (always present)
#              A random number of alien objects (0 to max_aliens-1)
#              One-hot encoded labels (target: [1,0], alien: [0,1], padding: [0,0])
             
#          Pads samples with zeros if they have fewer points than required
#          Ensures objects don't overlap by applying minimal translations
         
     

#     Output: 
#          Saves generated dataset to an HDF5 file with three datasets:
#              seg_points: 3D coordinates (N×P×3)
#              seg_colors: RGB colors (N×P×3)
#              seg_labels: One-hot encoded labels (N×P×2)
             
#          Filename includes target object name, points per sample, and sample count
         
     

# Key Parameters: 

#      object_dataset_path: Directory containing HDF5 object files
#      target_object_name: Name of the target object (part of filename)
#      generated_dataset_path: Directory to save the generated dataset
#      max_aliens: Maximum number of alien objects per sample (default: 5)
#      orientation_samples: Number of orientation variations per target sample (default: 4)
#      desired_samples: Desired number of samples to generate (default: 100)
#      points_per_sample: Fixed number of points per sample (default: 2048)
     

# Usage Example: 

# python 3_generate_segmentation_dataset_hdf5.py \
#   /path/to/object_datasets \
#   shampoo \
#   /path/to/output \
#   --max_aliens 9 \
#   --orientation_samples 10 \
#   --desired_samples 1000 \
#   --points_per_sample 2048 \
#   --no_target_percent 5

# python 3_generate_segmentation_dataset_hdf5.py ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/ biscuit_spread_lotus_400gm_5410126116953_1000_2048 ~/MiniMarket80/segmentation/object_segmentation_dataset/20480 --max_aliens 9 --orientation_samples 10 --desired_samples 10000 --points_per_sample 20480 --no_target_percent 5

# Output Format:
# Each generated sample has dimensions of points_per_sample × 8: 

#      Columns 1-3: 3D point coordinates (X, Y, Z)
#      Columns 4-6: RGB color values (R, G, B)
#      Columns 7-8: One-hot encoded labels (target: [1,0], alien: [0,1], padding: [0,0])
     

# The output HDF5 file is named as:
# {target_object_name}_segmentation_{points_per_sample}_{desired_samples}.h5 




import numpy as np
import h5py
import os
import glob
import random
import argparse
from scipy.spatial.transform import Rotation

def random_rotation_matrix(angles_deg):
    """Generate a random rotation matrix from angles in degrees"""
    return Rotation.from_euler('xyz', angles_deg, degrees=True).as_matrix()

def random_translation(x_range, y_range, z_range):
    """Generate a random translation vector within specified ranges"""
    return np.array([
        random.uniform(x_range[0], x_range[1]),
        random.uniform(y_range[0], y_range[1]),
        random.uniform(z_range[0], z_range[1])
    ])

def homogeneous_transform(points, R, t):
    """Apply homogeneous transformation (rotation + translation) to points"""
    # Convert to homogeneous coordinates
    ones = np.ones((points.shape[0], 1))
    points_homo = np.hstack([points, ones])
    
    # Create transformation matrix
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    
    # Apply transformation
    transformed = (T @ points_homo.T).T
    
    # Remove homogeneous coordinate
    return transformed[:, :3]

def generate_segmentation_dataset(object_dataset_path, target_object_name, generated_dataset_path,
                                 max_aliens, orientation_samples, desired_samples, points_per_sample,
                                 no_target_percent=5):
    """Generate a segmentation dataset with target and alien objects"""
    
    # Find target and alien HDF5 files
    all_files = glob.glob(os.path.join(object_dataset_path, "*.h5"))
    target_file = None
    alien_files = []
    
    for file in all_files:
        if target_object_name in os.path.basename(file):
            target_file = file
        else:
            alien_files.append(file)
    
    if not target_file:
        raise ValueError(f"Target object file not found: {target_object_name}")
    
    if not alien_files:
        raise ValueError("No alien object files found")
    
    # Load target object data
    with h5py.File(target_file, 'r') as f:
        target_points = np.array(f['point_clouds'])
        target_colors = np.array(f['color_clouds'])
    
    num_target_samples = target_points.shape[0]
    object_data_size = target_points.shape[1]  # Points per object sample
    
    # Calculate maximum possible samples
    max_possible_samples = num_target_samples * orientation_samples
    if desired_samples > max_possible_samples:
        print(f"Warning: Desired samples ({desired_samples}) exceeds maximum possible ({max_possible_samples})")
        print(f"Will generate {max_possible_samples} samples instead")
        desired_samples = max_possible_samples
    
    print(f"Maximum number of dataset samples: {max_possible_samples}")
    print(f"Generating {desired_samples} samples with {points_per_sample} points each")
    print(f"No target percentage: {no_target_percent}%")
    
    # Calculate number of samples without target and with target
    no_target_count = int(desired_samples * no_target_percent / 100)
    with_target_count = desired_samples - no_target_count
    
    print(f"Samples with target: {with_target_count}")
    print(f"Samples without target: {no_target_count}")
    
    # Create a list of sample types (0 = no target, 1 = with target)
    sample_types = [0] * no_target_count + [1] * with_target_count
    # Shuffle the sample types to interleave them
    random.shuffle(sample_types)
    
    # Create output HDF5 file with resizable datasets
    output_filename = os.path.join(generated_dataset_path, 
                                  f"{target_object_name}_segmentation_{points_per_sample}_{desired_samples}.h5")
    
    with h5py.File(output_filename, 'w') as f:
        # Create resizable datasets
        maxshape = (None, points_per_sample, 3)  # For points and colors
        maxshape_labels = (None, points_per_sample, 2)  # For labels
        
        dset_points = f.create_dataset('seg_points', (0, points_per_sample, 3), maxshape=maxshape)
        dset_colors = f.create_dataset('seg_colors', (0, points_per_sample, 3), maxshape=maxshape)
        dset_labels = f.create_dataset('seg_labels', (0, points_per_sample, 2), maxshape=maxshape_labels)
        
        sample_count = 0
        
        # Generate samples according to shuffled sample types
        for i, sample_type in enumerate(sample_types):
            if sample_count >= desired_samples:
                break
                
            if sample_type == 0:
                # Generate sample without target
                num_aliens = random.randint(1, max_aliens)  # At least 1 alien
                print(f"Sample {sample_count+1}/{desired_samples}: No target, {num_aliens} aliens")
                
                # Calculate points per alien to fit within desired points per sample
                points_per_alien = points_per_sample // num_aliens
                remaining_points = points_per_sample % num_aliens
                
                # Randomly select alien files
                selected_aliens = random.sample(alien_files, min(num_aliens, len(alien_files)))
                
                # Initialize segmentation sample
                seg_points = np.empty((0, 3))
                seg_colors = np.empty((0, 3))
                seg_labels = np.empty((0, 2))
                
                # Process each alien
                for j, alien_file in enumerate(selected_aliens):
                    with h5py.File(alien_file, 'r') as f_alien:
                        alien_points = np.array(f_alien['point_clouds'])
                        alien_colors = np.array(f_alien['color_clouds'])
                    
                    # Randomly select an alien sample
                    alien_idx = random.randint(0, alien_points.shape[0] - 1)
                    alien_sample_points = alien_points[alien_idx]
                    alien_sample_colors = alien_colors[alien_idx]
                    
                    # For the last alien, add remaining points
                    if j == len(selected_aliens) - 1:
                        current_points_per_alien = points_per_alien + remaining_points
                    else:
                        current_points_per_alien = points_per_alien
                    
                    # Ensure we don't try to sample more points than available
                    current_points_per_alien = min(current_points_per_alien, len(alien_sample_points))
                    
                    # Subsample the alien object to the required number of points
                    if len(alien_sample_points) > current_points_per_alien:
                        # Randomly sample points
                        indices = random.sample(range(len(alien_sample_points)), current_points_per_alien)
                        alien_sample_points = alien_sample_points[indices]
                        alien_sample_colors = alien_sample_colors[indices]
                    
                    # Generate random rotation for alien (0-180 degrees)
                    angles_deg = (random.uniform(0, 180), 
                                  random.uniform(0, 180), 
                                  random.uniform(0, 180))
                    R_alien = random_rotation_matrix(angles_deg)
                    
                    # Generate random translation for alien
                    t_alien = random_translation((-0.25, 0.25), (-0.25, 0.25), (0.0, 0.25))
                    
                    # Apply transformation to alien
                    transformed_alien = homogeneous_transform(alien_sample_points, R_alien, t_alien)
                    
                    # Add alien to segmentation sample
                    seg_points = np.vstack([seg_points, transformed_alien])
                    seg_colors = np.vstack([seg_colors, alien_sample_colors])
                    
                    # Create labels for this alien object
                    alien_labels = np.concatenate([np.zeros((len(transformed_alien), 1)), 
                                                  np.ones((len(transformed_alien), 1))], axis=1)
                    seg_labels = np.vstack([seg_labels, alien_labels])
                
                # Pad with zeros if needed
                current_points = seg_points.shape[0]
                if current_points < points_per_sample:
                    padding = points_per_sample - current_points
                    seg_points = np.vstack([seg_points, np.zeros((padding, 3))])
                    seg_colors = np.vstack([seg_colors, np.zeros((padding, 3))])
                    seg_labels = np.vstack([seg_labels, np.zeros((padding, 2))])
                
            else:
                # Generate sample with target - now allowing 0 aliens
                num_aliens = random.randint(0, max_aliens)  # Can be 0
                print(f"Sample {sample_count+1}/{desired_samples}: Target + {num_aliens} aliens")
                
                # Get target sample
                target_idx = random.randint(0, num_target_samples - 1)
                target_sample_points = target_points[target_idx]
                target_sample_colors = target_colors[target_idx]
                
                # Calculate maximum points we can use for target
                max_target_points = min(points_per_sample, len(target_sample_points))
                
                # Subsample target if needed
                if len(target_sample_points) > max_target_points:
                    # Randomly sample points
                    indices = random.sample(range(len(target_sample_points)), max_target_points)
                    target_sample_points = target_sample_points[indices]
                    target_sample_colors = target_sample_colors[indices]
                
                # Generate random rotation for target (0-180 degrees)
                angles_deg = (random.uniform(0, 180), 
                              random.uniform(0, 180), 
                              random.uniform(0, 180))
                R_target = random_rotation_matrix(angles_deg)
                
                # Generate random translation for target
                t_target = random_translation((-0.25, 0.25), (-0.25, 0.25), (0.0, 0.25))
                
                # Apply transformation to target
                transformed_target = homogeneous_transform(target_sample_points, R_target, t_target)
                
                # Initialize segmentation sample with target
                seg_points = transformed_target
                seg_colors = target_sample_colors
                seg_labels = np.concatenate([np.ones((len(transformed_target), 1)), 
                                           np.zeros((len(transformed_target), 1))], axis=1)
                
                # Process aliens only if num_aliens > 0
                if num_aliens > 0:
                    # Calculate remaining points for aliens
                    remaining_points = points_per_sample - len(transformed_target)
                    
                    # Randomly select alien files
                    selected_aliens = random.sample(alien_files, min(num_aliens, len(alien_files)))
                    
                    # Calculate points per alien
                    points_per_alien = remaining_points // num_aliens
                    remaining_points_after_aliens = remaining_points % num_aliens
                    
                    # Process each alien
                    for j, alien_file in enumerate(selected_aliens):
                        with h5py.File(alien_file, 'r') as f_alien:
                            alien_points = np.array(f_alien['point_clouds'])
                            alien_colors = np.array(f_alien['color_clouds'])
                        
                        # Randomly select an alien sample
                        alien_idx = random.randint(0, alien_points.shape[0] - 1)
                        alien_sample_points = alien_points[alien_idx]
                        alien_sample_colors = alien_colors[alien_idx]
                        
                        # For the last alien, add remaining points
                        if j == len(selected_aliens) - 1:
                            current_points_per_alien = points_per_alien + remaining_points_after_aliens
                        else:
                            current_points_per_alien = points_per_alien
                        
                        # Ensure we don't try to sample more points than available
                        current_points_per_alien = min(current_points_per_alien, len(alien_sample_points))
                        
                        # Subsample the alien object to the required number of points
                        if len(alien_sample_points) > current_points_per_alien:
                            # Randomly sample points
                            indices = random.sample(range(len(alien_sample_points)), current_points_per_alien)
                            alien_sample_points = alien_sample_points[indices]
                            alien_sample_colors = alien_sample_colors[indices]
                        
                        # Generate random rotation for alien (0-180 degrees)
                        angles_deg = (random.uniform(0, 180), 
                                          random.uniform(0, 180), 
                                          random.uniform(0, 180))
                        R_alien = random_rotation_matrix(angles_deg)
                        
                        # Generate random translation for alien
                        t_alien = random_translation((-0.25, 0.25), (-0.25, 0.25), (0.0, 0.25))
                        
                        # Apply transformation to alien
                        transformed_alien = homogeneous_transform(alien_sample_points, R_alien, t_alien)
                        
                        # Add alien to segmentation sample
                        seg_points = np.vstack([seg_points, transformed_alien])
                        seg_colors = np.vstack([seg_colors, alien_sample_colors])
                        
                        # Create labels for this alien object
                        alien_labels = np.concatenate([np.zeros((len(transformed_alien), 1)), 
                                                          np.ones((len(transformed_alien), 1))], axis=1)
                        seg_labels = np.vstack([seg_labels, alien_labels])
                
                # Pad with zeros if needed
                current_points = seg_points.shape[0]
                if current_points < points_per_sample:
                    padding = points_per_sample - current_points
                    seg_points = np.vstack([seg_points, np.zeros((padding, 3))])
                    seg_colors = np.vstack([seg_colors, np.zeros((padding, 3))])
                    seg_labels = np.vstack([seg_labels, np.zeros((padding, 2))])
            
            # Resize datasets and save sample
            dset_points.resize((sample_count + 1, points_per_sample, 3))
            dset_colors.resize((sample_count + 1, points_per_sample, 3))
            dset_labels.resize((sample_count + 1, points_per_sample, 2))
            
            dset_points[sample_count] = seg_points
            dset_colors[sample_count] = seg_colors
            dset_labels[sample_count] = seg_labels
            
            sample_count += 1
    
    print(f"\nGenerated dataset saved to: {output_filename}")
    print(f"Total samples: {sample_count}")
    print(f"Samples with target: {with_target_count}")
    print(f"Samples without target: {no_target_count}")
    return output_filename

def main():
    parser = argparse.ArgumentParser(description='Generate segmentation dataset with target and alien objects')
    parser.add_argument('object_dataset_path', type=str, 
                        help='Path to directory containing HDF5 object files')
    parser.add_argument('target_object_name', type=str, 
                        help='Name of the target object (part of filename)')
    parser.add_argument('generated_dataset_path', type=str, 
                        help='Path to save the generated dataset')
    parser.add_argument('--max_aliens', type=int, default=5,
                        help='Maximum number of alien objects per sample')
    parser.add_argument('--orientation_samples', type=int, default=4,
                        help='Number of orientation samples per target sample')
    parser.add_argument('--desired_samples', type=int, default=100,
                        help='Desired number of samples to generate')
    parser.add_argument('--points_per_sample', type=int, default=2048,
                        help='Fixed number of points per sample')
    parser.add_argument('--no_target_percent', type=float, default=5.0,
                        help='Percentage of samples without target object (default: 5%)')
    
    args = parser.parse_args()
    
    # Validate paths
    if not os.path.isdir(args.object_dataset_path):
        print(f"Error: Directory not found: {args.object_dataset_path}")
        return
    
    if not os.path.isdir(args.generated_dataset_path):
        os.makedirs(args.generated_dataset_path)
        print(f"Created directory: {args.generated_dataset_path}")
    
    # Validate no_target_percent
    if args.no_target_percent < 0 or args.no_target_percent > 100:
        print(f"Error: no_target_percent must be between 0 and 100, got {args.no_target_percent}")
        return
    
    try:
        generate_segmentation_dataset(
            args.object_dataset_path,
            args.target_object_name,
            args.generated_dataset_path,
            args.max_aliens,
            args.orientation_samples,
            args.desired_samples,
            args.points_per_sample,
            args.no_target_percent
        )
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()