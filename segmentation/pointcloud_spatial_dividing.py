import open3d as o3d
import numpy as np
import getpass

def divide_point_cloud(points, patch_size):
    n = len(points)
    if n == 0:
        return []
    # Sort points by x (primary) and y (secondary) to maintain spatial adjacency
    sorted_indices = np.lexsort((points[:, 1], points[:, 0]))
    sorted_points = points[sorted_indices]
    
    patches = []
    num_full_patches = n // patch_size
    for i in range(num_full_patches):
        start = i * patch_size
        end = start + patch_size
        patches.append(sorted_points[start:end])
    
    # Handle remaining points
    remaining = n % patch_size
    if remaining > 0:
        patches.append(sorted_points[num_full_patches * patch_size:])
    
    return patches

def visualize_patches(patches):
    # Combine all patches into a single point cloud
    all_points = np.vstack(patches)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(all_points)
    
    # Assign unique colors to each patch
    colors = np.zeros((len(all_points), 3))
    start_idx = 0
    for i, patch in enumerate(patches):
        color = np.random.rand(3)
        end_idx = start_idx + len(patch)
        colors[start_idx:end_idx] = color
        start_idx = end_idx
    
    pcd.colors = o3d.utility.Vector3dVector(colors)
    
    # Create bounding boxes for each patch
    bboxes = []
    for patch in patches:
        pcd_patch = o3d.geometry.PointCloud()
        pcd_patch.points = o3d.utility.Vector3dVector(patch)
        bbox = pcd_patch.get_axis_aligned_bounding_box()
        bbox.color = (1, 0, 0)  # Red color for bounding boxes
        bboxes.append(bbox)
    
    # Visualize point cloud and bounding boxes
    vis = o3d.visualization.Visualizer()
    vis.create_window()
    vis.add_geometry(pcd)
    for bbox in bboxes:
        vis.add_geometry(bbox)
    vis.run()

# Main execution
if __name__ == "__main__":
    # Define the file path
    REAL_WORLD_OBJECT_SCENES = "/home/" + getpass.getuser() + "/pointcloud_segmentation/MiniMarket_dataset_segmentation/realworld_pointcloud_scenes_new/realworld_scene_1.pcd"
    
    # Load the point cloud
    pcd = o3d.io.read_point_cloud(REAL_WORLD_OBJECT_SCENES)
    points = np.asarray(pcd.points)
    
    # Define patch size (number of points per patch)
    patch_size = 20480  # Adjust as needed
    
    # Divide the point cloud into patches
    patches = divide_point_cloud(points, patch_size)
    
    # Visualize the patches with bounding boxes
    visualize_patches(patches)