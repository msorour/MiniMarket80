"""
PointWeb Segmentation Model - Final Corrected Implementation
Based on the original PointWeb paper and implementation
Pure Python implementation without C++ dependencies
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Optional


def knn_query(xyz: torch.Tensor, new_xyz: torch.Tensor, k: int) -> torch.Tensor:
    """
    K-nearest neighbor query using pure PyTorch
    
    Args:
    xyz: (B, N, 3) - input points
    new_xyz: (B, M, 3) - query points  
    k: number of neighbors
    
    Returns:
    idx: (B, M, k) - indices of k nearest neighbors
    """
    B, N, _ = xyz.shape
    _, M, _ = new_xyz.shape
    
    # Compute pairwise distances
    xyz_expanded = xyz.unsqueeze(2)  # (B, N, 1, 3)
    new_xyz_expanded = new_xyz.unsqueeze(1)  # (B, 1, M, 3)
    
    dists = torch.sum((xyz_expanded - new_xyz_expanded) ** 2, dim=-1)  # (B, N, M)
    dists = dists.transpose(1, 2)  # (B, M, N)
    
    # Get k nearest neighbors
    _, idx = torch.topk(dists, k, dim=-1, largest=False)  # (B, M, k)
    
    return idx


def farthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """
    Farthest Point Sampling using pure PyTorch
    
    Args:
    xyz: (B, N, 3) - input points
    npoint: number of points to sample
    
    Returns:
    centroids: (B, npoint) - indices of sampled points
    """
    device = xyz.device
    B, N, C = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long).to(device)
    distance = torch.ones(B, N).to(device) * 1e10
    farthest = torch.randint(0, N, (B,), dtype=torch.long).to(device)
    
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[torch.arange(B), farthest, :].view(B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, -1)[1]
    
    return centroids


def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """
    Index points using indices
    
    Args:
    points: (B, N, C) - input points
    idx: (B, M) or (B, M, K) - indices
    
    Returns:
    new_points: (B, M, C) or (B, M, K, C) - indexed points
    """
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long).to(device).view(view_shape).repeat(repeat_shape)
    new_points = points[batch_indices, idx, :]
    return new_points


class Conv2d(nn.Module):
    """2D Convolution with batch normalization and activation"""
    
    def __init__(self, in_channels: int, out_channels: int, kernel_size: Tuple[int, int] = (1, 1), 
                 stride: Tuple[int, int] = (1, 1), padding: Tuple[int, int] = (0, 0), 
                 bias: bool = True, bn: bool = False, activation: nn.Module = nn.ReLU(inplace=True)):
        super(Conv2d, self).__init__()
        
        # Adjust bias based on batch norm
        bias = bias and (not bn)
        
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=bias)
        self.bn = nn.BatchNorm2d(out_channels) if bn else None
        self.activation = activation
        
        # Initialize weights
        nn.init.kaiming_normal_(self.conv.weight)
        if bias:
            nn.init.constant_(self.conv.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.activation is not None:
            x = self.activation(x)
        return x


class SharedMLP(nn.Sequential):
    """Shared MLP implementation using 2D convolutions"""
    
    def __init__(self, args: List[int], bn: bool = False, activation: nn.Module = nn.ReLU(inplace=True)):
        super(SharedMLP, self).__init__()
        
        for i in range(len(args) - 1):
            self.add_module(
                f'layer{i}',
                Conv2d(args[i], args[i + 1], bn=bn, activation=activation)
            )


class AFAModule(nn.Module):
    """Adaptive Feature Adjustment Module - Simplified Implementation"""
    
    def __init__(self, in_channels: int, mlp2_channels: List[int], use_softmax: bool = False):
        super(AFAModule, self).__init__()
        self.use_softmax = use_softmax
        
        # Create the MLP for weight generation
        # Input: in_channels -> mlp2_channels -> in_channels (for weight generation)
        mlp_layers = [in_channels] + mlp2_channels + [in_channels]
        self.weight_mlp = SharedMLP(mlp_layers, bn=True, activation=nn.ReLU(inplace=True))
    
    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        """
        Args:
        feature: (B, C, N, M) - input features
        
        Returns:
        new_features: (B, C, N, M) - adjusted features
        """
        B, C, N, M = feature.size()
        
        # Reshape: (B, C, N, M) -> (B*N, C, M, 1) -> (B*N, C, M, M)
        feature_reshaped = feature.transpose(1, 2).contiguous().view(B * N, C, M, 1).repeat(1, 1, 1, M)
        
        # Create feature difference matrix with identity diagonal
        feature_diff = feature_reshaped - feature_reshaped.transpose(2, 3).contiguous()
        identity = torch.eye(M, device=feature.device).view(1, 1, M, M)
        feature_diff = feature_diff + torch.mul(feature_reshaped, identity)
        
        # Apply MLP to get weights
        weight = self.weight_mlp(feature_diff)  # (BN, C, M, M)
        
        if self.use_softmax:
            weight = F.softmax(weight, dim=-1)
        
        # Apply weights and aggregate
        weighted_features = (feature_reshaped * weight).sum(-1)  # (BN, C, M)
        
        # Reshape back to original format
        output = weighted_features.view(B, N, C, M).transpose(1, 2).contiguous()  # (B, C, N, M)
        
        return output


class QueryAndGroup(nn.Module):
    """Query and Group operation for point cloud processing"""
    
    def __init__(self, nsample: int, use_xyz: bool = True):
        super(QueryAndGroup, self).__init__()
        self.nsample = nsample
        self.use_xyz = use_xyz
    
    def forward(self, xyz: torch.Tensor, new_xyz: torch.Tensor, 
               features: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
        xyz: (B, N, 3) - input points
        new_xyz: (B, M, 3) - query points
        features: (B, C, N) - input features
        
        Returns:
        new_features: (B, C', M, nsample) - grouped features
        """
        # Find k-nearest neighbors
        idx = knn_query(xyz, new_xyz, self.nsample)  # (B, M, nsample)
        
        # Group xyz coordinates
        grouped_xyz = index_points(xyz, idx)  # (B, M, nsample, 3)
        grouped_xyz_norm = grouped_xyz - new_xyz.unsqueeze(-2)  # (B, M, nsample, 3)
        
        # Group features if provided
        if features is not None:
            grouped_features = index_points(features.transpose(1, 2), idx)  # (B, M, nsample, C)
            if self.use_xyz:
                new_features = torch.cat([grouped_xyz_norm, grouped_features], dim=-1)  # (B, M, nsample, 3+C)
            else:
                new_features = grouped_features
        else:
            new_features = grouped_xyz_norm
        
        # Transpose to (B, C', M, nsample)
        new_features = new_features.permute(0, 3, 1, 2).contiguous()
        
        return new_features


class GroupAll(nn.Module):
    """Group all points together"""
    
    def __init__(self, use_xyz: bool = True):
        super(GroupAll, self).__init__()
        self.use_xyz = use_xyz
    
    def forward(self, xyz: torch.Tensor, new_xyz: torch.Tensor, 
               features: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
        xyz: (B, N, 3) - input points
        new_xyz: (B, 1, 3) - single query point (usually centroid)
        features: (B, C, N) - input features
        
        Returns:
        new_features: (B, C', 1, N) - grouped features
        """
        grouped_xyz = xyz - new_xyz  # (B, N, 3)
        
        if features is not None:
            if self.use_xyz:
                new_features = torch.cat([grouped_xyz, features.transpose(1, 2)], dim=-1)  # (B, N, 3+C)
            else:
                new_features = features.transpose(1, 2)  # (B, N, C)
        else:
            new_features = grouped_xyz
        
        # Reshape to (B, C', 1, N)
        new_features = new_features.transpose(1, 2).unsqueeze(2)
        
        return new_features


class PointWebSAModule(nn.Module):
    """PointWeb Set Abstraction Module - Simplified Implementation"""
    
    def __init__(self, npoint: Optional[int] = None, nsample: Optional[int] = None, 
                 mlp: List[int] = None, mlp2: List[int] = None, 
                 bn: bool = True, use_xyz: bool = True, use_bn: bool = True):
        super(PointWebSAModule, self).__init__()
        
        self.npoint = npoint
        self.use_xyz = use_xyz
        
        # Create grouper
        if npoint is not None:
            self.grouper = QueryAndGroup(nsample, use_xyz)
        else:
            self.grouper = GroupAll(use_xyz)
        
        # Store original input channels before adding xyz
        original_in_channels = mlp[0]
        
        # Calculate the actual input channels for the MLP
        # If using xyz, we need to add 3 for the coordinates
        if use_xyz:
            mlp_input_channels = original_in_channels + 3
        else:
            mlp_input_channels = original_in_channels
        
        # Create a new MLP list with the correct input channels
        mlp_corrected = [mlp_input_channels] + mlp[1:]
        
        # Main MLP
        self.mlp = SharedMLP(mlp_corrected, bn=bn)
        
        # Create AFA module if npoint is specified
        if npoint is not None and mlp2 is not None:
            # The AFA module should use the grouped feature dimensions (features + xyz if used)
            self.afa = AFAModule(mlp_input_channels, mlp2, use_softmax=False)
        else:
            self.afa = None
    
    def forward(self, xyz: torch.Tensor, features: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
        xyz: (B, N, 3) - input points
        features: (B, C, N) - input features
        
        Returns:
        new_xyz: (B, M, 3) - sampled points
        new_features: (B, C', M) - output features
        """
        # Sample points using FPS
        if self.npoint is not None:
            fps_idx = farthest_point_sample(xyz, self.npoint)  # (B, npoint)
            new_xyz = index_points(xyz, fps_idx)  # (B, npoint, 3)
        else:
            new_xyz = xyz.mean(dim=1, keepdim=True)  # (B, 1, 3)
        
        # Group features
        new_features = self.grouper(xyz, new_xyz, features)  # (B, C', M, nsample)
        
        # Apply AFA if available
        if self.afa is not None and new_features.shape[2] != 1:
            afa_features = self.afa(new_features)  # (B, C', M, nsample)
            new_features = new_features + afa_features
        
        # Apply main MLP
        new_features = self.mlp(new_features)  # (B, mlp[-1], M, nsample)
        
        # Max pooling
        new_features = F.max_pool2d(new_features, kernel_size=[1, new_features.size(3)])  # (B, mlp[-1], M, 1)
        new_features = new_features.squeeze(-1)  # (B, mlp[-1], M)
        
        return new_xyz, new_features


class PointNet2FPModule(nn.Module):
    """PointNet2 Feature Propagation Module"""
    
    def __init__(self, mlp: List[int]):
        super(PointNet2FPModule, self).__init__()
        self.mlp = SharedMLP(mlp, bn=True)
    
    def forward(self, unknown_xyz: torch.Tensor, known_xyz: torch.Tensor,
                unknown_features: Optional[torch.Tensor], known_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
        unknown_xyz: (B, N, 3) - points to interpolate to
        known_xyz: (B, M, 3) - points with known features
        unknown_features: (B, C1, N) - features at unknown points
        known_features: (B, C2, M) - features at known points
        
        Returns:
        new_features: (B, mlp[-1], N) - interpolated features
        """
        if known_xyz.shape[1] == 1:
            # Global features - just repeat
            interpolated_features = known_features.repeat(1, 1, unknown_xyz.shape[1])
        else:
            # Interpolate using inverse distance weighting
            dist = torch.cdist(unknown_xyz, known_xyz)  # (B, N, M)
            
            # Handle exact matches
            dist = torch.clamp(dist, min=1e-10)
            weights = 1.0 / dist  # (B, N, M)
            weights = weights / weights.sum(dim=-1, keepdim=True)  # Normalize
            
            # Interpolate
            interpolated_features = torch.matmul(weights, known_features.transpose(1, 2))  # (B, N, C2)
            interpolated_features = interpolated_features.transpose(1, 2)  # (B, C2, N)
        
        # Concatenate with unknown features if available
        if unknown_features is not None:
            new_features = torch.cat([interpolated_features, unknown_features], dim=1)  # (B, C1+C2, N)
        else:
            new_features = interpolated_features
        
        # Apply MLP
        new_features = self.mlp(new_features.unsqueeze(-1)).squeeze(-1)  # (B, mlp[-1], N)
        
        return new_features


class PointWebSeg(nn.Module):
    """PointWeb Segmentation Network - Simplified Implementation"""
    
    def __init__(self, c: int = 3, k: int = 13, use_xyz: bool = True):
        super(PointWebSeg, self).__init__()
        
        self.use_xyz = use_xyz
        
        # Calculate feature channels (excluding XYZ)
        feature_channels = c - 3 if c > 3 else 0
        
        # Set Abstraction modules
        self.SA_modules = nn.ModuleList()
        self.SA_modules.append(PointWebSAModule(
            npoint=1024, nsample=32, 
            mlp=[feature_channels, 32, 32, 64], mlp2=[16, 16], 
            use_xyz=use_xyz
        ))
        self.SA_modules.append(PointWebSAModule(
            npoint=256, nsample=32, 
            mlp=[64, 64, 64, 128], mlp2=[16, 16], 
            use_xyz=use_xyz
        ))
        self.SA_modules.append(PointWebSAModule(
            npoint=64, nsample=32, 
            mlp=[128, 128, 128, 256], mlp2=[16, 16], 
            use_xyz=use_xyz
        ))
        self.SA_modules.append(PointWebSAModule(
            npoint=16, nsample=32, 
            mlp=[256, 256, 256, 512], mlp2=[16, 16], 
            use_xyz=use_xyz
        ))
        
        # Feature Propagation modules
        self.FP_modules = nn.ModuleList()
        self.FP_modules.append(PointNet2FPModule(mlp=[128 + feature_channels, 128, 128, 128]))
        self.FP_modules.append(PointNet2FPModule(mlp=[256 + 64, 256, 128]))
        self.FP_modules.append(PointNet2FPModule(mlp=[256 + 128, 256, 256]))
        self.FP_modules.append(PointNet2FPModule(mlp=[512 + 256, 256, 256]))
        
        # Final classification layer
        self.FC_layer = nn.Sequential(
            Conv2d(128, 128, bn=True),
            nn.Dropout(),
            Conv2d(128, k, activation=None)
        )
    
    def _break_up_pc(self, pc: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Break up point cloud into xyz and features"""
        xyz = pc[..., 0:3].contiguous()
        features = pc[..., 3:].transpose(1, 2).contiguous() if pc.size(-1) > 3 else None
        return xyz, features
    
    def forward(self, pointcloud: torch.Tensor) -> torch.Tensor:
        """
        Args:
        pointcloud: (B, N, 3+C) - input point cloud
        
        Returns:
        predictions: (B, N, num_classes) - segmentation predictions
        """
        # Break up point cloud
        xyz, features = self._break_up_pc(pointcloud)
        
        # Store intermediate results
        l_xyz, l_features = [xyz], [features]
        
        # Forward through SA modules
        for sa_module in self.SA_modules:
            li_xyz, li_features = sa_module(l_xyz[-1], l_features[-1])
            l_xyz.append(li_xyz)
            l_features.append(li_features)
        
        # Backward through FP modules
        for i in range(-1, -(len(self.FP_modules) + 1), -1):
            l_features[i - 1] = self.FP_modules[i](
                l_xyz[i - 1], l_xyz[i], 
                l_features[i - 1], l_features[i]
            )
        
        # Final classification
        output = self.FC_layer(l_features[0].unsqueeze(-1)).squeeze(-1)  # (B, num_classes, N)
        output = output.transpose(1, 2).contiguous()  # (B, N, num_classes)
        
        return output


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Count total and trainable parameters"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


if __name__ == "__main__":
    # Test the model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create model
    model = PointWebSeg(c=6, k=20, use_xyz=True).to(device)
    
    # Count parameters
    total_params, trainable_params = count_parameters(model)
    print(f"Model parameters: {total_params:,} total, {trainable_params:,} trainable")
    
    # Test forward pass
    batch_size, num_points, input_dim = 2, 20480, 6
    test_input = torch.randn(batch_size, num_points, input_dim).to(device)
    
    print(f"Input shape: {test_input.shape}")
    
    with torch.no_grad():
        output = model(test_input)
        print(f"Output shape: {output.shape}")
    
    print("Model test completed successfully!")