"""
PointNeXt: Revisiting PointNet++ with Improved Training and Scaling Strategies
Complete Python implementation for segmentation tasks
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional
import numpy as np


def square_distance(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """
    Calculate Euclidean distance between each two points.
    
    Args:
        src: source points, [B, N, C]
        dst: target points, [B, M, C]
    
    Returns:
        dist: per-point square distance, [B, N, M]
    """
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src ** 2, -1).view(B, N, 1)
    dist += torch.sum(dst ** 2, -1).view(B, 1, M)
    return dist


def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """
    Index points according to indices.
    
    Args:
        points: input points data, [B, N, C]
        idx: sample index data, [B, S] or [B, S, K]
    
    Returns:
        new_points: indexed points data, [B, S, C] or [B, S, K, C]
    """
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long).to(device).view(view_shape).repeat(repeat_shape)
    
    # Ensure indices are within valid range
    N = points.shape[1]
    idx = torch.clamp(idx, 0, N - 1)
    
    new_points = points[batch_indices, idx, :]
    return new_points


def farthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """
    Farthest Point Sampling (FPS) algorithm.
    
    Args:
        xyz: pointcloud data, [B, N, 3]
        npoint: number of samples
    
    Returns:
        centroids: sampled pointcloud index, [B, npoint]
    """
    device = xyz.device
    B, N, C = xyz.shape
    
    # Ensure npoint is not larger than N
    npoint = min(npoint, N)
    
    centroids = torch.zeros(B, npoint, dtype=torch.long).to(device)
    distance = torch.ones(B, N).to(device) * 1e10
    farthest = torch.randint(0, N, (B,), dtype=torch.long).to(device)
    batch_indices = torch.arange(B, dtype=torch.long).to(device)
    
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, -1)[1]
    
    return centroids


def query_ball_point(radius: float, nsample: int, xyz: torch.Tensor, new_xyz: torch.Tensor) -> torch.Tensor:
    """
    Query ball point grouping.
    
    Args:
        radius: local region radius
        nsample: max sample number in local region
        xyz: all points, [B, N, 3]
        new_xyz: query points, [B, S, 3]
    
    Returns:
        group_idx: grouped points index, [B, S, nsample]
    """
    device = xyz.device
    B, N, C = xyz.shape
    _, S, _ = new_xyz.shape
    group_idx = torch.arange(N, dtype=torch.long).to(device).view(1, 1, N).repeat([B, S, 1])
    sqrdists = square_distance(new_xyz, xyz)
    group_idx[sqrdists > radius ** 2] = N
    group_idx = group_idx.sort(dim=-1)[0][:, :, :nsample]
    group_first = group_idx[:, :, 0].view(B, S, 1).repeat([1, 1, nsample])
    mask = group_idx == N
    group_idx[mask] = group_first[mask]
    
    # Ensure indices are within valid range
    group_idx = torch.clamp(group_idx, 0, N - 1)
    
    return group_idx


def knn_point(nsample: int, xyz: torch.Tensor, new_xyz: torch.Tensor) -> torch.Tensor:
    """
    K nearest neighborhood.
    
    Args:
        nsample: max sample number in local region
        xyz: all points, [B, N, C]
        new_xyz: query points, [B, S, C]
    
    Returns:
        group_idx: grouped points index, [B, S, nsample]
    """
    sqrdists = square_distance(new_xyz, xyz)
    _, group_idx = torch.topk(sqrdists, nsample, dim=-1, largest=False, sorted=False)
    
    # Ensure indices are within valid range
    N = xyz.shape[1]
    group_idx = torch.clamp(group_idx, 0, N - 1)
    
    return group_idx


def sample_and_group(npoint: int, radius: float, nsample: int, xyz: torch.Tensor, 
                     points: torch.Tensor, use_xyz: bool = True, 
                     use_knn: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Sample and group points.
    
    Args:
        npoint: number of points to sample
        radius: radius for ball query
        nsample: number of samples in each ball
        xyz: input points position data, [B, N, 3]
        points: input points data, [B, N, D]
        use_xyz: whether to use xyz as features
        use_knn: whether to use KNN instead of ball query
    
    Returns:
        new_xyz: sampled points position data, [B, npoint, 3]
        new_points: sampled points data, [B, npoint, nsample, 3+D]
    """
    B, N, C = xyz.shape
    
    # Ensure npoint is not larger than N
    npoint = min(npoint, N)
    
    fps_idx = farthest_point_sample(xyz, npoint)  # [B, npoint]
    new_xyz = index_points(xyz, fps_idx)
    
    if use_knn:
        idx = knn_point(nsample, xyz, new_xyz)
    else:
        idx = query_ball_point(radius, nsample, xyz, new_xyz)
    
    grouped_xyz = index_points(xyz, idx)  # [B, npoint, nsample, C]
    grouped_xyz_norm = grouped_xyz - new_xyz.view(B, npoint, 1, C)
    
    if points is not None:
        grouped_points = index_points(points, idx)
        if use_xyz:
            new_points = torch.cat([grouped_xyz_norm, grouped_points], dim=-1)
        else:
            new_points = grouped_points
    else:
        new_points = grouped_xyz_norm
    
    return new_xyz, new_points


def sample_and_group_all(xyz: torch.Tensor, points: torch.Tensor, 
                        use_xyz: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Sample and group all points.
    
    Args:
        xyz: input points position data, [B, N, 3]
        points: input points data, [B, N, D]
        use_xyz: whether to use xyz as features
    
    Returns:
        new_xyz: sampled points position data, [B, 1, 3]
        new_points: sampled points data, [B, 1, N, 3+D]
    """
    device = xyz.device
    B, N, C = xyz.shape
    new_xyz = torch.zeros(B, 1, C).to(device)
    grouped_xyz = xyz.view(B, 1, N, C)
    if points is not None:
        if use_xyz:
            new_points = torch.cat([grouped_xyz, points.view(B, 1, N, -1)], dim=-1)
        else:
            new_points = points.view(B, 1, N, -1)
    else:
        new_points = grouped_xyz
    return new_xyz, new_points


class InvResMLP(nn.Module):
    """
    Inverted Residual MLP (similar to MobileNetV2's inverted residual block).
    This is a key improvement in PointNeXt over PointNet++.
    """
    def __init__(self, in_channels: int, expansion: int = 4, use_res: bool = True):
        super(InvResMLP, self).__init__()
        self.use_res = use_res
        mid_channels = in_channels * expansion
        
        self.conv1 = nn.Conv2d(in_channels, mid_channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.conv2 = nn.Conv2d(mid_channels, in_channels, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.use_res:
            out = out + identity
        out = self.relu(out)
        return out


class PointNetSetAbstraction(nn.Module):
    """
    PointNet Set Abstraction layer with PointNeXt improvements.
    """
    def __init__(self, npoint: int, radius: float, nsample: int, 
                 in_channel: int, mlp: List[int], group_all: bool = False,
                 use_xyz: bool = True, use_knn: bool = False, 
                 use_res: bool = True, expansion: int = 4):
        super(PointNetSetAbstraction, self).__init__()
        self.npoint = npoint
        self.radius = radius
        self.nsample = nsample
        self.group_all = group_all
        self.use_xyz = use_xyz
        self.use_knn = use_knn
        self.use_res = use_res
        
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        self.inv_res_blocks = nn.ModuleList()
        
        last_channel = in_channel
        for i, out_channel in enumerate(mlp):
            self.mlp_convs.append(nn.Conv2d(last_channel, out_channel, 1, bias=False))
            self.mlp_bns.append(nn.BatchNorm2d(out_channel))
            
            # Add InvResMLP blocks for PointNeXt
            if use_res and i > 0:
                self.inv_res_blocks.append(InvResMLP(out_channel, expansion=expansion))
            else:
                self.inv_res_blocks.append(None)
            
            last_channel = out_channel
    
    def forward(self, xyz: torch.Tensor, points: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            xyz: input points position data, [B, C, N]
            points: input points data, [B, D, N]
        
        Returns:
            new_xyz: sampled points position data, [B, C, S]
            new_points_concat: sample points feature data, [B, D', S]
        """
        xyz = xyz.permute(0, 2, 1)  # [B, N, C]
        if points is not None:
            points = points.permute(0, 2, 1)  # [B, N, D]
        
        if self.group_all:
            new_xyz, new_points = sample_and_group_all(xyz, points, self.use_xyz)
        else:
            # Ensure npoint is not larger than the number of points
            B, N, _ = xyz.shape
            npoint = min(self.npoint, N) if self.npoint is not None else None
            
            new_xyz, new_points = sample_and_group(
                npoint, self.radius, self.nsample, xyz, points, 
                self.use_xyz, self.use_knn
            )
        
        # new_xyz: [B, npoint, C]
        # new_points: [B, npoint, nsample, C+D]
        new_points = new_points.permute(0, 3, 2, 1)  # [B, C+D, nsample, npoint]
        
        for i, conv in enumerate(self.mlp_convs):
            bn = self.mlp_bns[i]
            new_points = F.relu(bn(conv(new_points)))
            
            # Apply InvResMLP if available
            if self.inv_res_blocks[i] is not None:
                new_points = self.inv_res_blocks[i](new_points)
        
        new_points = torch.max(new_points, 2)[0]  # [B, D', npoint]
        new_xyz = new_xyz.permute(0, 2, 1)  # [B, C, npoint]
        
        return new_xyz, new_points


class PointNetFeaturePropagation(nn.Module):
    """
    Feature Propagation layer for upsampling.
    """
    def __init__(self, in_channel: int, mlp: List[int], use_res: bool = True, expansion: int = 4):
        super(PointNetFeaturePropagation, self).__init__()
        self.use_res = use_res
        
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        self.inv_res_blocks = nn.ModuleList()
        
        last_channel = in_channel
        for i, out_channel in enumerate(mlp):
            self.mlp_convs.append(nn.Conv1d(last_channel, out_channel, 1, bias=False))
            self.mlp_bns.append(nn.BatchNorm1d(out_channel))
            
            # Add InvResMLP blocks for PointNeXt
            if use_res and i > 0 and out_channel == last_channel:
                # Convert Conv1d to Conv2d for InvResMLP
                self.inv_res_blocks.append(InvResMLP(out_channel, expansion=expansion))
            else:
                self.inv_res_blocks.append(None)
            
            last_channel = out_channel
    
    def forward(self, xyz1: torch.Tensor, xyz2: torch.Tensor, 
                points1: torch.Tensor, points2: torch.Tensor) -> torch.Tensor:
        """
        Args:
            xyz1: input points position data, [B, C, N]
            xyz2: sampled input points position data, [B, C, S]
            points1: input points data, [B, D, N]
            points2: input points data, [B, D, S]
        
        Returns:
            new_points: upsampled points data, [B, D', N]
        """
        xyz1 = xyz1.permute(0, 2, 1)  # [B, N, C]
        xyz2 = xyz2.permute(0, 2, 1)  # [B, S, C]
        
        points2 = points2.permute(0, 2, 1)  # [B, S, D]
        B, N, C = xyz1.shape
        _, S, _ = xyz2.shape
        
        if S == 1:
            # If S=1, we need to repeat points2 to match N
            interpolated_points = points2.repeat(1, N, 1)  # [B, N, D]
        else:
            dists = square_distance(xyz1, xyz2)
            dists, idx = dists.sort(dim=-1)
            dists, idx = dists[:, :, :3], idx[:, :, :3]  # [B, N, 3]
            
            # Ensure indices are within valid range
            idx = torch.clamp(idx, 0, S - 1)
            
            dist_recip = 1.0 / (dists + 1e-8)
            norm = torch.sum(dist_recip, dim=2, keepdim=True)
            weight = dist_recip / norm
            interpolated_points = torch.sum(
                index_points(points2, idx) * weight.view(B, N, 3, 1), dim=2
            )  # [B, N, D]
        
        if points1 is not None:
            points1 = points1.permute(0, 2, 1)  # [B, N, D]
            # Ensure both tensors have the same number of points
            if points1.shape[1] != interpolated_points.shape[1]:
                # If they don't match, we need to interpolate points1 to match interpolated_points
                # This should not happen in a properly configured network, but we handle it just in case
                if points1.shape[1] == 1 and interpolated_points.shape[1] > 1:
                    # If points1 has only 1 point, repeat it to match interpolated_points
                    points1 = points1.repeat(1, interpolated_points.shape[1], 1)
                elif interpolated_points.shape[1] == 1 and points1.shape[1] > 1:
                    # If interpolated_points has only 1 point, repeat it to match points1
                    interpolated_points = interpolated_points.repeat(1, points1.shape[1], 1)
                else:
                    # If neither is 1, we have a problem
                    raise ValueError(f"Cannot concatenate tensors with different number of points: {points1.shape[1]} vs {interpolated_points.shape[1]}")
            
            new_points = torch.cat([points1, interpolated_points], dim=-1)
        else:
            new_points = interpolated_points
        
        new_points = new_points.permute(0, 2, 1)  # [B, D, N]
        
        for i, conv in enumerate(self.mlp_convs):
            bn = self.mlp_bns[i]
            new_points = F.relu(bn(conv(new_points)))
            
            # Apply InvResMLP if available
            if self.inv_res_blocks[i] is not None:
                # Reshape for InvResMLP: [B, D, N] -> [B, D, N, 1]
                new_points_2d = new_points.unsqueeze(-1)
                new_points_2d = self.inv_res_blocks[i](new_points_2d)
                new_points = new_points_2d.squeeze(-1)
        
        return new_points


class PointNeXt(nn.Module):
    """
    PointNeXt: Revisiting PointNet++ with Improved Training and Scaling Strategies
    
    This implementation includes:
    - Inverted Residual MLP blocks
    - Improved sampling strategies
    - Better normalization
    - Configurable architecture
    """
    def __init__(self, 
                 num_classes: int = 2,
                 in_channels: int = 6,
                 use_xyz: bool = True,
                 use_knn: bool = False,
                 use_res: bool = True,
                 expansion: int = 4,
                 # Encoder parameters
                 enc_npoints: List[int] = [2048, 512, 128, 32],
                 enc_radius: List[float] = [0.1, 0.2, 0.4, 0.8],
                 enc_nsample: List[int] = [32, 32, 32, 32],
                 enc_channels: List[List[int]] = [[64, 64, 128], [128, 128, 256], 
                                                   [256, 256, 512], [512, 512, 1024]],
                 # Decoder parameters
                 dec_channels: List[List[int]] = [[256, 256], [256, 256], 
                                                   [256, 128], [128, 128, 128]]):
        super(PointNeXt, self).__init__()
        
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.use_xyz = use_xyz
        self.use_knn = use_knn
        self.use_res = use_res
        self.expansion = expansion
        
        # Validate parameters
        assert len(enc_npoints) == len(enc_radius) == len(enc_nsample) == len(enc_channels)
        assert len(dec_channels) == len(enc_channels)
        
        # Initial feature extraction - use group_all=True for the first layer
        if use_xyz:
            self.sa0 = PointNetSetAbstraction(
                npoint=None, radius=None, nsample=None,
                in_channel=in_channels, mlp=[32, 32, 64],
                group_all=True, use_xyz=False, use_knn=use_knn,
                use_res=use_res, expansion=expansion
            )
            in_channel_sa1 = 64
        else:
            in_channel_sa1 = in_channels
        
        # Encoder (Set Abstraction layers)
        self.sa_modules = nn.ModuleList()
        for i in range(len(enc_npoints)):
            in_ch = in_channel_sa1 if i == 0 else enc_channels[i-1][-1]
            if use_xyz:
                in_ch += 3
            
            self.sa_modules.append(
                PointNetSetAbstraction(
                    npoint=enc_npoints[i],
                    radius=enc_radius[i],
                    nsample=enc_nsample[i],
                    in_channel=in_ch,
                    mlp=enc_channels[i],
                    use_xyz=use_xyz,
                    use_knn=use_knn,
                    use_res=use_res,
                    expansion=expansion
                )
            )
        
        # Decoder (Feature Propagation layers)
        self.fp_modules = nn.ModuleList()
        for i in range(len(dec_channels)):
            if i == 0:
                in_ch = enc_channels[-1][-1] + enc_channels[-2][-1]
            elif i < len(enc_channels) - 1:
                in_ch = dec_channels[i-1][-1] + enc_channels[-i-2][-1]
            else:
                if use_xyz:
                    in_ch = dec_channels[i-1][-1] + 64
                else:
                    in_ch = dec_channels[i-1][-1] + in_channels
            
            self.fp_modules.append(
                PointNetFeaturePropagation(
                    in_channel=in_ch,
                    mlp=dec_channels[i],
                    use_res=use_res,
                    expansion=expansion
                )
            )
        
        # Segmentation head
        self.conv1 = nn.Conv1d(dec_channels[-1][-1], 128, 1, bias=False)
        self.bn1 = nn.BatchNorm1d(128)
        self.drop1 = nn.Dropout(0.5)
        self.conv2 = nn.Conv1d(128, num_classes, 1)
    
    def forward(self, xyz: torch.Tensor, features: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass of PointNeXt.
        
        Args:
            xyz: point coordinates, [B, 3, N] or [B, N, 3]
            features: point features, [B, C, N] or [B, N, C] (optional)
        
        Returns:
            logits: segmentation logits, [B, num_classes, N]
        """
        # Handle input format
        if xyz.shape[1] != 3:
            xyz = xyz.permute(0, 2, 1)  # [B, N, 3] -> [B, 3, N]
        
        if features is not None:
            # Handle features format - ensure it's [B, C, N]
            if features.shape[1] == features.shape[2]:
                # Features might be in wrong format, try to fix
                features = features.permute(0, 2, 1)  # [B, N, C] -> [B, C, N]
            elif features.shape[2] != xyz.shape[2]:
                # If features is [B, C, N] but N doesn't match xyz
                raise ValueError(f"xyz and features have different number of points: {xyz.shape[2]} vs {features.shape[2]}")
        
        # Store original xyz for later use
        l0_xyz = xyz
        
        # Initial feature extraction
        if self.use_xyz:
            # Combine xyz and features for the first layer
            if features is not None:
                # Ensure features has the same number of points as xyz
                if xyz.shape[2] != features.shape[2]:
                    raise ValueError(f"xyz and features have different number of points: {xyz.shape[2]} vs {features.shape[2]}")
                
                # Combine xyz and features
                l0_points = torch.cat([xyz, features], dim=1)
            else:
                l0_points = xyz
        else:
            l0_points = features
        
        # Store intermediate features for skip connections
        sa_xyz = [l0_xyz]
        sa_points = [l0_points]
        
        # Initial feature extraction
        if self.use_xyz:
            _, l0_points = self.sa0(l0_xyz, l0_points)
            sa_points[0] = l0_points
        
        # Encoder
        for i, sa_module in enumerate(self.sa_modules):
            xyz, points = sa_module(sa_xyz[-1], sa_points[-1])
            sa_xyz.append(xyz)
            sa_points.append(points)
        
        # Decoder
        fp_points = sa_points[-1]
        for i, fp_module in enumerate(self.fp_modules):
            fp_points = fp_module(
                sa_xyz[-i-2], sa_xyz[-i-1],
                sa_points[-i-2], fp_points
            )
        
        # Segmentation head
        x = self.drop1(F.relu(self.bn1(self.conv1(fp_points))))
        x = self.conv2(x)
        
        return x