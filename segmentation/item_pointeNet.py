"""
PointeNet: Complete Python implementation for segmentation tasks
All C++ operations replaced with pure Python/PyTorch implementations
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional
import numpy as np


def get_activation(activation: str) -> nn.Module:
    """Get activation function by name"""
    if activation.lower() == 'gelu':
        return nn.GELU()
    elif activation.lower() == 'rrelu':
        return nn.RReLU(inplace=True)
    elif activation.lower() == 'selu':
        return nn.SELU(inplace=True)
    elif activation.lower() == 'silu':
        return nn.SiLU(inplace=True)
    elif activation.lower() == 'hardswish':
        return nn.Hardswish(inplace=True)
    elif activation.lower() == 'leakyrelu':
        return nn.LeakyReLU(inplace=True)
    elif activation.lower() == 'leakyrelu0.2':
        return nn.LeakyReLU(negative_slope=0.2, inplace=True)
    else:
        return nn.ReLU(inplace=True)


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
    new_points = points[batch_indices, idx, :]
    return new_points


def farthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """
    Farthest Point Sampling (FPS) algorithm - Pure Python implementation.
    Replaces pointnet2_utils.furthest_point_sample
    
    Args:
        xyz: pointcloud data, [B, N, 3]
        npoint: number of samples
    
    Returns:
        centroids: sampled pointcloud index, [B, npoint]
    """
    device = xyz.device
    B, N, C = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long).to(device)
    distance = torch.ones(B, N).to(device) * 1e10
    farthest = torch.randint(0, N, (B,), dtype=torch.long).to(device)
    batch_indices = torch.arange(B, dtype=torch.long).to(device)
    
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        distance = torch.min(distance, dist)
        farthest = torch.max(distance, -1)[1]
    
    return centroids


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
    
    # Check if we have enough points
    B, S, _ = new_xyz.shape
    _, N, _ = xyz.shape
    
    if N < nsample:
        # If we don't have enough points, adjust nsample to the number of available points
        actual_nsample = N
        _, group_idx = torch.topk(sqrdists, actual_nsample, dim=-1, largest=False, sorted=False)
        
        # Pad the remaining indices with the first point
        padding = group_idx[:, :, 0:1].expand(B, S, nsample - actual_nsample)
        group_idx = torch.cat([group_idx, padding], dim=-1)
    else:
        _, group_idx = torch.topk(sqrdists, nsample, dim=-1, largest=False, sorted=False)
    
    return group_idx


class FPS_kNN(nn.Module):
    """FPS + k-NN grouping"""
    
    def __init__(self, group_num: int, k_neighbors: int):
        super().__init__()
        self.group_num = group_num
        self.k_neighbors = k_neighbors

    def forward(self, xyz: torch.Tensor, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, _ = xyz.shape
        
        # Ensure we don't request more points than available
        actual_group_num = min(self.group_num, N)
        
        # FPS - using pure Python implementation
        fps_idx = farthest_point_sample(xyz.contiguous(), actual_group_num).long()
        lc_xyz = index_points(xyz, fps_idx)
        lc_x = index_points(x, fps_idx)

        # kNN
        knn_idx = knn_point(self.k_neighbors, xyz, lc_xyz)
        knn_xyz = index_points(xyz, knn_idx)
        knn_x = index_points(x, knn_idx)

        return lc_xyz, lc_x, knn_xyz, knn_x


class Linear1Layer(nn.Module):
    """Linear layer with 1D convolution"""
    
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 1, bias: bool = True):
        super(Linear1Layer, self).__init__()
        self.act = nn.ReLU(inplace=True)
        self.net = nn.Sequential(
            nn.Conv1d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, bias=bias),
            nn.BatchNorm1d(out_channels),
            self.act
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Linear2Layer(nn.Module):
    """Linear layer with 2D convolution"""
    
    def __init__(self, in_channels: int, kernel_size: int = 1, groups: int = 1, bias: bool = True):
        super(Linear2Layer, self).__init__()
        self.act = nn.ReLU(inplace=True)
        self.net1 = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=int(in_channels / 2),
                      kernel_size=kernel_size, groups=groups, bias=bias),
            nn.BatchNorm2d(int(in_channels / 2)),
            self.act
        )
        self.net2 = nn.Sequential(
            nn.Conv2d(in_channels=int(in_channels / 2), out_channels=in_channels,
                      kernel_size=kernel_size, bias=bias),
            nn.BatchNorm2d(in_channels)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.net2(self.net1(x)) + x)


def get_local_geo(knn_xyz: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Calculate surface normal and curvature"""
    centroid = knn_xyz.mean(dim=2, keepdim=True)
    matrix1 = torch.matmul(centroid.permute(0, 1, 3, 2), centroid)
    matrix2 = torch.matmul(knn_xyz.permute(0, 1, 3, 2), knn_xyz) / knn_xyz.shape[2]
    matrix = matrix1 - matrix2
    u, s, v = torch.svd(matrix)
    est_normal = v[:, :, :, 2]
    est_normal = est_normal / torch.norm(est_normal, p=2, dim=-1, keepdim=True)
    est_curvature = s + 1e-9
    est_curvature = est_curvature / est_curvature.sum(dim=-1, keepdim=True)
    return est_normal, est_curvature


class PosE_Geo(nn.Module):
    """Position encoding for local geometry extraction"""
    
    def __init__(self, in_dim: int, out_dim: int, alpha: float, beta: float):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.alpha, self.beta = alpha, beta

    def forward(self, knn_xyz: torch.Tensor, knn_x: torch.Tensor) -> torch.Tensor:
        B, _, G, K = knn_xyz.shape
        feat_dim = self.out_dim // (self.in_dim * 2)

        feat_range = torch.arange(feat_dim).float().to(knn_xyz.device)
        dim_embed = torch.pow(self.alpha, feat_range / feat_dim)
        div_embed = torch.div(self.beta * knn_xyz.unsqueeze(-1), dim_embed)

        sin_embed = torch.sin(div_embed)
        cos_embed = torch.cos(div_embed)
        position_embed = torch.cat([sin_embed, cos_embed], -1)
        position_embed = position_embed.permute(0, 1, 4, 2, 3).contiguous()
        position_embed = position_embed.view(B, self.out_dim, G, K)

        knn_x_w = knn_x + position_embed
        knn_x_w *= position_embed

        return knn_x_w


class Pooling(nn.Module):
    """Pooling layer"""
    
    def __init__(self):
        super().__init__()

    def forward(self, knn_x_w: torch.Tensor) -> torch.Tensor:
        lc_x = knn_x_w.max(-1)[0] + knn_x_w.mean(-1)
        return lc_x


class MAA(nn.Module):
    """Multi-scale Adaptive Aggregation"""
    
    def __init__(self, in_channels: int, group_num: int, features_num: int):
        super(MAA, self).__init__()
        self.in_channels = in_channels
        self.group_num = group_num
        self.features_num = features_num
        self.alpha_list = []
        self.beta_list = []
        for i in range(self.features_num):
            self.alpha_list.append(nn.Parameter(torch.ones([1, self.in_channels, 1])))
            self.beta_list.append(nn.Parameter(torch.zeros([1, self.in_channels, 1])))
        self.alpha_list = nn.ParameterList(self.alpha_list)
        self.beta_list = nn.ParameterList(self.beta_list)

        self.linear = Linear1Layer(self.in_channels, self.in_channels, bias=False)

    def forward(self, features_list: List[torch.Tensor]) -> torch.Tensor:
        assert len(features_list) == self.features_num
        for i in range(self.features_num):
            features_list[i] = self.alpha_list[i] * features_list[i] + self.beta_list[i]

        features_list = torch.stack(features_list).sum(dim=0)
        features_list = self.linear(features_list)
        return features_list


class MLGA(nn.Module):
    """Multi-scale Local Geometry Aggregation"""
    
    def __init__(self, out_dim: int, alpha: float, beta: float, block_num: int, 
                 dim_expansion: int, surface_points: Optional[int], group_num: int):
        super().__init__()
        self.surface_points = surface_points
        self.geo_extract = PosE_Geo(3, out_dim, alpha, beta)
        if dim_expansion == 1:
            expand = 2
        elif dim_expansion == 2:
            expand = 1
        else:
            expand = 2
        self.linear1 = Linear1Layer(out_dim * expand, out_dim, bias=False)
        self.linear2 = []
        for i in range(block_num):
            self.linear2.append(Linear2Layer(out_dim, bias=True))
        self.linear2 = nn.Sequential(*self.linear2)

        self.Pooling = Pooling()

        self.norm_embedding = Linear1Layer(3, out_dim, bias=False)
        self.curv_embedding = Linear1Layer(3, out_dim, bias=False)
        self.MAA = MAA(out_dim, group_num, 3)

    def forward(self, lc_xyz: torch.Tensor, lc_x: torch.Tensor, 
                knn_xyz: torch.Tensor, knn_x: torch.Tensor) -> torch.Tensor:
        # Surface Normal and Curvature
        if self.surface_points is not None:
            est_normal, est_curvature = get_local_geo(knn_xyz[..., :self.surface_points, :])
            est_normal = self.norm_embedding(est_normal.permute(0, 2, 1))
            est_curvature = self.curv_embedding(est_curvature.permute(0, 2, 1))

        # Normalization
        mean_xyz = lc_xyz.unsqueeze(dim=-2)
        std_xyz = torch.std(knn_xyz - mean_xyz)
        knn_xyz = (knn_xyz - mean_xyz) / (std_xyz + 1e-5)

        # Feature Expansion
        B, G, K, C = knn_x.shape
        knn_x = torch.cat([knn_x, lc_x.reshape(B, G, 1, -1).repeat(1, 1, K, 1)], dim=-1)

        # Linear
        knn_xyz = knn_xyz.permute(0, 3, 1, 2)
        knn_x = knn_x.permute(0, 3, 1, 2)
        knn_x = self.linear1(knn_x.reshape(B, -1, G * K)).reshape(B, -1, G, K)

        # Geometry Extraction
        knn_x_w = self.geo_extract(knn_xyz, knn_x)

        # Linear
        for layer in self.linear2:
            knn_x_w = layer(knn_x_w)

        # Pooling
        knn_x_w = self.Pooling(knn_x_w)

        if self.surface_points is not None:
            knn_x_w = self.MAA([knn_x_w, est_normal, est_curvature])
        return knn_x_w


class MGE(nn.Module):
    """Multi-scale Geometry Encoder"""
    
    def __init__(self, in_channels: int, input_points: int, num_stages: int, embed_dim: int, 
                 reducers: List[int], k_neighbors: int, k_neighbors_list: List[Optional[int]], 
                 alpha: float, beta: float, MLGA_block: List[int], dim_expansion: List[int]):
        super().__init__()
        self.input_points = input_points
        self.num_stages = num_stages
        self.embed_dim = embed_dim
        self.alpha, self.beta = alpha, beta

        # Raw-point Embedding
        self.raw_point_embed = Linear1Layer(in_channels, self.embed_dim, bias=False)

        self.FPS_kNN_list = nn.ModuleList()
        self.MLGA_list = nn.ModuleList()

        out_dim = self.embed_dim
        group_num = self.input_points

        # Multi-stage Hierarchy
        for i in range(self.num_stages):
            out_dim = out_dim * dim_expansion[i]
            # Ensure we don't reduce points below a minimum threshold
            min_points = max(k_neighbors, 16)  # At least k_neighbors points, but at least 16
            group_num = max(group_num // reducers[i], min_points)
            self.FPS_kNN_list.append(FPS_kNN(group_num, k_neighbors))
            self.MLGA_list.append(MLGA(out_dim, self.alpha, self.beta, MLGA_block[i], dim_expansion[i],
                                     surface_points=k_neighbors_list[i], group_num=group_num))

    def forward(self, xyz: torch.Tensor, x: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        # Raw-point Embedding
        x = self.raw_point_embed(x)

        xyz_list = [xyz]
        x_list = [x]
        
        # Multi-stage Hierarchy
        for i in range(self.num_stages):
            # FPS, kNN
            xyz, lc_x, knn_xyz, knn_x = self.FPS_kNN_list[i](xyz, x.permute(0, 2, 1))
            # Local Geometry Aggregation
            x = self.MLGA_list[i](xyz, lc_x, knn_xyz, knn_x)

            x_list.append(x)
            xyz_list.append(xyz)

        return xyz_list, x_list


class ConvBNReLU1D(nn.Module):
    """1D Convolution + BatchNorm + ReLU"""
    
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 1, 
                 bias: bool = True, activation: str = 'relu'):
        super(ConvBNReLU1D, self).__init__()
        self.act = get_activation(activation)
        self.net = nn.Sequential(
            nn.Conv1d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, bias=bias),
            nn.BatchNorm1d(out_channels),
            self.act
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConvBNReLURes1D(nn.Module):
    """1D Residual Convolution Block"""
    
    def __init__(self, channel: int, kernel_size: int = 1, groups: int = 1, 
                 res_expansion: float = 1.0, bias: bool = True, activation: str = 'relu'):
        super(ConvBNReLURes1D, self).__init__()
        self.act = get_activation(activation)
        self.net1 = nn.Sequential(
            nn.Conv1d(in_channels=channel, out_channels=int(channel * res_expansion),
                      kernel_size=kernel_size, groups=groups, bias=bias),
            nn.BatchNorm1d(int(channel * res_expansion)),
            self.act
        )
        if groups > 1:
            self.net2 = nn.Sequential(
                nn.Conv1d(in_channels=int(channel * res_expansion), out_channels=channel,
                          kernel_size=kernel_size, groups=groups, bias=bias),
                nn.BatchNorm1d(channel),
                self.act,
                nn.Conv1d(in_channels=channel, out_channels=channel,
                          kernel_size=kernel_size, bias=bias),
                nn.BatchNorm1d(channel),
            )
        else:
            self.net2 = nn.Sequential(
                nn.Conv1d(in_channels=int(channel * res_expansion), out_channels=channel,
                          kernel_size=kernel_size, bias=bias),
                nn.BatchNorm1d(channel)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.net2(self.net1(x)) + x)


class PosExtraction(nn.Module):
    """Position extraction module"""
    
    def __init__(self, channels: int, blocks: int = 1, groups: int = 1, 
                 res_expansion: float = 1, bias: bool = True, activation: str = 'relu'):
        super(PosExtraction, self).__init__()
        operation = []
        for _ in range(blocks):
            operation.append(
                ConvBNReLURes1D(channels, groups=groups, res_expansion=res_expansion, bias=bias, activation=activation)
            )
        self.operation = nn.Sequential(*operation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.operation(x)


class PointNetFeaturePropagation(nn.Module):
    """Feature propagation for upsampling"""
    
    def __init__(self, in_channel: int, out_channel: int, blocks: int = 1, groups: int = 1, 
                 res_expansion: float = 1.0, bias: bool = True, activation: str = 'relu'):
        super(PointNetFeaturePropagation, self).__init__()
        self.fuse = ConvBNReLU1D(in_channel, out_channel, 1, bias=bias)
        self.extraction = PosExtraction(out_channel, blocks, groups=groups,
                                        res_expansion=res_expansion, bias=bias, activation=activation)

    def forward(self, xyz1: torch.Tensor, xyz2: torch.Tensor, 
                points1: torch.Tensor, points2: torch.Tensor) -> torch.Tensor:
        """
        Args:
            xyz1: input points position data, [B, N, 3]
            xyz2: sampled input points position data, [B, S, 3]
            points1: input points data, [B, D', N]
            points2: input points data, [B, D'', S]
        
        Returns:
            new_points: upsampled points data, [B, D''', N]
        """
        points2 = points2.permute(0, 2, 1)
        B, N, C = xyz1.shape
        _, S, _ = xyz2.shape

        if S == 1:
            interpolated_points = points2.repeat(1, N, 1)
        else:
            dists = square_distance(xyz1, xyz2)
            dists, idx = dists.sort(dim=-1)
            dists, idx = dists[:, :, :3], idx[:, :, :3]

            dist_recip = 1.0 / (dists + 1e-8)
            norm = torch.sum(dist_recip, dim=2, keepdim=True)
            weight = dist_recip / norm
            interpolated_points = torch.sum(index_points(points2, idx) * weight.view(B, N, 3, 1), dim=2)

        if points1 is not None:
            points1 = points1.permute(0, 2, 1)
            new_points = torch.cat([points1, interpolated_points], dim=-1)
        else:
            new_points = interpolated_points

        new_points = new_points.permute(0, 2, 1)
        new_points = self.fuse(new_points)
        new_points = self.extraction(new_points)
        return new_points


class PointeNet(nn.Module):
    """
    PointeNet: Point cloud segmentation network
    Complete Python implementation with all C++ operations replaced
    """
    
    def __init__(self, num_classes: int = 50, points: int = 2048, embed_dim: int = 66, 
                 groups: int = 1, res_expansion: float = 1.0, activation: str = "relu", 
                 bias: bool = True, dim_expansion: List[int] = None,
                 pre_blocks: List[int] = None, pos_blocks: List[int] = None,
                 k_neighbors: List[int] = None, reducers: List[int] = None,
                 de_dims: List[int] = None, de_blocks: List[int] = None,
                 gmp_dim: int = 64, cls_dim: int = 64, **kwargs):
        super(PointeNet, self).__init__()
        
        # Set defaults
        if dim_expansion is None:
            dim_expansion = [2, 2, 2, 2]
        if pre_blocks is None:
            pre_blocks = [2, 2, 2, 2]
        if pos_blocks is None:
            pos_blocks = [2, 2, 2, 2]
        if k_neighbors is None:
            k_neighbors = [32, 32, 32, 32]
        if reducers is None:
            reducers = [4, 4, 4, 4]
        if de_dims is None:
            de_dims = [512, 256, 128, 128]
        if de_blocks is None:
            de_blocks = [4, 4, 4, 4]
            
        self.stages = len(pre_blocks)
        self.class_num = num_classes
        self.points = points
        
        assert len(pre_blocks) == len(k_neighbors) == len(reducers) == len(pos_blocks) == len(dim_expansion), \
            "Please check stage number consistent for pre_blocks, pos_blocks k_neighbors, reducers."
        
        last_channel = embed_dim
        en_dims = [last_channel]
        
        # Building Encoder
        for i in range(len(pre_blocks)):
            out_channel = last_channel * dim_expansion[i]
            last_channel = out_channel
            en_dims.append(last_channel)

        # Building Decoder
        self.decode_list = nn.ModuleList()
        en_dims.reverse()
        de_dims_copy = de_dims.copy()
        de_dims_copy.insert(0, en_dims[0])
        assert len(en_dims) == len(de_dims_copy) == len(de_blocks) + 1
        
        for i in range(len(en_dims) - 1):
            self.decode_list.append(
                PointNetFeaturePropagation(de_dims_copy[i] + en_dims[i + 1], de_dims_copy[i + 1],
                                           blocks=de_blocks[i], groups=groups, res_expansion=res_expansion,
                                           bias=bias, activation=activation)
            )

        self.act = get_activation(activation)

        # Class label mapping
        self.cls_map = nn.Sequential(
            ConvBNReLU1D(16, cls_dim, bias=bias, activation=activation),
            ConvBNReLU1D(cls_dim, cls_dim, bias=bias, activation=activation)
        )
        
        # Global max pooling mapping
        self.gmp_map_list = nn.ModuleList()
        for en_dim in en_dims:
            self.gmp_map_list.append(ConvBNReLU1D(en_dim, gmp_dim, bias=bias, activation=activation))
        self.gmp_map_end = ConvBNReLU1D(gmp_dim * len(en_dims), gmp_dim, bias=bias, activation=activation)

        # Classifier
        self.classifier = nn.Sequential(
            nn.Conv1d(gmp_dim + cls_dim + de_dims_copy[-1], 128, 1, bias=bias),
            nn.BatchNorm1d(128),
            nn.Dropout(),
            nn.Conv1d(128, num_classes, 1, bias=bias)
        )
        self.en_dims = en_dims

        # Multi-scale Geometry Encoder
        self.MGE = MGE(6, points, num_stages=4, embed_dim=embed_dim, reducers=[4, 4, 4, 4], k_neighbors=32,
                       k_neighbors_list=[32, 16, None, None], alpha=1000, beta=100, MLGA_block=[1, 1, 1, 1],
                       dim_expansion=[2, 2, 2, 2])
    
    def forward(self, x: torch.Tensor, norm_plt: torch.Tensor, cls_label: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: point coordinates [B, 3, N]
            norm_plt: point normals [B, 3, N]
            cls_label: class labels [B, 16]
        
        Returns:
            segmentation predictions [B, N, num_classes]
        """
        xyz = x.permute(0, 2, 1)
        x = torch.cat([x, norm_plt], dim=1)

        # Encoder
        xyz_list, x_list = self.MGE(xyz, x)

        # Decoder
        xyz_list.reverse()
        x_list.reverse()
        x = x_list[0]
        for i in range(len(self.decode_list)):
            x = self.decode_list[i](xyz_list[i + 1], xyz_list[i], x_list[i + 1], x)

        # Global context
        gmp_list = []
        for i in range(len(x_list)):
            gmp_list.append(F.adaptive_max_pool1d(self.gmp_map_list[i](x_list[i]), 1))
        global_context = self.gmp_map_end(torch.cat(gmp_list, dim=1))

        # Class token
        cls_token = self.cls_map(cls_label.unsqueeze(dim=-1))
        x = torch.cat([x, global_context.repeat([1, 1, x.shape[-1]]), cls_token.repeat([1, 1, x.shape[-1]])], dim=1)
        x = self.classifier(x)
        x = F.log_softmax(x, dim=1)
        x = x.permute(0, 2, 1)
        return x


if __name__ == '__main__':
    # Test the model
    model = PointeNet(num_classes=50, points=2048)
    xyz = torch.randn(2, 3, 2048)
    norm = torch.randn(2, 3, 2048)
    cls_label = torch.randn(2, 16)
    out = model(xyz, norm, cls_label)
    print(f"Output shape: {out.shape}")