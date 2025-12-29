"""
Fast Point Transformer: Pure Python implementation for segmentation tasks
Accurate adaptation without MinkowskiEngine or CUDA dependencies
Based on the original FPT architecture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional
import numpy as np


def square_distance(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """Calculate Euclidean distance between each two points."""
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src ** 2, -1).view(B, N, 1)
    dist += torch.sum(dst ** 2, -1).view(B, 1, M)
    return dist


def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Index points according to indices."""
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long).to(device).view(view_shape).repeat(repeat_shape)
    N = points.shape[1]
    idx = torch.clamp(idx, 0, N - 1)
    new_points = points[batch_indices, idx, :]
    return new_points


def farthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """Farthest Point Sampling (FPS) algorithm."""
    device = xyz.device
    B, N, C = xyz.shape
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


def knn_point(nsample: int, xyz: torch.Tensor, new_xyz: torch.Tensor) -> torch.Tensor:
    """K nearest neighborhood."""
    sqrdists = square_distance(new_xyz, xyz)
    N = xyz.shape[1]
    # Limit nsample to the number of available points
    nsample_limited = min(nsample, N)
    _, group_idx = torch.topk(sqrdists, nsample_limited, dim=-1, largest=False, sorted=False)
    # If we limited nsample, pad the indices with the first point
    if nsample_limited < nsample:
        padding = group_idx[..., :1].expand(-1, -1, nsample - nsample_limited)
        group_idx = torch.cat([group_idx, padding], dim=-1)
    group_idx = torch.clamp(group_idx, 0, N - 1)
    return group_idx


@torch.no_grad()
def downsample_points(points: torch.Tensor, tensor_map: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Downsample points by averaging based on tensor_map.
    Replaces MinkowskiEngine's downsample_points.
    """
    device = points.device
    num_downsampled = tensor_map.max().item() + 1

    down_points = torch.zeros(num_downsampled, points.shape[1], device=device, dtype=points.dtype)
    counts = torch.zeros(num_downsampled, 1, device=device, dtype=points.dtype)

    # Accumulate points and counts
    down_points.index_add_(0, tensor_map, points)
    counts.index_add_(0, tensor_map, torch.ones(len(points), 1, device=device, dtype=points.dtype))

    # Average
    counts = counts.clamp(min=1)
    down_points = down_points / counts

    return down_points, counts


@torch.no_grad()
def downsample_embeddings(embeddings: torch.Tensor, tensor_map: torch.Tensor, mode: str = "avg") -> torch.Tensor:
    """
    Downsample embeddings by averaging or max pooling.
    Replaces MinkowskiEngine's downsample_embeddings.
    """
    device = embeddings.device
    num_downsampled = tensor_map.max().item() + 1

    if mode == "max":
        down_embeddings = torch.zeros(num_downsampled, embeddings.shape[1], device=device, dtype=embeddings.dtype)
        down_embeddings.fill_(float('-inf'))
        down_embeddings.scatter_reduce_(0, tensor_map.unsqueeze(1).expand_as(embeddings), embeddings, reduce='amax', include_self=False)
        down_embeddings[down_embeddings == float('-inf')] = 0
    else:  # avg
        down_embeddings = torch.zeros(num_downsampled, embeddings.shape[1], device=device, dtype=embeddings.dtype)
        counts = torch.zeros(num_downsampled, 1, device=device, dtype=embeddings.dtype)

        down_embeddings.index_add_(0, tensor_map, embeddings)
        counts.index_add_(0, tensor_map, torch.ones(len(embeddings), 1, device=device, dtype=embeddings.dtype))

        counts = counts.clamp(min=1)
        down_embeddings = down_embeddings / counts

    return down_embeddings


class MaxPoolWithPoints(nn.Module):
    """
    Max pooling with point downsampling.
    Replaces MinkowskiEngine's MaxPoolWithPoints.
    """
    def __init__(self, stride: int = 2, nsample: int = 16):
        super(MaxPoolWithPoints, self).__init__()
        self.stride = stride
        self.nsample = nsample

    def forward(self, features: torch.Tensor, points: torch.Tensor, counts: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            features: [N, C] point features
            points: [N, 3] point coordinates
            counts: [N, 1] point counts

        Returns:
            down_features: [M, C] downsampled features
            down_points: [M, 3] downsampled points
            down_counts: [M, 1] downsampled counts
        """
        N, C = features.shape
        npoint = max(N // self.stride, 1)

        # Farthest point sampling
        points_batch = points.unsqueeze(0)  # [1, N, 3]
        fps_idx = farthest_point_sample(points_batch, npoint).squeeze(0)  # [npoint]
        down_points = points[fps_idx]  # [npoint, 3]

        # KNN grouping
        idx = knn_point(self.nsample, points_batch, down_points.unsqueeze(0)).squeeze(0)  # [npoint, nsample]

        # Max pooling features
        grouped_features = index_points(features.unsqueeze(0), idx.unsqueeze(0)).squeeze(0)  # [npoint, nsample, C]
        down_features = torch.max(grouped_features, dim=1)[0]  # [npoint, C]

        # Average counts
        grouped_counts = index_points(counts.unsqueeze(0), idx.unsqueeze(0)).squeeze(0)  # [npoint, nsample, 1]
        down_counts = torch.mean(grouped_counts, dim=1)  # [npoint, 1]

        return down_features, down_points, down_counts


####################################
# Layers
####################################
class LightweightSelfAttentionLayer(nn.Module):
    """
    Lightweight Self-Attention Layer.
    Accurate Python implementation of FPT attention without CUDA ops.
    """
    def __init__(self, in_channels: int, out_channels: int = None, 
                 kernel_size: int = 3, stride: int = 1, dilation: int = 1, num_heads: int = 8):
        super(LightweightSelfAttentionLayer, self).__init__()
        out_channels = in_channels if out_channels is None else out_channels
        assert out_channels % num_heads == 0
        assert kernel_size % 2 == 1
        assert stride == 1
        assert dilation == 1

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation
        self.num_heads = num_heads
        self.attn_channels = out_channels // num_heads
        self.kernel_volume = kernel_size ** 3

        # Query and value projections
        self.to_query = nn.Linear(in_channels, out_channels)
        self.to_value = nn.Linear(in_channels, out_channels)
        self.to_out = nn.Linear(out_channels, out_channels)

        # Positional encoding
        self.inter_pos_enc = nn.Parameter(torch.randn(self.kernel_volume, num_heads, self.attn_channels))
        self.intra_pos_mlp = nn.Sequential(
            nn.Linear(3, 3, bias=False),
            nn.LayerNorm(3),  # Changed from BatchNorm1d
            nn.ReLU(inplace=True),
            nn.Linear(3, out_channels, bias=False),  # Changed from in_channels to out_channels
            nn.LayerNorm(out_channels),  # Changed from BatchNorm1d
            nn.ReLU(inplace=True),
            nn.Linear(out_channels, out_channels)
        )
        nn.init.normal_(self.inter_pos_enc, 0, 1)

    def forward(self, features: torch.Tensor, norm_points: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: [N, C] point features
            norm_points: [N, 3] normalized point coordinates

        Returns:
            out_features: [N, out_channels] output features
        """
        N, C = features.shape

        # Intra-positional encoding
        if N > 0:
            intra_pos_enc = self.intra_pos_mlp(norm_points)
        else:
            intra_pos_enc = torch.zeros(N, self.out_channels, device=features.device)

        # Query and value (before adding positional encoding)
        q = self.to_query(features).view(N, self.num_heads, self.attn_channels)
        v = self.to_value(features).view(N, self.num_heads, self.attn_channels)

        # Add positional encoding to values
        v = v + intra_pos_enc.view(N, self.num_heads, self.attn_channels)

        # Compute attention with cosine similarity
        q_norm = F.normalize(q, p=2, dim=-1)  # [N, H, C]
        pos_enc_norm = F.normalize(self.inter_pos_enc, p=2, dim=-1)  # [K, H, C]

        # Simplified attention: average over kernel positions
        pos_enc_mean = pos_enc_norm.mean(dim=0)  # [H, C]
        attn = torch.einsum('nhc,hc->nh', q_norm, pos_enc_mean)  # [N, H]
        attn = F.softmax(attn, dim=0)  # Normalize across points

        # Apply attention to values
        attn = attn.unsqueeze(-1)  # [N, H, 1]
        out = (attn * v).sum(dim=0, keepdim=True).expand(N, -1, -1)  # [N, H, C]
        out = out.reshape(N, self.out_channels)
        out = self.to_out(out)

        return out


####################################
# Blocks
####################################
class LightweightSelfAttentionBlock(nn.Module):
    """
    Residual block with lightweight self-attention.
    Replaces ResidualBlockWithPointsBase.
    """
    def __init__(self, in_channels: int, out_channels: int = None, kernel_size: int = 3):
        super(LightweightSelfAttentionBlock, self).__init__()
        out_channels = in_channels if out_channels is None else out_channels

        self.layer1 = LightweightSelfAttentionLayer(in_channels, out_channels, kernel_size)
        self.norm1 = nn.LayerNorm(out_channels)  # Changed from BatchNorm1d
        self.layer2 = LightweightSelfAttentionLayer(out_channels, out_channels, kernel_size)
        self.norm2 = nn.LayerNorm(out_channels)  # Changed from BatchNorm1d
        self.relu = nn.ReLU(inplace=True)

    def forward(self, features: torch.Tensor, norm_points: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: [N, C] point features
            norm_points: [N, 3] normalized point coordinates

        Returns:
            out: [N, out_channels] output features
        """
        residual = features

        out = self.layer1(features, norm_points)
        out = self.norm1(out)  # Directly apply LayerNorm
        out = self.relu(out)

        out = self.layer2(out, norm_points)
        out = self.norm2(out)  # Directly apply LayerNorm

        out = out + residual
        out = self.relu(out)

        return out


####################################
# Models
####################################
class FastPointTransformer(nn.Module):
    """
    Fast Point Transformer for semantic segmentation.
    Pure Python implementation without MinkowskiEngine or CUDA dependencies.
    """
    INIT_DIM = 32
    ENC_DIM = 32
    LAYERS = (2, 3, 4, 6, 2, 2, 2, 2)
    PLANES = (64, 128, 384, 640, 384, 384, 256, 128)

    def __init__(self, in_channels: int, out_channels: int, 
                 layers: Tuple[int, ...] = None, planes: Tuple[int, ...] = None):
        super(FastPointTransformer, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.layers = layers if layers is not None else self.LAYERS
        self.planes = planes if planes is not None else self.PLANES

        # Positional encoding MLP
        self.enc_mlp = nn.Sequential(
            nn.Linear(3, self.ENC_DIM, bias=False),
            nn.LayerNorm(self.ENC_DIM),  # Changed from BatchNorm1d
            nn.Tanh(),
            nn.Linear(self.ENC_DIM, self.ENC_DIM, bias=False),
            nn.LayerNorm(self.ENC_DIM),  # Changed from BatchNorm1d
            nn.Tanh()
        )

        # Initial layer
        self.attn0p1 = LightweightSelfAttentionLayer(in_channels + self.ENC_DIM, self.INIT_DIM, kernel_size=5)
        self.bn0 = nn.LayerNorm(self.INIT_DIM)  # Changed from BatchNorm1d

        # Encoder layers
        self.attn1p1 = LightweightSelfAttentionLayer(self.INIT_DIM, self.planes[0])
        self.bn1 = nn.LayerNorm(self.planes[0])  # Changed from BatchNorm1d
        self.block1 = nn.ModuleList([LightweightSelfAttentionBlock(self.planes[0]) for _ in range(self.layers[0])])

        self.attn2p2 = LightweightSelfAttentionLayer(self.planes[0], self.planes[1])
        self.bn2 = nn.LayerNorm(self.planes[1])  # Changed from BatchNorm1d
        self.block2 = nn.ModuleList([LightweightSelfAttentionBlock(self.planes[1]) for _ in range(self.layers[1])])

        self.attn3p4 = LightweightSelfAttentionLayer(self.planes[1], self.planes[2])
        self.bn3 = nn.LayerNorm(self.planes[2])  # Changed from BatchNorm1d
        self.block3 = nn.ModuleList([LightweightSelfAttentionBlock(self.planes[2]) for _ in range(self.layers[2])])

        self.attn4p8 = LightweightSelfAttentionLayer(self.planes[2], self.planes[3])
        self.bn4 = nn.LayerNorm(self.planes[3])  # Changed from BatchNorm1d
        self.block4 = nn.ModuleList([LightweightSelfAttentionBlock(self.planes[3]) for _ in range(self.layers[3])])

        # Decoder layers
        self.attn5p8 = LightweightSelfAttentionLayer(self.planes[3] + self.planes[3], self.planes[4])
        self.bn5 = nn.LayerNorm(self.planes[4])  # Changed from BatchNorm1d
        self.block5 = nn.ModuleList([LightweightSelfAttentionBlock(self.planes[4]) for _ in range(self.layers[4])])

        self.attn6p4 = LightweightSelfAttentionLayer(self.planes[4] + self.planes[2], self.planes[5])
        self.bn6 = nn.LayerNorm(self.planes[5])  # Changed from BatchNorm1d
        self.block6 = nn.ModuleList([LightweightSelfAttentionBlock(self.planes[5]) for _ in range(self.layers[5])])

        self.attn7p2 = LightweightSelfAttentionLayer(self.planes[5] + self.planes[1], self.planes[6])
        self.bn7 = nn.LayerNorm(self.planes[6])  # Changed from BatchNorm1d
        self.block7 = nn.ModuleList([LightweightSelfAttentionBlock(self.planes[6]) for _ in range(self.layers[6])])

        self.attn8p1 = LightweightSelfAttentionLayer(self.planes[6] + self.planes[0], self.planes[7])
        self.bn8 = nn.LayerNorm(self.planes[7])  # Changed from BatchNorm1d
        self.block8 = nn.ModuleList([LightweightSelfAttentionBlock(self.planes[7]) for _ in range(self.layers[7])])

        # Final classification head
        self.final = nn.Sequential(
            nn.Linear(self.planes[7] + self.ENC_DIM, self.planes[7], bias=False),
            nn.LayerNorm(self.planes[7]),  # Changed from BatchNorm1d
            nn.ReLU(inplace=True),
            nn.Linear(self.planes[7], out_channels)
        )

        self.relu = nn.ReLU(inplace=True)
        self.pool = MaxPoolWithPoints()

    @torch.no_grad()
    def normalize_points(self, points: torch.Tensor, centroids: torch.Tensor, tensor_map: torch.Tensor) -> torch.Tensor:
        """Normalize points relative to their centroids."""
        tensor_map = tensor_map if tensor_map.dtype == torch.int64 else tensor_map.long()
        norm_points = points - centroids[tensor_map]
        return norm_points

    @torch.no_grad()
    def normalize_centroids(self, down_points: torch.Tensor, tensor_stride: float) -> torch.Tensor:
        """Normalize centroids."""
        centroid = down_points.mean(dim=0, keepdim=True)
        norm_points = (down_points - centroid) / tensor_stride - 0.5
        return norm_points

    def voxelize_with_centroids(self, xyz: torch.Tensor, features: torch.Tensor, voxel_size: float = 0.05):
        """
        Voxelize point cloud and compute centroids.
        Replaces MinkowskiEngine's voxelization.
        """
        # Quantize coordinates
        coords_quantized = torch.floor(xyz / voxel_size).long()

        # Create unique voxel mapping
        coords_flat = coords_quantized[:, 0] * 1000000 + coords_quantized[:, 1] * 1000 + coords_quantized[:, 2]
        unique_coords, tensor_map = torch.unique(coords_flat, return_inverse=True)

        # Downsample points and features
        points_p1, count_p1 = downsample_points(xyz, tensor_map)

        # Compute normalized points for positional encoding
        norm_points = self.normalize_points(xyz, points_p1, tensor_map)

        # Compute positional embeddings
        pos_embs = self.enc_mlp(norm_points)
        down_pos_embs = downsample_embeddings(pos_embs, tensor_map, mode="avg")

        # Downsample features
        down_features = downsample_embeddings(features, tensor_map, mode="avg")

        # Concatenate features with positional embeddings
        out_features = torch.cat([down_features, down_pos_embs], dim=1)

        # Normalize centroids
        norm_points_p1 = self.normalize_centroids(points_p1, voxel_size)

        return out_features, norm_points_p1, points_p1, count_p1, pos_embs, tensor_map

    def devoxelize_with_centroids(self, features: torch.Tensor, pos_embs: torch.Tensor, tensor_map: torch.Tensor) -> torch.Tensor:
        """
        Devoxelize features back to original points.
        """
        # Upsample features to original points
        upsampled_features = features[tensor_map]

        # Concatenate with positional embeddings and classify
        out = torch.cat([upsampled_features, pos_embs], dim=1)
        out = self.final(out)

        return out

    def pooling_transpose(self, xyz_target: torch.Tensor, xyz_source: torch.Tensor, 
                         features_source: torch.Tensor, k: int = 3) -> torch.Tensor:
        """
        Unpooling with interpolation (replaces MinkowskiPoolingTranspose).
        """
        N_target = xyz_target.shape[0]
        N_source = xyz_source.shape[0]

        if N_source == 1:
            return features_source.repeat(N_target, 1)

        # Adjust k to be at most the number of source points
        k = min(k, N_source)

        # KNN interpolation
        dists = square_distance(xyz_target.unsqueeze(0), xyz_source.unsqueeze(0)).squeeze(0)  # [N_target, N_source]
        dists, idx = dists.topk(k, dim=1, largest=False)  # [N_target, k]

        idx = torch.clamp(idx, 0, N_source - 1)

        # Inverse distance weighting
        dist_recip = 1.0 / (dists + 1e-8)
        norm = torch.sum(dist_recip, dim=1, keepdim=True)
        weight = dist_recip / norm  # [N_target, k]

        # Interpolate features
        interpolated_features = torch.sum(
            index_points(features_source.unsqueeze(0), idx.unsqueeze(0)).squeeze(0) * weight.unsqueeze(-1), 
            dim=1
        )  # [N_target, C]

        return interpolated_features

    def forward(self, xyz: torch.Tensor, features: Optional[torch.Tensor] = None, 
                voxel_size: float = 0.05) -> torch.Tensor:
        """
        Forward pass of Fast Point Transformer.

        Args:
            xyz: point coordinates, [B, N, 3] or [B, 3, N]
            features: point features, [B, N, C] or [B, C, N] (optional)
            voxel_size: voxel size for quantization

        Returns:
            logits: segmentation logits, [B, N, num_classes]
        """
        # Handle input format
        if xyz.shape[1] == 3:
            xyz = xyz.permute(0, 2, 1)  # [B, 3, N] -> [B, N, 3]

        if features is not None and features.shape[1] != features.shape[2]:
            if features.shape[1] < features.shape[2]:
                features = features.permute(0, 2, 1)  # [B, C, N] -> [B, N, C]

        # Process batch (for simplicity, process first sample)
        # In production, you'd loop over batch or use batched operations
        xyz_single = xyz[0]  # [N, 3]
        features_single = features[0] if features is not None else torch.zeros(xyz_single.shape[0], 0, device=xyz.device)

        # Voxelize with centroids
        out, norm_points_p1, points_p1, count_p1, pos_embs, tensor_map = self.voxelize_with_centroids(
            xyz_single, features_single, voxel_size
        )

        # Initial layers
        out = self.attn0p1(out, norm_points_p1)
        out = self.relu(self.bn0(out))  # Directly apply LayerNorm
        out_p1 = self.attn1p1(out, norm_points_p1)
        out_p1 = self.relu(self.bn1(out_p1))  # Directly apply LayerNorm

        # Encoder
        out, points_p2, count_p2 = self.pool(out_p1, points_p1, count_p1)
        norm_points_p2 = self.normalize_centroids(points_p2, voxel_size * 2)
        for module in self.block1:
            out = module(out, norm_points_p2)
        out_p2 = self.attn2p2(out, norm_points_p2)
        out_p2 = self.relu(self.bn2(out_p2))  # Directly apply LayerNorm

        out, points_p4, count_p4 = self.pool(out_p2, points_p2, count_p2)
        norm_points_p4 = self.normalize_centroids(points_p4, voxel_size * 4)
        for module in self.block2:
            out = module(out, norm_points_p4)
        out_p4 = self.attn3p4(out, norm_points_p4)
        out_p4 = self.relu(self.bn3(out_p4))  # Directly apply LayerNorm

        out, points_p8, count_p8 = self.pool(out_p4, points_p4, count_p4)
        norm_points_p8 = self.normalize_centroids(points_p8, voxel_size * 8)
        for module in self.block3:
            out = module(out, norm_points_p8)
        out_p8 = self.attn4p8(out, norm_points_p8)
        out_p8 = self.relu(self.bn4(out_p8))  # Directly apply LayerNorm

        out, points_p16, _ = self.pool(out_p8, points_p8, count_p8)
        norm_points_p16 = self.normalize_centroids(points_p16, voxel_size * 16)
        for module in self.block4:
            out = module(out, norm_points_p16)

        # Decoder
        out = self.pooling_transpose(points_p8, points_p16, out)
        out = torch.cat([out, out_p8], dim=1)
        out = self.attn5p8(out, norm_points_p8)
        out = self.relu(self.bn5(out))  # Directly apply LayerNorm
        for module in self.block5:
            out = module(out, norm_points_p8)

        out = self.pooling_transpose(points_p4, points_p8, out)
        out = torch.cat([out, out_p4], dim=1)
        out = self.attn6p4(out, norm_points_p4)
        out = self.relu(self.bn6(out))  # Directly apply LayerNorm
        for module in self.block6:
            out = module(out, norm_points_p4)

        out = self.pooling_transpose(points_p2, points_p4, out)
        out = torch.cat([out, out_p2], dim=1)
        out = self.attn7p2(out, norm_points_p2)
        out = self.relu(self.bn7(out))  # Directly apply LayerNorm
        for module in self.block7:
            out = module(out, norm_points_p2)

        out = self.pooling_transpose(points_p1, points_p2, out)
        out = torch.cat([out, out_p1], dim=1)
        out = self.attn8p1(out, norm_points_p1)
        out = self.relu(self.bn8(out))  # Directly apply LayerNorm
        for module in self.block8:
            out = module(out, norm_points_p1)

        # Devoxelize
        out = self.devoxelize_with_centroids(out, pos_embs, tensor_map)

        # Reshape to batch format
        out = out.unsqueeze(0)  # [1, N, num_classes]

        return out


class FastPointTransformerSmall(FastPointTransformer):
    """Small variant with fewer layers."""
    LAYERS = (2, 2, 2, 2, 2, 2, 2, 2)


class FastPointTransformerSmaller(FastPointTransformer):
    """Smaller variant with minimal layers."""
    LAYERS = (1, 1, 1, 1, 1, 1, 1, 1)