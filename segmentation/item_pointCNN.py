"""
PointCNN: Convolution On X-Transformed Points
Complete Python implementation for segmentation tasks

Based on the paper: https://arxiv.org/pdf/1801.07791.pdf
Original paper by: Yangyan Li, Rui Bu, Mingchao Sun, Baoquan Chen

This implementation follows the reference PyTorch implementation structure.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Callable, Optional, Union
import numpy as np


# Type definitions
UFloatTensor = Union[torch.FloatTensor, torch.cuda.FloatTensor]
ULongTensor = Union[torch.LongTensor, torch.cuda.LongTensor]


def knn_indices_func(rep_pts: torch.Tensor, pts: torch.Tensor, K: int, D: int) -> torch.Tensor:
    """
    Pure PyTorch implementation of K-Nearest Neighbors search.

    Args:
        rep_pts: Representative points [N, P, dims]
        pts: Point cloud [N, x, dims]
        K: Number of nearest neighbors to collect
        D: "Spread" of neighboring points (dilation factor)

    Returns:
        indices: Array of indices [N, P, K] into pts
    """
    device = rep_pts.device
    N, P, dims = rep_pts.shape
    _, x, _ = pts.shape

    # Compute pairwise distances
    rep_pts_expanded = rep_pts.unsqueeze(2)  # [N, P, 1, dims]
    pts_expanded = pts.unsqueeze(1)  # [N, 1, x, dims]

    # Compute squared distances
    dist2 = torch.sum((rep_pts_expanded - pts_expanded) ** 2, dim=-1)  # [N, P, x]

    # Get top K*D+1 nearest neighbors (including the point itself)
    k_neighbors = min(K * D + 1, x)
    _, indices = torch.topk(dist2, k_neighbors, dim=2, largest=False, sorted=True)

    # Select every D-th neighbor (dilation), excluding the first one
    if D > 1:
        indices = indices[:, :, 1::D]
    else:
        indices = indices[:, :, 1:K+1]

    # Ensure we have exactly K neighbors
    if indices.shape[2] < K:
        padding = indices[:, :, -1:].repeat(1, 1, K - indices.shape[2])
        indices = torch.cat([indices, padding], dim=2)
    elif indices.shape[2] > K:
        indices = indices[:, :, :K]

    return indices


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

    N = points.shape[1]
    idx = torch.clamp(idx, 0, N - 1)

    new_points = points[batch_indices, idx, :]
    return new_points


class Dense(nn.Module):
    """
    Single layer perceptron with optional activation, batch normalization, and dropout.
    """
    def __init__(self, in_features: int, out_features: int, drop_rate: float = 0.0,
                 with_bn: bool = True, activation: Optional[nn.Module] = None):
        super(Dense, self).__init__()

        self.linear = nn.Linear(in_features, out_features)
        self.activation = activation if activation is not None else nn.ReLU()
        self.bn = nn.BatchNorm1d(out_features) if with_bn else None
        self.drop = nn.Dropout(drop_rate) if drop_rate > 0 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Store original shape
        orig_shape = x.shape

        # Reshape to [batch, in_features] for linear layer
        x = x.view(-1, orig_shape[-1])
        x = self.linear(x)

        # Apply batch norm if available
        if self.bn is not None:
            x = self.bn(x)

        # Apply activation
        if self.activation is not None:
            x = self.activation(x)

        # Apply dropout
        if self.drop is not None:
            x = self.drop(x)

        # Reshape back
        new_shape = list(orig_shape[:-1]) + [x.shape[-1]]
        x = x.view(*new_shape)

        return x


class Conv(nn.Module):
    """
    2D convolutional layer with optional activation and batch normalization.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: Tuple[int, int],
                 with_bn: bool = True, activation: Optional[nn.Module] = None):
        super(Conv, self).__init__()

        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, bias=not with_bn)
        self.activation = activation if activation is not None else nn.ReLU()
        self.bn = nn.BatchNorm2d(out_channels, momentum=0.9) if with_bn else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.activation is not None:
            x = self.activation(x)
        return x


class SepConv(nn.Module):
    """
    Depthwise separable convolution with optional activation and batch normalization.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: Tuple[int, int],
                 depth_multiplier: int = 1, with_bn: bool = True, activation: Optional[nn.Module] = None):
        super(SepConv, self).__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * depth_multiplier, kernel_size, groups=in_channels),
            nn.Conv2d(in_channels * depth_multiplier, out_channels, 1, bias=not with_bn)
        )

        self.activation = activation if activation is not None else nn.ReLU()
        self.bn = nn.BatchNorm2d(out_channels, momentum=0.9) if with_bn else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.activation is not None:
            x = self.activation(x)
        return x


def EndChannels(f):
    """Class decorator to apply 2D convolution along end channels."""
    class WrappedLayer(nn.Module):
        def __init__(self):
            super(WrappedLayer, self).__init__()
            self.f = f

        def forward(self, x):
            x = x.permute(0, 3, 1, 2)
            x = self.f(x)
            x = x.permute(0, 2, 3, 1)
            return x

    return WrappedLayer()


class XConv(nn.Module):
    """Convolution over a single point and its neighbors."""

    def __init__(self, C_in: int, C_out: int, dims: int, K: int,
                 P: int, C_mid: int, depth_multiplier: int) -> None:
        """
        Args:
            C_in: Input dimension of the points' features
            C_out: Output dimension of the representative point features
            dims: Spatial dimensionality of points
            K: Number of neighbors to convolve over
            P: Number of representative points
            C_mid: Dimensionality of lifted point features
            depth_multiplier: Depth multiplier for internal depthwise separable convolution
        """
        super(XConv, self).__init__()

        self.C_in = C_in
        self.C_mid = C_mid
        self.dims = dims
        self.K = K
        self.P = P

        # Main dense linear layers
        self.dense1 = Dense(dims, C_mid)
        self.dense2 = Dense(C_mid, C_mid)

        # Layers to generate X-transformation matrix
        self.x_trans = nn.Sequential(
            EndChannels(Conv(
                in_channels=dims,
                out_channels=K*K,
                kernel_size=(1, K),
                with_bn=False
            )),
            Dense(K*K, K*K, with_bn=False),
            Dense(K*K, K*K, with_bn=False, activation=None)
        )

        # End convolution
        self.end_conv = EndChannels(SepConv(
            in_channels=C_mid + C_in,
            out_channels=C_out,
            kernel_size=(1, K),
            depth_multiplier=depth_multiplier
        ))

    def forward(self, x: Tuple[UFloatTensor, UFloatTensor, Optional[UFloatTensor]]) -> UFloatTensor:
        """
        Applies XConv to the input data.

        Args:
            x: (rep_pt, pts, fts) where
                - rep_pt: Representative points [N, P, dims]
                - pts: Regional point cloud [N, P, K, dims]
                - fts: Regional features [N, P, K, C_in] or None

        Returns:
            Features aggregated into point rep_pt [N, P, C_out]
        """
        rep_pt, pts, fts = x

        if fts is not None:
            assert(rep_pt.size()[0] == pts.size()[0] == fts.size()[0])
            assert(rep_pt.size()[1] == pts.size()[1] == fts.size()[1])
            assert(pts.size()[2] == fts.size()[2] == self.K)
            assert(fts.size()[3] == self.C_in)
        else:
            assert(rep_pt.size()[0] == pts.size()[0])
            assert(rep_pt.size()[1] == pts.size()[1])
            assert(pts.size()[2] == self.K)
        assert(rep_pt.size()[2] == pts.size()[3] == self.dims)

        N = len(pts)
        P = rep_pt.size()[1]
        p_center = torch.unsqueeze(rep_pt, dim=2)  # [N, P, 1, dims]

        # Move pts to local coordinate system of rep_pt
        pts_local = pts - p_center  # [N, P, K, dims]

        # Individually lift each point into C_mid space
        fts_lifted0 = self.dense1(pts_local)
        fts_lifted = self.dense2(fts_lifted0)  # [N, P, K, C_mid]

        if fts is None:
            fts_cat = fts_lifted
        else:
            fts_cat = torch.cat((fts_lifted, fts), -1)  # [N, P, K, C_mid + C_in]

        # Learn the X-transformation matrix
        X_shape = (N, P, self.K, self.K)
        X = self.x_trans(pts_local)
        X = X.view(*X_shape)

        # Weight and permute fts_cat with the learned X
        fts_X = torch.matmul(X, fts_cat)
        fts_p = self.end_conv(fts_X).squeeze(dim=2)

        return fts_p


class PointCNN(nn.Module):
    """Pointwise convolutional model."""

    def __init__(self, C_in: int, C_out: int, dims: int, K: int, D: int, P: int,
                 r_indices_func: Callable[[UFloatTensor, UFloatTensor, int, int], ULongTensor]) -> None:
        """
        Args:
            C_in: Input dimension of the points' features
            C_out: Output dimension of the representative point features
            dims: Spatial dimensionality of points
            K: Number of neighbors to convolve over
            D: "Spread" of neighboring points
            P: Number of representative points
            r_indices_func: Selector function for regional indices
        """
        super(PointCNN, self).__init__()

        C_mid = C_out // 2 if C_in == 0 else C_out // 4

        if C_in == 0:
            depth_multiplier = 1
        else:
            depth_multiplier = min(int(np.ceil(C_out / C_in)), 4)

        self.r_indices_func = lambda rep_pts, pts: r_indices_func(rep_pts, pts, K, D)
        self.dense = Dense(C_in, C_out // 2) if C_in != 0 else None
        self.x_conv = XConv(C_out // 2 if C_in != 0 else C_in, C_out, dims, K, P, C_mid, depth_multiplier)
        self.D = D

    def select_region(self, pts: UFloatTensor, pts_idx: ULongTensor) -> UFloatTensor:
        """
        Selects neighborhood points based on output of r_indices_func.

        Args:
            pts: Point cloud to select regional points from [N, x, dims]
            pts_idx: Indices of points in region to be selected [N, P, K]

        Returns:
            Local neighborhoods around each representative point [N, P, K, dims]
        """
        regions = torch.stack([
            pts[n][idx, :] for n, idx in enumerate(torch.unbind(pts_idx, dim=0))
        ], dim=0)
        return regions

    def forward(self, x: Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]) -> torch.FloatTensor:
        """
        Given a set of representative points, a point cloud, and its corresponding features,
        return a new set of representative points with features projected from the point cloud.

        Args:
            x: (rep_pts, pts, fts) where
                - rep_pts: Representative points [N, P, dims]
                - pts: Regional point cloud [N, x, dims]
                - fts: Regional features [N, x, C_in]

        Returns:
            Features aggregated to rep_pts [N, P, C_out]
        """
        rep_pts, pts, fts = x
        fts = self.dense(fts) if fts is not None else fts

        # Get regional indices (KNN search)
        pts_idx = self.r_indices_func(rep_pts.cpu(), pts.cpu())
        if pts_idx.device != pts.device:
            pts_idx = pts_idx.to(pts.device)

        pts_regional = self.select_region(pts, pts_idx)
        fts_regional = self.select_region(fts, pts_idx) if fts is not None else fts
        fts_p = self.x_conv((rep_pts, pts_regional, fts_regional))

        return fts_p


class RandPointCNN(nn.Module):
    """PointCNN with randomly subsampled representative points."""

    def __init__(self, C_in: int, C_out: int, dims: int, K: int, D: int, P: int,
                 r_indices_func: Callable[[UFloatTensor, UFloatTensor, int, int], ULongTensor]) -> None:
        """See documentation for PointCNN."""
        super(RandPointCNN, self).__init__()
        self.pointcnn = PointCNN(C_in, C_out, dims, K, D, P, r_indices_func)
        self.P = P

    def forward(self, x: Tuple[UFloatTensor, UFloatTensor]) -> Tuple[UFloatTensor, UFloatTensor]:
        """
        Given a point cloud and its corresponding features, return a new set of
        randomly-sampled representative points with features projected from the point cloud.

        Args:
            x: (pts, fts) where
                - pts: Regional point cloud [N, x, dims]
                - fts: Regional features [N, x, C_in]

        Returns:
            rep_pts: Randomly subsampled points [N, P, dims]
            rep_pts_fts: Representative point features [N, P, C_out]
        """
        pts, fts = x
        if 0 < self.P < pts.size()[1]:
            # Select random set of indices of subsampled points
            idx = np.random.choice(pts.size()[1], self.P, replace=False).tolist()
            rep_pts = pts[:, idx, :]
        else:
            # All input points are representative points
            rep_pts = pts
        rep_pts_fts = self.pointcnn((rep_pts, pts, fts))
        return rep_pts, rep_pts_fts


class PointCNNSegmentation(nn.Module):
    """
    PointCNN for semantic segmentation tasks.
    Encoder-decoder architecture with skip connections.
    """
    def __init__(self,
                 num_classes: int = 2,
                 in_channels: int = 6,
                 enc_configs: list = None,
                 dec_configs: list = None):
        """
        Args:
            num_classes: Number of segmentation classes
            in_channels: Input feature channels (3 for xyz + 3 for rgb)
            enc_configs: List of encoder layer configurations
            dec_configs: List of decoder layer configurations
        """
        super(PointCNNSegmentation, self).__init__()

        self.num_classes = num_classes
        self.in_channels = in_channels

        # Default encoder configurations
        if enc_configs is None:
            enc_configs = [
                {'C_out': 64, 'K': 8, 'D': 1, 'P': 1024},
                {'C_out': 128, 'K': 12, 'D': 2, 'P': 512},
                {'C_out': 256, 'K': 16, 'D': 2, 'P': 128},
                {'C_out': 512, 'K': 16, 'D': 3, 'P': 32},
            ]

        # Default decoder configurations
        if dec_configs is None:
            dec_configs = [
                {'C_out': 256, 'K': 16, 'D': 2, 'P': 128},
                {'C_out': 128, 'K': 12, 'D': 2, 'P': 512},
                {'C_out': 128, 'K': 8, 'D': 1, 'P': 1024},
            ]

        self.enc_configs = enc_configs
        self.dec_configs = dec_configs

        # Build encoder layers
        self.enc_layers = nn.ModuleList()
        C_in = in_channels
        for config in enc_configs:
            layer = RandPointCNN(
                C_in=C_in,
                C_out=config['C_out'],
                dims=3,
                K=config['K'],
                D=config['D'],
                P=config['P'],
                r_indices_func=knn_indices_func
            )
            self.enc_layers.append(layer)
            C_in = config['C_out']

        # Build decoder layers
        self.dec_layers = nn.ModuleList()
        for i, config in enumerate(dec_configs):
            # Input channels = encoder output + skip connection
            if i == 0:
                C_in = enc_configs[-1]['C_out'] + enc_configs[-2]['C_out']
            else:
                C_in = dec_configs[i-1]['C_out'] + enc_configs[-i-2]['C_out']

            layer = PointCNN(
                C_in=C_in,
                C_out=config['C_out'],
                dims=3,
                K=config['K'],
                D=config['D'],
                P=config['P'],
                r_indices_func=knn_indices_func
            )
            self.dec_layers.append(layer)

        # Final segmentation head
        final_C_in = dec_configs[-1]['C_out'] + in_channels
        self.seg_head = nn.Sequential(
            Dense(final_C_in, 128),
            nn.Dropout(0.5),
            Dense(128, num_classes, with_bn=False, activation=None)
        )

    def forward(self, xyz: torch.Tensor, features: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass of PointCNN.

        Args:
            xyz: point coordinates, [B, 3, N] or [B, N, 3]
            features: point features, [B, C, N] or [B, N, C] (optional)

        Returns:
            logits: segmentation logits, [B, num_classes, N]
        """
        # Handle input format - convert to [B, N, C]
        if xyz.shape[1] == 3:
            xyz = xyz.permute(0, 2, 1)

        if features is not None:
            if features.shape[1] != features.shape[2] and features.shape[1] < features.shape[2]:
                features = features.permute(0, 2, 1)

        # Combine xyz and features
        if features is not None:
            pts_fts = torch.cat([xyz, features], dim=-1)
        else:
            pts_fts = xyz

        # Store original points
        pts_0 = xyz
        fts_0 = pts_fts

        # Encoder
        enc_pts = [pts_0]
        enc_fts = [fts_0]

        pts = pts_0
        fts = fts_0

        for layer in self.enc_layers:
            pts, fts = layer((pts, fts))
            enc_pts.append(pts)
            enc_fts.append(fts)

        # Decoder
        for i, layer in enumerate(self.dec_layers):
            # Get target points from encoder
            target_pts = enc_pts[-(i+2)]

            # Interpolate features to target resolution
            N, P_target, _ = target_pts.shape
            _, P_current, _ = pts.shape

            # Compute distances for interpolation
            dist = torch.cdist(target_pts, pts)
            k = min(3, P_current)
            dists, indices = torch.topk(dist, k, dim=2, largest=False)

            # Inverse distance weighting
            weights = 1.0 / (dists + 1e-8)
            weights = weights / weights.sum(dim=2, keepdim=True)

            # Interpolate features
            neighbor_fts = index_points(fts, indices)
            interpolated_fts = (neighbor_fts * weights.unsqueeze(-1)).sum(dim=2)

            # Concatenate with skip connection
            skip_fts = enc_fts[-(i+2)]
            fts = torch.cat([interpolated_fts, skip_fts], dim=-1)

            # Apply decoder layer
            fts = layer((target_pts, target_pts, fts))
            pts = target_pts

        # Final interpolation to original resolution
        if pts.shape[1] != pts_0.shape[1]:
            dist = torch.cdist(pts_0, pts)
            k = min(3, pts.shape[1])
            dists, indices = torch.topk(dist, k, dim=2, largest=False)
            weights = 1.0 / (dists + 1e-8)
            weights = weights / weights.sum(dim=2, keepdim=True)
            neighbor_fts = index_points(fts, indices)
            fts = (neighbor_fts * weights.unsqueeze(-1)).sum(dim=2)

        # Concatenate with original features
        fts = torch.cat([fts, fts_0], dim=-1)

        # Apply segmentation head
        logits = self.seg_head(fts)

        # Convert to [B, num_classes, N] format
        logits = logits.permute(0, 2, 1)

        return logits