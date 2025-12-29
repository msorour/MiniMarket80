import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
import numpy as np
import time

try:
    from torch_points import knn
except (ModuleNotFoundError, ImportError):
    from torch_points_kernels import knn

class SharedMLP(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=1,
        stride=1,
        transpose=False,
        padding_mode='zeros',
        bn=False,
        activation_fn=None
    ):
        super(SharedMLP, self).__init__()

        conv_fn = nn.ConvTranspose2d if transpose else nn.Conv2d

        self.conv = conv_fn(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding_mode=padding_mode
        )
        self.batch_norm = nn.BatchNorm2d(out_channels, eps=1e-6, momentum=0.99) if bn else None
        self.activation_fn = activation_fn

    def forward(self, input):
        r"""
        Forward pass of the network

        Parameters
        ----
        input: torch.Tensor, shape (B, d_in, N, K)

        Returns
        ----
        torch.Tensor, shape (B, d_out, N, K)
        """
        x = self.conv(input)
        if self.batch_norm:
            x = self.batch_norm(x)
        if self.activation_fn:
            x = self.activation_fn(x)
        return x


class LocalSpatialEncoding(nn.Module):
    def __init__(self, d, num_neighbors, device):
        super(LocalSpatialEncoding, self).__init__()

        self.num_neighbors = num_neighbors
        self.mlp = SharedMLP(10, d, bn=True, activation_fn=nn.ReLU())

        self.device = device

    def forward(self, coords, features, idx, dist):
        r"""
        Forward pass

        Parameters
        ----
        coords: torch.Tensor, shape (B, N, 3)
            coordinates of the point cloud
        features: torch.Tensor, shape (B, d, N, 1)
            features of the point cloud
        idx: torch.Tensor, shape (B, N, K)
            indices of neighbors
        dist: torch.Tensor, shape (B, N, K)
            distances to neighbors

        Returns
        ----
        torch.Tensor, shape (B, 2*d, N, K)
        """
        B, N, K = idx.size()
        extended_idx = idx.unsqueeze(1).expand(B, 3, N, K)
        extended_coords = coords.transpose(-2,-1).unsqueeze(-1).expand(B, 3, N, K)
        neighbors = torch.gather(extended_coords, 2, extended_idx)
        
        concat = torch.cat((
            extended_coords,
            neighbors,
            extended_coords - neighbors,
            dist.unsqueeze(-3)
        ), dim=-3).to(self.device)
        return torch.cat((
            self.mlp(concat),
            features.expand(B, -1, N, K)
        ), dim=-3)


class AttentivePooling(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(AttentivePooling, self).__init__()

        self.score_fn = nn.Sequential(
            nn.Linear(in_channels, in_channels, bias=False),
            nn.Softmax(dim=-2)
        )
        self.mlp = SharedMLP(in_channels, out_channels, bn=True, activation_fn=nn.ReLU())

    def forward(self, x):
        r"""
        Forward pass

        Parameters
        ----
        x: torch.Tensor, shape (B, d_in, N, K)

        Returns
        ----
        torch.Tensor, shape (B, d_out, N, 1)
        """
        scores = self.score_fn(x.permute(0,2,3,1)).permute(0,3,1,2)
        features = torch.sum(scores * x, dim=-1, keepdim=True)
        return self.mlp(features)


class LocalFeatureAggregation(nn.Module):
    def __init__(self, d_in, d_out, num_neighbors, device='cpu'):
        super(LocalFeatureAggregation, self).__init__()

        self.num_neighbors = num_neighbors

        self.mlp1 = SharedMLP(d_in, d_out//2, activation_fn=nn.LeakyReLU(0.2))
        self.mlp2 = SharedMLP(d_out, 2*d_out)
        self.shortcut = SharedMLP(d_in, 2*d_out, bn=True)

        self.lse1 = LocalSpatialEncoding(d_out//2, num_neighbors, device)
        self.lse2 = LocalSpatialEncoding(d_out//2, num_neighbors, device)

        self.pool1 = AttentivePooling(d_out, d_out//2)
        self.pool2 = AttentivePooling(d_out, d_out)

        self.lrelu = nn.LeakyReLU()
        

    def forward(self, coords, features):
        r"""
        Forward pass

        Parameters
        ----
        coords: torch.Tensor, shape (B, N, 3)
            coordinates of the point cloud
        features: torch.Tensor, shape (B, d_in, N, 1)
            features of the point cloud

        Returns
        ----
        torch.Tensor, shape (B, 2*d_out, N, 1)
        """
        knn_output = knn(coords.cpu().contiguous(), coords.cpu().contiguous(), self.num_neighbors)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        coords = coords.to(device)
        features = features.to(device)
        
        x = self.mlp1(features)

        x = self.lse1(coords, x, knn_output[0].to(device), knn_output[1].to(device))
        x = self.pool1(x)

        x = self.lse2(coords, x, knn_output[0].to(device), knn_output[1].to(device))
        x = self.pool2(x)

        x = x.to(device)

        return self.lrelu(self.mlp2(x) + self.shortcut(features).to(device))


class RandLANet(nn.Module):
    def __init__(self, d_in, num_classes, num_neighbors=16, decimation=4, device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')):
        super(RandLANet, self).__init__()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_neighbors = num_neighbors
        self.decimation = decimation

        self.fc_start = nn.Linear(d_in, 8)
        self.bn_start = nn.Sequential(
            nn.BatchNorm2d(8, eps=1e-6, momentum=0.99),
            nn.LeakyReLU(0.2)
        )

        # encoding layers
        self.encoder = nn.ModuleList([
            LocalFeatureAggregation(8, 16, num_neighbors, device),
            LocalFeatureAggregation(32, 64, num_neighbors, device),
            LocalFeatureAggregation(128, 128, num_neighbors, device),
            LocalFeatureAggregation(256, 256, num_neighbors, device)
        ])

        self.mlp = SharedMLP(512, 512, activation_fn=nn.ReLU())

        # decoding layers
        decoder_kwargs = dict(
            transpose=True,
            bn=True,
            activation_fn=nn.ReLU()
        )
        self.decoder = nn.ModuleList([
            SharedMLP(1024, 256, **decoder_kwargs),
            SharedMLP(512, 128, **decoder_kwargs),
            SharedMLP(256, 32, **decoder_kwargs),
            SharedMLP(64, 8, **decoder_kwargs)
        ])

        # final semantic prediction
        self.fc_end = nn.Sequential(
            SharedMLP(8, 64, bn=True, activation_fn=nn.ReLU()),
            SharedMLP(64, 32, bn=True, activation_fn=nn.ReLU()),
            nn.Dropout(),
            SharedMLP(32, num_classes)
        )
        self.device = device

        self = self.to(device)

    def forward(self, input):
        r"""
        Forward pass

        Parameters
        ----
        input: torch.Tensor, shape (B, N, d_in)
            input points

        Returns
        ----
        torch.Tensor, shape (B, num_classes, N)
            segmentation scores for each point
        """
        N = input.size(1)
        d = self.decimation
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Ensure input is on the correct device
        input = input.to(device)
        coords = input[...,:3].clone().to(device)
        x = self.fc_start(input).transpose(-2,-1).unsqueeze(-1).to(device)
        x = self.bn_start(x) # shape (B, d, N, 1)

        decimation_ratio = 1

        # <<<< ENCODER
        x_stack = []

        permutation = torch.randperm(N, device=device)
        coords = coords[:,permutation]
        x = x[:,:,permutation]
        x = x.to(device)

        for lfa in self.encoder:
            x = lfa(coords[:,:N//decimation_ratio], x)
            x_stack.append(x.clone())
            decimation_ratio *= d
            x = x[:,:,:N//decimation_ratio]

        x = self.mlp(x)

        # <<<< DECODER
        for mlp in self.decoder:
            neighbors, _ = knn(
                coords[:,:N//decimation_ratio].cpu().contiguous(),
                coords[:,:d*N//decimation_ratio].cpu().contiguous(),
                1
            )
            neighbors = neighbors.to(self.device)

            extended_neighbors = neighbors.unsqueeze(1).expand(-1, x.size(1), -1, 1)

            x_neighbors = torch.gather(x, -2, extended_neighbors)

            x = torch.cat((x_neighbors, x_stack.pop()), dim=1)

            x = mlp(x)

            decimation_ratio //= d

        # >>>> DECODER
        x = x[:,:,torch.argsort(permutation).to(device)]
        scores = self.fc_end(x)
        scores = scores.permute(0, 2, 1, 3)
        return scores.squeeze(-1)


class RandLANet_SegLoss(nn.Module):
    def __init__(self, alpha=None, gamma=0, size_average=True, dice=False):
        super(RandLANet_SegLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.size_average = size_average
        self.dice = dice

        if isinstance(alpha,(float, int)): 
            self.alpha = torch.Tensor([alpha,1-alpha])
        if isinstance(alpha,(list, np.ndarray)): 
            self.alpha = torch.Tensor(alpha)

        self.cross_entropy_loss = nn.CrossEntropyLoss(weight=self.alpha)
        

    def forward(self, predictions, targets, pred_choice=None):
        # Ensure cross_entropy_loss weight is on the correct device
        if self.cross_entropy_loss.weight is not None:
            self.cross_entropy_loss.weight = self.cross_entropy_loss.weight.to(predictions.device)
        
        ce_loss = self.cross_entropy_loss(predictions.transpose(2, 1), targets)

        predictions = predictions.contiguous().view(-1, predictions.size(2)) 
        pn = F.softmax(predictions, dim=1)
        pn = pn.gather(1, targets.view(-1, 1)).view(-1)

        loss = ((1 - pn)**self.gamma * ce_loss)
        if self.size_average: 
            loss = loss.mean() 
        else: 
            loss = loss.sum()

        if self.dice: 
            return loss + self.dice_loss(targets, pred_choice, eps=1)
        else: 
            return loss
    
    @staticmethod
    def dice_loss(predictions, targets, eps=1):
        ''' Compute Dice loss, directly compare predictions with truth '''

        targets = targets.reshape(-1)
        predictions = predictions.reshape(-1)

        cats = torch.unique(targets)

        top = 0
        bot = 0
        for c in cats:
            locs = targets == c

            # get truth and predictions for each class
            y_tru = targets[locs]
            y_hat = predictions[locs]

            top += torch.sum(y_hat == y_tru)
            bot += len(y_tru) + len(y_hat)

        return 1 - 2*((top + eps)/(bot + eps)) 


def compute_iou(targets, predictions):
    """
    Compute the Intersection over Union (IoU) for each class and then average.
    
    Args:
        targets: Ground truth labels, shape (B, N)
        predictions: Predicted labels, shape (B, N)
    
    Returns:
        Average IoU across all classes
    """
    device = targets.device
    targets = targets.view(-1)
    predictions = predictions.view(-1)
    
    classes = torch.unique(targets)
    
    iou_sum = torch.tensor(0.0, device=device)
    count = 0
    
    for cls in classes:
        target_mask = (targets == cls)
        pred_mask = (predictions == cls)
        
        intersection = torch.logical_and(target_mask, pred_mask).sum().float()
        union = torch.logical_or(target_mask, pred_mask).sum().float()
        
        if union > 0:
            iou = intersection / union
            iou_sum += iou
            count += 1
    
    mean_iou = iou_sum / count if count > 0 else torch.tensor(0.0, device=device)
    
    return mean_iou