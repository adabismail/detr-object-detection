# models/backbone.py
import torch
import math
from torch import nn
from torchvision.models import resnet50, ResNet50_Weights

class PositionEmbeddingSine(nn.Module):
    """
    Standard sine/cosine positional encoding for DETR.
    This creates the spatial "map" so the Transformer knows where features are located.
    """
    def __init__(self, num_pos_feats=128, temperature=10000, normalize=True, scale=None):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale

    def forward(self, x):
        mask = torch.zeros((x.shape[0], x.shape[2], x.shape[3]), dtype=torch.bool, device=x.device)
        not_mask = ~mask
        
        y_embed = not_mask.cumsum(1, dtype=torch.float32)
        x_embed = not_mask.cumsum(2, dtype=torch.float32)

        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        
        # Interleave sine and cosine
        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
        
        # Concatenate y and x positional encodings
        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
        return pos


class Backbone(nn.Module):
    """
    ResNet-50 feature extractor. We strip the classification head and freeze early layers
    to speed up the backward pass during your 3-hour training window.
    """
    def __init__(self):
        super().__init__()
        # Load the raw ResNet-50 layers
        backbone = resnet50(weights=ResNet50_Weights.DEFAULT)
        
        # Keep layers up to the final convolutional feature map (layer4)
        self.body = nn.Sequential(*list(backbone.children())[:-2])
        self.num_channels = 2048
        
        # Freeze the first few layers (Stem and Layer 1)
        for name, parameter in self.body.named_parameters():
            if 'layer2' not in name and 'layer3' not in name and 'layer4' not in name:
                parameter.requires_grad_(False)

    def forward(self, x):
        # Extract features from the thermal image tensor
        return self.body(x)


class Joiner(nn.Sequential):
    """
    A simple wrapper that passes the input through the CNN backbone,
    and then generates the positional encodings for those extracted features.
    """
    def __init__(self, backbone, position_embedding):
        super().__init__(backbone, position_embedding)

    def forward(self, x):
        features = self[0](x)           # Forward pass through CNN
        pos = self[1](features)         # Generate spatial map for these features
        return features, pos


def build_backbone(hidden_dim=256):
    """
    Factory function to instantiate the complete backbone module.
    The hidden_dim is divided by 2 because we concatenate X and Y positional encodings.
    """
    position_embedding = PositionEmbeddingSine(hidden_dim // 2, normalize=True)
    backbone = Backbone()
    model = Joiner(backbone, position_embedding)
    model.num_channels = backbone.num_channels
    return model