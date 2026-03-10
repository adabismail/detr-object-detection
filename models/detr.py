# models/detr.py
import torch
from torch import nn
import torch.nn.functional as F
from .backbone import build_backbone
from .transformer import DETRTransformer

class DETR(nn.Module):
    def __init__(self, backbone, transformer, num_classes, num_queries):
        super().__init__()
        self.num_queries = num_queries
        self.transformer = transformer
        hidden_dim = transformer.d_model

        self.class_embed = nn.Linear(hidden_dim, num_classes + 1) #no object thus + 1
        self.bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3) #bb coord
        
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        
        self.input_proj = nn.Conv2d(backbone.num_channels, hidden_dim, kernel_size=1)
        self.backbone = backbone

    def forward(self, samples: torch.Tensor):
        #Your Joiner backbone outputs BOTH features and positional maps!
        features, pos = self.backbone(samples)
        
        #Project down to 256 dimensions
        src = self.input_proj(features)
        
        #Flatten the (H, W) spatial grid to a 1D sequence for the Transformer
        bs, c, h, w = src.shape
        src = src.flatten(2).permute(0, 2, 1)        # Shape: (Batch, HW, Channel)
        pos = pos.flatten(2).permute(0, 2, 1)        # Shape: (Batch, HW, Channel)
        
        # Format the queries
        query_embed = self.query_embed.weight.unsqueeze(0).repeat(bs, 1, 1)
        
        #Pass through your from-scratch Transformer
        hs = self.transformer(src, query_embed, pos)
        
        #Extract predictions from the LAST decoder layer output
        outputs_class = self.class_embed(hs[-1])
        outputs_coord = self.bbox_embed(hs[-1]).sigmoid() 
        
        return {'pred_logits': outputs_class, 'pred_boxes': outputs_coord}

class MLP(nn.Module):
    """ Simple multi-layer perceptron for coordinate prediction """
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x

def build_detr(num_classes=9, num_queries=100):
    backbone = build_backbone(hidden_dim=256)
    transformer = DETRTransformer(
        d_model=256, 
        dropout=0.1, 
        nhead=8, 
        dim_feedforward=2048, 
        num_encoder_layers=6, 
        num_decoder_layers=6
    )
    
    return DETR(backbone, transformer, num_classes=num_classes, num_queries=num_queries)