"""
Hybrid CNN-Transformer Architecture for Object Detection
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torch.nn import MultiheadAttention, TransformerEncoder, TransformerEncoderLayer
import math


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer"""
    
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        return x + self.pe[:x.size(0), :]


class CNNBackbone(nn.Module):
    """CNN backbone for feature extraction"""
    
    def __init__(self, backbone='resnet50', pretrained=True):
        super().__init__()
        
        if backbone == 'resnet50':
            self.backbone = models.resnet50(pretrained=pretrained)
            # Remove the final classification layers
            self.backbone = nn.Sequential(*list(self.backbone.children())[:-2])
            self.feature_dim = 2048
        elif backbone == 'resnet34':
            self.backbone = models.resnet34(pretrained=pretrained)
            self.backbone = nn.Sequential(*list(self.backbone.children())[:-2])
            self.feature_dim = 512
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
    
    def forward(self, x):
        """Extract features from CNN backbone"""
        features = self.backbone(x)  # [B, C, H, W]
        return features


class FeatureProjection(nn.Module):
    """Project CNN features to transformer dimension"""
    
    def __init__(self, cnn_feature_dim, transformer_dim):
        super().__init__()
        self.projection = nn.Conv2d(cnn_feature_dim, transformer_dim, kernel_size=1)
        self.norm = nn.LayerNorm(transformer_dim)
    
    def forward(self, x):
        # Project features
        x = self.projection(x)  # [B, transformer_dim, H, W]
        
        # Reshape for transformer: [B, H*W, transformer_dim]
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # [B, H*W, C]
        
        # Layer normalization
        x = self.norm(x)
        
        return x, H, W


class TransformerEncoder(nn.Module):
    """Transformer encoder for global context modeling"""
    
    def __init__(self, d_model=256, nhead=8, num_layers=6, dim_feedforward=2048, dropout=0.1):
        super().__init__()
        
        self.d_model = d_model
        self.pos_encoding = PositionalEncoding(d_model)
        
        encoder_layer = TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        # Add positional encoding
        x = self.pos_encoding(x.transpose(0, 1)).transpose(0, 1)
        x = self.dropout(x)
        
        # Apply transformer
        x = self.transformer(x)
        
        return x


class DetectionHead(nn.Module):
    """Detection head for bounding box regression and classification"""
    
    def __init__(self, d_model, num_classes, num_queries=100):
        super().__init__()
        
        self.num_queries = num_queries
        self.num_classes = num_classes
        
        # Query embeddings (learnable object queries)
        self.query_embed = nn.Embedding(num_queries, d_model)
        
        # Cross-attention layers
        self.cross_attention = MultiheadAttention(d_model, num_heads=8, batch_first=True)
        
        # Classification head
        self.class_embed = nn.Linear(d_model, num_classes + 1)  # +1 for background
        
        # Bounding box regression head
        self.bbox_embed = nn.Linear(d_model, 4)  # [x, y, w, h]
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, features):
        """
        Args:
            features: [B, H*W, d_model] - transformer features
        Returns:
            class_logits: [B, num_queries, num_classes+1]
            bbox_coords: [B, num_queries, 4]
        """
        B, N, C = features.shape
        
        # Get query embeddings
        queries = self.query_embed.weight.unsqueeze(0).repeat(B, 1, 1)  # [B, num_queries, d_model]
        
        # Cross-attention: queries attend to features
        attended_features, _ = self.cross_attention(queries, features, features)
        
        # Classification
        class_logits = self.class_embed(attended_features)  # [B, num_queries, num_classes+1]
        
        # Bounding box regression
        bbox_coords = self.bbox_embed(attended_features)  # [B, num_queries, 4]
        bbox_coords = torch.sigmoid(bbox_coords)  # Normalize to [0, 1]
        
        return class_logits, bbox_coords


class HybridCNNTransformer(nn.Module):
    """Hybrid CNN-Transformer for Object Detection"""
    
    def __init__(
        self,
        num_classes=20,
        backbone='resnet50',
        d_model=256,
        nhead=8,
        num_layers=6,
        num_queries=100,
        pretrained=True
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.num_queries = num_queries
        
        # CNN backbone for feature extraction
        self.cnn_backbone = CNNBackbone(backbone, pretrained)
        
        # Feature projection
        self.feature_projection = FeatureProjection(
            self.cnn_backbone.feature_dim, d_model
        )
        
        # Transformer encoder
        self.transformer = TransformerEncoder(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers
        )
        
        # Detection head
        self.detection_head = DetectionHead(d_model, num_classes, num_queries)
        
    def forward(self, x):
        """
        Args:
            x: [B, 3, H, W] - Input images
        Returns:
            class_logits: [B, num_queries, num_classes+1]
            bbox_coords: [B, num_queries, 4]
        """
        # Extract features with CNN backbone
        cnn_features = self.cnn_backbone(x)  # [B, C, H, W]
        
        # Project features to transformer dimension
        projected_features, H, W = self.feature_projection(cnn_features)  # [B, H*W, d_model]
        
        # Apply transformer encoder
        transformer_features = self.transformer(projected_features)  # [B, H*W, d_model]
        
        # Generate detections
        class_logits, bbox_coords = self.detection_head(transformer_features)
        
        return {
            'class_logits': class_logits,
            'bbox_coords': bbox_coords,
            'feature_size': (H, W)
        }


def create_model(num_classes=20, backbone='resnet50', **kwargs):
    """Create Hybrid CNN-Transformer model"""
    return HybridCNNTransformer(
        num_classes=num_classes,
        backbone=backbone,
        **kwargs
    )


if __name__ == "__main__":
    # Test model
    model = create_model(num_classes=20, backbone='resnet50')
    
    # Test forward pass
    x = torch.randn(2, 3, 512, 512)
    outputs = model(x)
    
    print(f"Model created successfully!")
    print(f"Class logits shape: {outputs['class_logits'].shape}")
    print(f"Bbox coords shape: {outputs['bbox_coords'].shape}")
    print(f"Feature size: {outputs['feature_size']}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
