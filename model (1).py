import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class ResNetFeatureExtractor(nn.Module):
    """
    Feature Extractor using ResNet-18 (up to Layer 3).
    Input: (B, 3, 300, 300)
    Output: (B, 728, 10, 10)
    """
    def __init__(self, out_channels=728):
        super().__init__()
        import torchvision.models as models
        resnet = models.resnet18(pretrained=True)
        self.backbone = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
            resnet.layer1,  # Output: 75x75, 64 channels
            resnet.layer2,  # Output: 38x38, 128 channels
            resnet.layer3   # Output: 19x19, 256 channels
        )
        self.pool = nn.AdaptiveAvgPool2d((10, 10))
        self.projection = nn.Conv2d(256, out_channels, kernel_size=1)

    def forward(self, x):
        feats = self.backbone(x)
        feats = self.pool(feats)
        out = self.projection(feats)
        return out


class DecomposedSpatialTemporalAttention(nn.Module):
    """
    Decomposed Spatial-Temporal Attention with Self-Subtract mechanism.
    Reduces computational complexity and enables separate interpretability.
    """
    def __init__(self, dim=728, num_heads=8):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        
        # Projections for Temporal attention
        self.q_proj_temp = nn.Linear(dim, dim)
        self.k_proj_temp = nn.Linear(dim, dim)
        self.v_proj_temp = nn.Linear(dim, dim)
        self.out_proj_temp = nn.Linear(dim, dim)
        
        # Projections for Spatial attention
        self.q_proj_spat = nn.Linear(dim, dim)
        self.k_proj_spat = nn.Linear(dim, dim)
        self.v_proj_spat = nn.Linear(dim, dim)
        self.out_proj_spat = nn.Linear(dim, dim)

        self.saved_attn_temp = None
        self.saved_attn_spat = None

    def self_subtract(self, I):
        """
        Self-Subtract Mechanism (Equation 3):
        I' = concat((I[0:2], I[2:] - I[1:-1]), dim=1) along temporal dimension.
        """
        B, T_plus_1, HW_plus_1, C = I.shape
        I_0_2 = I[:, 0:2, :, :]
        I_diff = I[:, 2:, :, :] - I[:, 1:-1, :, :]
        I_prime = torch.cat([I_0_2, I_diff], dim=1)
        return I_prime

    def temporal_attention(self, I):
        B, T_dim, HW_dim, C = I.shape
        I_prime = self.self_subtract(I)
        
        q = self.q_proj_temp(I_prime).view(B, T_dim, HW_dim, self.num_heads, self.head_dim).permute(0, 2, 3, 1, 4)
        k = self.k_proj_temp(I_prime).view(B, T_dim, HW_dim, self.num_heads, self.head_dim).permute(0, 2, 3, 1, 4)
        v = self.v_proj_temp(I).view(B, T_dim, HW_dim, self.num_heads, self.head_dim).permute(0, 2, 3, 1, 4)
        
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_probs = F.softmax(scores, dim=-1)
        self.saved_attn_temp = attn_probs
        
        out = torch.matmul(attn_probs, v).permute(0, 3, 1, 2, 4).contiguous().view(B, T_dim, HW_dim, C)
        return self.out_proj_temp(out)

    def spatial_attention(self, I):
        B, T_dim, HW_dim, C = I.shape
        q = self.q_proj_spat(I).view(B, T_dim, HW_dim, self.num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        k = self.k_proj_spat(I).view(B, T_dim, HW_dim, self.num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        v = self.v_proj_spat(I).view(B, T_dim, HW_dim, self.num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_probs = F.softmax(scores, dim=-1)
        self.saved_attn_spat = attn_probs
        
        out = torch.matmul(attn_probs, v).permute(0, 1, 3, 2, 4).contiguous().view(B, T_dim, HW_dim, C)
        return self.out_proj_spat(out)

    def forward(self, x):
        out_temp = self.temporal_attention(x)
        return out_temp, self.spatial_attention(out_temp)


class ISTVTBlock(nn.Module):
    def __init__(self, dim=728, num_heads=8, mlp_hidden_dim=2048, dropout=0.1):
        super().__init__()
        self.attn = DecomposedSpatialTemporalAttention(dim, num_heads)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        x = x + self.attn.temporal_attention(self.norm1(x))
        x = x + self.attn.spatial_attention(self.norm2(x))
        x = x + self.ffn(self.norm3(x))
        return x


class ISTVT(nn.Module):
    def __init__(self, num_blocks=4, dim=728, num_heads=8, sequence_length=6, patch_size=10):
        super().__init__()
        self.sequence_length = sequence_length
        self.num_patches = patch_size * patch_size
        self.dim = dim
        
        self.feature_extractor = ResNetFeatureExtractor(out_channels=dim)
        self.spatial_cls_token = nn.Parameter(torch.zeros(1, sequence_length, 1, dim))   # T_s
        self.temporal_cls_token = nn.Parameter(torch.zeros(1, 1, self.num_patches + 1, dim)) # T_t
        self.pos_embedding = nn.Parameter(torch.zeros(1, sequence_length + 1, self.num_patches + 1, dim))
        
        self.blocks = nn.ModuleList([ISTVTBlock(dim, num_heads) for _ in range(num_blocks)])
        self.norm = nn.LayerNorm(dim)
        
        self.mlp_head = nn.Sequential(
            nn.Linear(dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 1)
        )
        self.initialize_weights()

    def initialize_weights(self):
        nn.init.normal_(self.spatial_cls_token, std=0.02)
        nn.init.normal_(self.temporal_cls_token, std=0.02)
        nn.init.normal_(self.pos_embedding, std=0.02)

    def forward(self, x):
        B, T, C_img, H_img, W_img = x.shape
        x_flat = x.view(B * T, C_img, H_img, W_img)
        feats = self.feature_extractor(x_flat)
        feats = feats.view(B, T, self.dim, self.num_patches).permute(0, 1, 3, 2)
        
        spatial_cls = self.spatial_cls_token.expand(B, -1, -1, -1)
        tokens = torch.cat([spatial_cls, feats], dim=2)
        
        temporal_cls = self.temporal_cls_token.expand(B, -1, tokens.shape[2], -1)
        tokens = torch.cat([temporal_cls, tokens], dim=1) + self.pos_embedding
        
        for block in self.blocks:
            tokens = block(tokens)
            
        tokens = self.norm(tokens)
        cls_token_out = tokens[:, 0, 0, :]
        logits = self.mlp_head(cls_token_out)
        return logits