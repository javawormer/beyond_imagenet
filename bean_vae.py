import torch
import torch.nn as nn
import torch.nn.functional as F
from torchinfo import summary

class GeM(nn.Module):
    def __init__(self, p=3.0, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        x = x.clamp(min=self.eps)
        x = x.pow(self.p)
        x = F.adaptive_avg_pool2d(x, 1)
        return x.pow(1. / self.p).flatten(1)

# ==========================================================
# CBAM
# ==========================================================

class Inline_Residual(nn.Module):
    def __init__(self):
        super().__init__()

        # Learnable mixing weights for:
        #   a * x1 + b * x2 + c * (x1 * x2)
        self.coeffs = nn.Parameter(torch.tensor([1.0, 1.0, 0.0]))

    def forward(self, x1, x2):
        # Constrain coeffs to be positive
        coeffs = torch.relu(self.coeffs)

        # Normalize so they sum to 1 (avoid blow-up)
        coeffs = coeffs / (coeffs.sum() + 1e-6)

        a, b, c = coeffs
        return a * x1 + b * x2 + c * (x1 * x2)
    
#for input X, get its CBAM output, and add up with flexible residual
#input and output are the same shape
# return res(x, cbam(x))
class CBAMAttention_channel_first(nn.Module):
    def __init__(self, channels, reduction=16, kernel_size=7):
        super(CBAMAttention_channel_first, self).__init__()

        # Channel Attention
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.channel_mlp = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, kernel_size=1, bias=False)
        )
        self.channel_sigmoid = nn.Sigmoid()

        # Spatial Attention
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.spatial_sigmoid = nn.Sigmoid()

        # Optional residual scaling weight
        self.inline_residual = Inline_Residual()

        self.bn = nn.BatchNorm2d(channels) 

    def forward(self, x):
        input_x = x  # <--- FIXED: store input for residual connection

        # --- Channel Attention shrink to a stick---
        avg_out = self.channel_mlp(self.avg_pool(x))
        max_out = self.channel_mlp(self.max_pool(x))
        channel_attention = self.channel_sigmoid((avg_out + max_out)/2.0)
        x = x * channel_attention

        # --- Spatial Attention shrink to a plane---
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_attention = self.spatial_sigmoid(self.spatial_conv(torch.cat([avg_out, max_out], dim=1)))
        
        x_cbam = x * spatial_attention

        # Residual output with learnable scaling
        resid = self.inline_residual(input_x, x_cbam)
        
        return self.bn(resid)
    
# ==========================================================
# Spatial Transformer Network
# ==========================================================

class SpatialTransformer(nn.Module):

    def __init__(self):
        super().__init__()

        # -----------------------------
        # Localization Network
        # -----------------------------
        self.localization = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d(1)
        )

        # -----------------------------
        # Predict affine parameters
        # -----------------------------
        self.fc_loc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 6)
        )

        # Initialize to identity transform
        nn.init.zeros_(self.fc_loc[-1].weight)

        self.fc_loc[-1].bias.data.copy_(
            torch.tensor([
                1, 0, 0,
                0, 1, 0
            ], dtype=torch.float)
        )

    def forward(self, x):

        theta = self.localization(x)
        theta = self.fc_loc(theta)
        theta = theta.view(-1, 2, 3)

        grid = F.affine_grid(
            theta,
            x.size(),
            align_corners=False
        )

        x = F.grid_sample(
            x,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False
        )

        return x
    
