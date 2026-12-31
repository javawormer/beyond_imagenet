import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchinfo import summary

from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from bean_vae import *
from selfdistill_model import * 
from data_loader import cutmix
from efficientmixer import *

#from ham10000_loader import *
#from stanford_dogs_loader import *
#from mit_indoor67_loader import *
#from cub_200_2011_loader import *
#from euro_sat_loader import *

"""
Euro-SAT - 10 earth features. 2 keep
MIT Indoor-67 — scene recognition. 7 keep
HAM10000 — medical classification with uncertainty. 2 keep
CUB-200-2011 — challenging fine-grained recognition. 8 keep
FGVC-Aircraft  6 keep
Food-101 — large-scale natural images.

Stanford Dogs — fine-grained object recognition. 9 drop

"""
# ============================================================
# Frozen MobileNetV3_Large Backbone: Given input X, return its filtered out feature vector h. 
# ============================================================
class MobileNetV2(nn.Module):
    def __init__(self):
        super().__init__()

        backbone = models.mobilenet_v2(
            weights=models.MobileNet_V2_Weights.IMAGENET1K_V1
        )

        layers = []
        self.out_channels = None

        with torch.no_grad():
            x = torch.zeros(1, 3, 448, 448)

            for layer in backbone.features:
                x = layer(x)
                layers.append(layer)

                if x.shape[-2:] == (14, 14):
                    self.out_channels = x.shape[1]
                    break

        self.features = nn.Sequential(*layers)

        # Freeze backbone
        for p in self.features.parameters():
            p.requires_grad = False

    def forward(self, x):
        for layer in self.features:
            x = layer(x)

        return x    
    
class MobileNetV3_Large(nn.Module):
    def __init__(self):
        super().__init__()

        backbone = models.mobilenet_v3_large(
            weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V1
        )

        layers = []
        self.out_channels = None

        with torch.no_grad():
            x = torch.zeros(1, 3, 448, 448)

            for layer in backbone.features:
                x = layer(x)
                layers.append(layer)

                if x.shape[-2:] == (14, 14):
                    self.out_channels = x.shape[1]
                    break

        self.features = nn.Sequential(*layers)

        # Freeze backbone
        for p in self.features.parameters():
            p.requires_grad = False

    def forward(self, x):
        for layer in self.features:
            x = layer(x)

        return x

   
# ============================================================
# Frozen EfficientNet-B0 Backbone: Given input X, return its filtered out feature vector h. 
# ============================================================
class EfficientNet_B0(nn.Module):
    def __init__(self):
        super().__init__()

        backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)

        # stop before final 1x1 conv
        self.features = nn.Sequential(
            *list(backbone.features.children())[:-1]
        )

        self.out_channels = backbone.features[-1][0].in_channels
        
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, x):
        return self.features(x) #[B, C, 14, 14]

    
class EfficientNet_B1(nn.Module):
    def __init__(self):
        super().__init__()

        backbone = models.efficientnet_b1(weights=models.EfficientNet_B1_Weights.IMAGENET1K_V1)

        # stop before final 1x1 conv
        self.features = nn.Sequential(
            *list(backbone.features.children())[:-1]
        )

        self.out_channels = backbone.features[-1][0].in_channels

        for p in self.parameters():
            p.requires_grad = False

    def forward(self, x):
        return self.features(x) #[B, C, 14, 14]

    
class PretrainedFilters(nn.Module):
    def __init__(self, projection_channels=320, dropout=0.0):
        super().__init__()

        self.b0 = EfficientNet_B0()
        self.b1 = EfficientNet_B1()
        self.m2 = MobileNetV3_Large()

        input_channels = self.b0.out_channels + self.b1.out_channels + self.m2.out_channels

        self.dropout = dropout
        if(dropout>0):
            self.do = nn.Dropout2d(p=dropout)

        self.projection = nn.Conv2d(
            input_channels,
            projection_channels,
            kernel_size=1
        )


    def forward(self, x):
        with torch.no_grad():
            f0 = self.b0(x)
            f1 = self.b1(x)
            f2 = self.m2(x)
    
        f = torch.cat([f0, f1, f2], dim=1)
        del f0, f1, f2
    
        if self.dropout > 0:
            f = self.do(f)
    
        return self.projection(f)
    
# ============================================================
# VAE: given the filtered feature vector h of input X, return its sample out of its Gaussian distribution.
# ============================================================
class ConvFeatureGaussian(nn.Module):
    def __init__(self, in_channels=320, latent_dim=256):
        super().__init__()
      
        self.encoder = ConvMixerStage(in_channels, latent_dim, patch_size=1, depth=1)
        self.mu_head = ConvMixerStage(latent_dim, latent_dim, patch_size=1, depth=1)
        self.logvar_head = ConvMixerStage(latent_dim, latent_dim, patch_size=1, depth=1)      
       
        self.pool = GeM() #It is much more powerful than Adaptive Pool

    def forward(self, x):
        h = self.encoder(x) #[B, D, H, W]
        mu = self.mu_head(h) #[B, D, H, W]
        logvar = self.logvar_head(h) #[B, D, H, W]
       
        mu = self.pool(mu).flatten(1) # a vector 
        logvar = self.pool(logvar).flatten(1) # a vector
        #logvar = logvar.mean(dim=(2, 3)) #2% lower

        return mu, logvar #[B, D]

class ConvFeatureEncoder(nn.Module):
    def __init__(self, in_channels=320, latent_dim=256):
        super().__init__()

        self.encoder = ConvMixerStage(
            in_channels, latent_dim,
            patch_size=1, depth=1
        )

        self.feature_head1 = ConvMixerStage(
            latent_dim, latent_dim,
            patch_size=1, depth=1
        )

        self.feature_head2 = ConvMixerStage(
            latent_dim, latent_dim,
            patch_size=1, depth=1
        )

        self.pool = GeM()

    def forward(self, x):
        h = self.encoder(x)
        
        h1 = self.feature_head1(h)
        h2 = self.feature_head2(h)

        z = self.pool(0.5*(h1+h2)).flatten(1)

        return z
    
# ============================================================
# BayesianEvidence: Instance mu/sigma vs class mu/sigma.
# ============================================================
class BayesianEvidence(nn.Module):
    def __init__(self, latent_dim=512, num_classes=200):
        super().__init__()

        self.num_classes = num_classes
        self.latent_dim = latent_dim

        # --------------------------------------------------------------
        # Learnable Gaussian prototype for every class
        # --------------------------------------------------------------
        self.class_mu = nn.Parameter(torch.randn(num_classes, latent_dim) * 0.02 )

        # Class log-variance log(1)=0
        self.class_logvar = nn.Parameter( torch.zeros(num_classes, latent_dim) )

        # --------------------------------------------------------------
        # Per-feature evidence weight
        # --------------------------------------------------------------
        #self.feature_weight = nn.Parameter( torch.ones(latent_dim) )
        self.feature_weight = nn.Parameter(torch.zeros(latent_dim))
        
        # Log-variance bounds
        self.min_logvar = math.log(0.05)
        self.max_logvar = math.log(10.0)

    def forward(self, mu, logvar):

        # ==============================================================
        # 1. Clamp sample and class log-variance IN LOG SPACE
        # ==============================================================
        logvar = logvar.clamp(
            min=self.min_logvar,
            max=self.max_logvar
        )

        class_logvar = self.class_logvar.clamp(
            min=self.min_logvar,
            max=self.max_logvar
        )

        # ==============================================================
        # 2. Expand for sample-class comparison
        # ==============================================================
        mu = mu.unsqueeze(1)                 # [B, 1, D]
        logvar = logvar.unsqueeze(1)         # [B, 1, D]

        class_mu = self.class_mu.unsqueeze(0)    # [1, C, D]
        class_logvar = class_logvar.unsqueeze(0) # [1, C, D]

        # ==============================================================
        # 3. Convert logvar -> variance ONLY for likelihood calculation
        # ==============================================================
        sample_var = logvar.exp()              # [B, 1, D]
        class_var = class_logvar.exp()           # [1, C, D]

        total_var = sample_var + class_var       # [B, C, D]

        # ==============================================================
        # 4. Feature weighting
        # ==============================================================
        feature_weight = F.softplus(self.feature_weight)/math.log(2.0)

        # ==============================================================
        # 5. Gaussian log likelihood
        # ==============================================================
        log_like = -0.5 * (
            ((mu - class_mu) ** 2) / total_var  + torch.log(total_var)
        )

        log_like = log_like * feature_weight

        # ==============================================================
        # 6. Aggregate feature evidence into class logits
        # ==============================================================
        logits = log_like.sum(dim=2)              # [B, Classes]

        return (
            logits,
            self.class_mu,
            class_var.squeeze(0)
        )
    
# ============================================================
# BEAN
# ============================================================
class BEAN_CE(nn.Module):
    def __init__(
        self,
        in_channels=320,
        latent_dim=640,
        dropout=0.1,
        num_classes=200
    ):
        super().__init__()

        self.backbone = PretrainedFilters(
            projection_channels=in_channels,
            dropout=dropout
        )

        self.encoder = ConvFeatureEncoder(
            in_channels=in_channels,
            latent_dim=latent_dim
        )

        self.c1 = nn.Linear(latent_dim, num_classes)
        self.c2 = nn.Linear(latent_dim, num_classes)

    def forward(self, x):
        h = self.backbone(x)
        z = self.encoder(h)
        
        logits = 0.5*(self.c1(z) + self.c2(z))

        return logits
    
class BEAN(nn.Module):
    def __init__(self, in_channels=256, latent_dim=512, dropout=0.1, num_classes=7):
        super().__init__()
        
        self.backbone = PretrainedFilters(projection_channels=in_channels, dropout=dropout)      
        self.encoder = ConvFeatureGaussian(in_channels=in_channels, latent_dim=latent_dim, )
        self.bayes = BayesianEvidence(latent_dim=latent_dim, num_classes=num_classes, ) #latent_dim is the gaussian vector length
        
    def forward(self, x):        
        h = self.backbone(x) #h is the filter features
        mu, logvar = self.encoder(h) # z is the sampled encode for x        
        logits, class_mu, class_var = self.bayes(mu, logvar, )

        return dict(      
            logits=logits,
            mu=mu,
            logvar=logvar,        
            class_mu=class_mu,
            class_var=class_var,
        )


