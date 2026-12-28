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

# ============================================================
# BEAN LOSS
# ============================================================
class BEANLoss(nn.Module):
    def __init__(
        self,
        beta=0.01,
        gamma=0.1,
        delta=0.1,
        eta=0.01,
        ordinal_weight=0.0, #retina class distance
        class_weights=None, #HAM imbalanced classes

        label_smoothing=0.05,
        temperature=0.1,
        min_var=0.1,
        max_var=10.0,
    ):
        super().__init__()

        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        self.eta = eta
        self.ordinal_weight = ordinal_weight #for retina
        self.class_weights = class_weights

        self.label_smoothing = label_smoothing
        self.temperature = temperature

        self.min_var = min_var
        self.max_var = max_var

    # ================================================================
    # I. Cross entropy loss
    # ================================================================
    def ce_loss(self, logits, labels):
        # --------------------------------------------------------
        # 1. Classification loss
        # --------------------------------------------------------
        ce = F.cross_entropy(
            logits,
            labels,
            weight=self.class_weights,
            label_smoothing=self.label_smoothing
        )

        # --------------------------------------------------------
        # 2. Ordinal loss for Retina 
        # --------------------------------------------------------
        probs = F.softmax(logits, dim=1)
        classes = torch.arange(
            logits.size(1),
            device=logits.device,
            dtype=probs.dtype
        )

        expected_class = (probs * classes).sum(dim=1)
        ordinal = torch.abs(expected_class - labels.float()).mean()

        # --------------------------------------------------------
        # 3. Total
        # --------------------------------------------------------
        total = ce + self.ordinal_weight * ordinal

        return total

    # ================================================================
    # II. Gaussian negative log-likelihood: encourages a sample's distribution to be compatible with the Gaussian distribution of its labeled class.
    # ================================================================
    def latent_log_nll(self, mu, logvar, labels, class_mu, class_var):
        target_mu = class_mu[labels]
        target_var = class_var[labels]
    
        sample_var = logvar.exp().clamp(min=self.min_var, max=self.max_var)
        target_var = target_var.clamp(min=self.min_var, max=self.max_var)
    
        total_var = sample_var + target_var
    
        return 0.5 * (
            (mu - target_mu).pow(2) / total_var
            + total_var.log()
        ).mean()
    
    # ================================================================
    # III. Supervised contrastive loss: compares pairwise similarities: samples of the same class should be close, and samples of different classes should be separated.
    # ================================================================
    def supervised_contrastive_loss(self, z, labels):
        B = z.size(0)
    
        if B < 2:
            return z.sum() * 0.0
    
        # z should be L2-normalized before calling this function
        z = F.normalize(z, p=2, dim=1)
        logits = (z @ z.T) / self.temperature
    
        # Improve numerical stability
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    
        # Exclude self-comparisons
        self_mask = torch.eye(B, device=z.device, dtype=torch.bool)
        logits = logits.masked_fill(self_mask, float("-inf"))
    
        # Log probabilities over other samples only
        log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    
        # Positive pairs: different samples with the same label
        labels = labels.reshape(-1, 1)
        positive_mask = (labels == labels.T) & (~self_mask)
        positive_count = positive_mask.sum(dim=1)
    
        # Average log probability over positive pairs
        mean_log_prob_pos = (
            log_prob.masked_fill(~positive_mask, 0.0).sum(dim=1)
            / positive_count.clamp_min(1)
        )
    
        # Only anchors with at least one positive pair contribute
        valid = positive_count > 0
    
        if not valid.any():
            return z.sum() * 0.0
    
        return -mean_log_prob_pos[valid].mean()

    # ================================================================
    # IV. Prototype loss: Class centers should be away from each other
    # ================================================================
    def prototype_separation_loss(self, class_mu, margin=0.5):
        p = F.normalize(class_mu, dim=1)
    
        sim = p @ p.T
    
        mask = ~torch.eye(
            sim.size(0),
            device=sim.device,
            dtype=torch.bool
        )
    
        # Penalize only overly similar class prototypes
        return F.relu(sim[mask] - margin).pow(2).mean()

    # ================================================================
    # Complete BEAN loss
    # ================================================================
    def forward(self, outputs, labels):
        # ------------------------------------------------------------
        # 1. Classification loss
        # ------------------------------------------------------------
        ce = self.ce_loss(outputs["logits"], labels, )

        # ------------------------------------------------------------
        # 2. KL loss: each class should be similar to [0,1] Gaussian
        # ------------------------------------------------------------
        mu = outputs["mu"]
        logvar = outputs["logvar"]
        kl = -0.5 * torch.mean( 1 + logvar - mu.pow(2) - logvar.exp() )

        # ------------------------------------------------------------
        # 3. Latent prototype loss: sample μ should be close to its class prototype.
        # ------------------------------------------------------------
        latent_loss = self.latent_log_nll(mu, logvar, labels, outputs["class_mu"], outputs["class_var"])

        # ------------------------------------------------------------
        # 4. Supervised contrastive loss: samples of the same class should be close, and samples of different classes should be separated.
        # ------------------------------------------------------------
        contrast_loss = self.supervised_contrastive_loss(F.normalize(outputs["mu"], dim=1), labels)
        
        # ------------------------------------------------------------
        # 5. prototype_loss
        # ------------------------------------------------------------
        prototype_loss = self.prototype_separation_loss(outputs["class_mu"])

        # ------------------------------------------------------------
        # 5. Total BEAN loss
        # ------------------------------------------------------------
        total = ce + self.beta * kl  + self.gamma * latent_loss + self.delta * contrast_loss + self.eta * prototype_loss

        return total

# ============================================================
# TRAINING
# ============================================================
if __name__ == "__main__":

    @torch.no_grad()
    def evaluate(model, loader, device):
        model.eval()
        model.backbone.eval()
        
        correct = total = 0
        loss_sum = 0
    
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
    
            out = model(x)
            loss = F.cross_entropy(out["logits"], y)
    
            pred = out["logits"].argmax(1)
            correct += (pred == y).sum().item()
            
            total += y.size(0)
            loss_sum += loss.item() * y.size(0)
    
        return loss_sum / total, 100 * correct / total
    
    
    def train():
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
        batch_size = 64
        epochs = 100
        
        num_classes = 200
        lr_min=1e-5
        lr_max=1e-3
    
        #train_loader, val_loader, test_loader = create_ham10000_loaders(data_root="data/ham10000", batch_size=batch_size)
        #train_loader, test_loader = get_dataloaders(data_root="data/dogs/images/Images",  batch_size=batch_size, cache_dir="cache")
        #train_loader, test_loader = get_indoor67_dataloaders(data_root='data/MIT_Indoor_67', batch_size=batch_size)
        #train_loader, test_loader = get_cifar10_dataloaders(data_root='../cifar-10-data/', batch_size=batch_size)
        #train_loader, test_loader = get_cifar100_dataloaders(data_root='../cifar-100-data/', batch_size=batch_size)
        train_loader, test_loader = get_dataloaders(data_root="data/CUB_200_2011/CUB_200_2011",  batch_size=batch_size)
    
        model = BEAN(in_channels=320, latent_dim=640, num_classes=num_classes, ).to(device)
        count_params_and_shapes(model, input_size=(1, 3, 448, 448))
    
        optimizer = AdamW(model.parameters(), lr=lr_min, weight_decay=0.001, )
        criterion = BEANLoss(beta=0.01, gamma=0.1, delta=0.3)
    
        best_acc = 0.0
        for epoch in range(epochs):
            model.train()
    
            running_loss = 0.0
                   
            total = 0
            correct = 0     
    
            for x, y in train_loader:
                optimizer.zero_grad()
    
                x = x.to(device)
                y = y.to(device)               
                outputs = model(x)
                          
                loss = criterion(outputs, y)
                loss.backward()
                optimizer.step()
    
                lr = get_up_cos_lr(epochs=epochs, current_epoch=epoch, lr_min=lr_min, lr_max=lr_max, warmup_epochs=10, )   
                for param_group in optimizer.param_groups:
                    param_group["lr"] = lr
                
                running_loss += loss.item() * y.size(0)
                pred = outputs["logits"].argmax(1)
    
                correct += (pred == y).sum().item()
                total += y.size(0)
    
            #scheduler.step()
            train_loss = running_loss / total
            train_acc = 100 * correct / total
    
            num_batches = len(train_loader)
            val_loss, val_acc = evaluate(model, test_loader, device,)
            
            lr = optimizer.param_groups[0]["lr"]
            
    
            print(
                f"Epoch {epoch+1:03d} | "
                f"LR {lr:.6f} | "
                f"Train Loss {train_loss:.4f} ("
                f"Acc {train_acc:.2f}% | "
                f"Val Loss {val_loss:.4f} | "
                f"Val Acc {val_acc:.2f}%"
            )
    
            if val_acc > best_acc:
                best_acc = val_acc
                #torch.save(model.state_dict(),  "bean_best.pth", )
                #print("Saved new best model.")
    
        print("\nLoading best model...")
        """
        model.load_state_dict(
            torch.load(
                "bean_best.pth",
                map_location=device,
            )
        )
        """
    
        test_loss, test_acc = evaluate(model, test_loader, device,)
    
        print("=" * 60)
        print(f"Best Validation Accuracy : {best_acc:.2f}%")
        print(f"Test Loss               : {test_loss:.4f}")
        print(f"Test Accuracy           : {test_acc:.2f}%")
        print("=" * 60)


    train()
