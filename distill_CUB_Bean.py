import time
import copy
import math
import os

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import StepLR, OneCycleLR
from sklearn.metrics import (accuracy_score, f1_score, recall_score)

from data_loader import cutmix
from cub_200_2011_loader import *

from progressive_model import *
from conv_cbam_mixer import *
from model_trainer import *

#from convmixer_2m import *
#from efficientnet_b0 import *
#from efficientnet_b0_2m import *
#from mobilenet_v2 import *
#from shufflenet_v2 import *
#from ghostnet import *
#from tinynet_a5 import *
#from conv_cbam_mixer import *
#from mobileone_s1 import *
#from fbnet import *
#from convnext import *
#from convnext_v2 import *
#from mobilevit import *
#from starnet import *
from torchvision.models import efficientnet_b0
from bean import *

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset="CUB"

patch_size = 2 
kernel_size = 5
num_classes = 200 

hidden_dim = 512  # Size of hidden layers
num_layers = 8     # Number of layers
batch_size = 32

epochs = 100
warmup_epochs = 5
lr_max=0.001
lr_min=0.00001
dropout=0.1

#This model has no cut_mix    
class SelfDistill_CUB_Wrapper(nn.Module):

    def __init__(
        self,
        model_branch1,
        model_branch2,
        criterion,
        lr_min=1e-5,
        lr_max=1e-3,
        weight_decay=0.001,
        temp=2.0,
        warmup_epochs=10,
    ):
        super().__init__()

        self.branch1 = model_branch1
        self.branch2 = model_branch2

        self.teacher = self.branch1

        self.criterion = criterion

        self.lr_min = lr_min
        self.lr_max = lr_max
        self.weight_decay = weight_decay
        self.temp = temp
        self.warmup_epochs = warmup_epochs

        self.device = next(self.parameters()).device

        self.optimizer = AdamW(
            self.parameters(),
            lr=lr_min,
            weight_decay=weight_decay,
        )

    # ================================================================
    # Forward
    # ================================================================
    def forward(self, x):
        return self.branch1(x)

    # ================================================================
    # Self-distillation loss
    # ================================================================
    def distillation_loss(self, x, y):

        # Complete BEAN outputs
        outputs1 = self.branch1(x)
        outputs2 = self.branch2(x)

        # BEAN classification logits
        logits1 = outputs1["logits"]
        logits2 = outputs2["logits"]

        # Complete BEAN loss
        loss1 = self.criterion(outputs1, y)
        loss2 = self.criterion(outputs2, y)

        # ------------------------------------------------------------
        # Select the better branch as teacher
        # ------------------------------------------------------------
        if loss1.item() < loss2.item():

            teacher_outputs = outputs1
            student_outputs = outputs2

            teacher_logits = logits1
            student_logits = logits2

            teacher_loss = loss1
            student_loss = loss2

            self.teacher = self.branch1

        else:

            teacher_outputs = outputs2
            student_outputs = outputs1

            teacher_logits = logits2
            student_logits = logits1

            teacher_loss = loss2
            student_loss = loss1

            self.teacher = self.branch2

        # ------------------------------------------------------------
        # Distillation
        # ------------------------------------------------------------
        distill_loss = F.kl_div(
            F.log_softmax(
                student_logits / self.temp,
                dim=1
            ),
            F.softmax(
                teacher_logits / self.temp,
                dim=1
            ),
            reduction="batchmean"
        ) * (self.temp ** 2)

        # ------------------------------------------------------------
        # Final loss
        # ------------------------------------------------------------
        total_loss = (
            0.5 * (student_loss + teacher_loss)
            + distill_loss
        )

        return (
            total_loss,
            teacher_logits,
            student_loss,
            teacher_loss,
            distill_loss,
        )

    # ================================================================
    # Train
    # ================================================================
    def train_one_epoch(self, train_loader, epoch, epochs):

        self.train()

        self.branch1.train()
        self.branch2.train()

        running_loss = 0.0
        running_student_loss = 0.0
        running_teacher_loss = 0.0
        running_distill_loss = 0.0

        total = 0
        correct = 0

        for x, y in train_loader:

            x = x.to(self.device)
            y = y.to(self.device)

            self.optimizer.zero_grad()

            (
                loss,
                teacher_logits,
                student_loss,
                teacher_loss,
                distill_loss,
            ) = self.distillation_loss(x, y)

            loss.backward()

            self.optimizer.step()

            # --------------------------------------------------------
            # Learning rate
            # --------------------------------------------------------
            lr = get_up_cos_lr(
                epochs=epochs,
                current_epoch=epoch,
                lr_min=self.lr_min,
                lr_max=self.lr_max,
                warmup_epochs=self.warmup_epochs,
            )

            for param_group in self.optimizer.param_groups:
                param_group["lr"] = lr

            # --------------------------------------------------------
            # Statistics
            # --------------------------------------------------------
            batch_size = y.size(0)

            running_loss += loss.item() * batch_size
            running_student_loss += student_loss.item() * batch_size
            running_teacher_loss += teacher_loss.item() * batch_size
            running_distill_loss += distill_loss.item() * batch_size

            # Teacher prediction
            pred = teacher_logits.argmax(dim=1)

            correct += (pred == y).sum().item()
            total += batch_size

        train_loss = running_loss / total
        train_acc = 100.0 * correct / total

        student_loss_avg = running_student_loss / total
        teacher_loss_avg = running_teacher_loss / total
        distill_loss_avg = running_distill_loss / total

        return (
            train_loss,
            train_acc,
            student_loss_avg,
            teacher_loss_avg,
            distill_loss_avg,
            lr,
        )

    # ================================================================
    # Evaluate
    # ================================================================
    @torch.no_grad()
    def evaluate(self, loader):

        self.eval()

        self.branch1.eval()
        self.branch2.eval()

        correct = 0
        total = 0
        loss_sum = 0.0

        all_preds = []
        all_labels = []
    
        with torch.no_grad():    
            for x, y in loader:    
                x = x.to(self.device)
                y = y.to(self.device)
    
                # Evaluate branch 1
                out1 = self.branch1(x)
    
                # Evaluate branch 2
                out2 = self.branch2(x)
    
                logits1 = out1["logits"]
                logits2 = out2["logits"]
    
                loss1 = self.criterion(out1, y)
                loss2 = self.criterion(out2, y)
    
                # Use the better branch for prediction
                if loss1.item() < loss2.item():
                    logits = logits1
                    loss = loss1
                else:
                    logits = logits2
                    loss = loss2
    
                pred = logits.argmax(dim=1)
    
                correct += (pred == y).sum().item()
                total += y.size(0)    
                loss_sum += loss.item() * y.size(0)
    
                # Save predictions and labels
                all_preds.extend(pred.cpu().numpy() )
                all_labels.extend(y.cpu().numpy())
    
        accuracy = accuracy_score( all_labels, all_preds)
        macro_f1 = f1_score(all_labels, all_preds, average="macro")
        macro_acc = recall_score(all_labels, all_preds, average="macro", zero_division=0, )
        
        return (
            loss_sum / total,
            100.0 * accuracy,
            100.0 * macro_f1,
            100.0 * macro_acc,
        )
    # ================================================================
    # Complete training
    # ================================================================
    def fit(self, train_loader, test_loader,  epochs=100, best_acc=0.0, ):
        for epoch in range(epochs):
            (train_loss, train_acc, student_loss, teacher_loss, distill_loss, lr,) = self.train_one_epoch(train_loader, epoch, epochs,)

            val_loss, val_acc, f1, macro = self.evaluate(test_loader)

            print(
                f"Epoch {epoch + 1:03d} | "
                f"LR {lr:.6f} | "
                f"Train Loss {train_loss:.4f} | "
                f"Train Acc {train_acc:.2f}% | "
                f"Val Loss {val_loss:.4f} | "
                f"Val Acc {val_acc:.2f}% | "
                f"F1/Macro {f1:.2f} | {macro:.2f}% "
            )

            if val_acc > best_acc:
                best_acc = val_acc

        # ------------------------------------------------------------
        # Final evaluation
        # ------------------------------------------------------------
        test_loss, test_acc, f1, macro = self.evaluate(test_loader)

        print("=" * 60)
        print(f"Best Validation Accuracy : {best_acc:.2f}%")
        print(f"Test Loss                : {test_loss:.4f}")
        print(f"Test Accuracy            : {test_acc:.2f}% | {f1:.2f}% | {macro:.2f}%")
        print("=" * 60)

        return best_acc, test_acc

    # ================================================================
    # Optional layer control
    # ================================================================
    def set_trainable_layers_params(self, curr_layer_index=None):
        self.branch1.set_trainable_layers_params(curr_layer_index)
        self.branch2.set_trainable_layers_params(curr_layer_index)
    
############################### TRAINING #############################
def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    batch_size = 32
    epochs = 100
    
    in_channels = 400
    latent_dim = 800
    num_classes = 200

    train_loader, test_loader = get_dataloaders(data_root="data/CUB_200_2011/CUB_200_2011", batch_size=batch_size )

    model_1 = BEAN(in_channels=in_channels, latent_dim=latent_dim, num_classes=num_classes, dropout=0.0).to(device)
    model_2 = BEAN(in_channels=in_channels, latent_dim=latent_dim, num_classes=num_classes, dropout=0.0).to(device)

    criterion = BEANLoss(beta=0.01, gamma=0.1, delta=0.1)

    model = SelfDistill_CUB_Wrapper(
        model_1,
        model_2,
        criterion=criterion,
        lr_min=1e-5,
        lr_max=1e-3,
        weight_decay=0.001,
        temp=2.0,
        warmup_epochs=10,
    ).to(device)

    count_params_and_shapes(model_1, input_size=(1, 3, 448, 448))

    model.fit(train_loader, test_loader, epochs=epochs)

##########################################
if __name__ == "__main__":
    main()
    
