import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import torch.nn as nn
import os
import math

from fvcore.nn import FlopCountAnalysis, parameter_count
from torchinfo import summary


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_up_down_lr(epochs, current_epoch, lr_min, lr_max):
    half_cycle = epochs // 2
    if current_epoch <= half_cycle:
        # increasing phase
        lr = lr_min + (lr_max - lr_min) * (current_epoch / half_cycle)
    else:
        # decreasing phase
        lr = lr_max - (lr_max - lr_min) * ((current_epoch - half_cycle) / (epochs - half_cycle))
    return lr


def get_up_cos_lr(epochs, current_epoch, lr_min, lr_max, warmup_epochs):
    if current_epoch < warmup_epochs:
        return lr_max * (current_epoch + 1) / warmup_epochs

    cosine_epochs = epochs - warmup_epochs
    progress = (current_epoch - warmup_epochs) / max(1, cosine_epochs - 1)
    cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))

    return lr_min + (lr_max - lr_min) * cosine_decay

def load_model_wts(model, dataset):
    weights_path = f"progressive_{dataset}_weights.pth"
    if os.path.exists(weights_path):        
        model.load_state_dict(torch.load(weights_path))
        
def count_params(model):
    print("Trainable parameters by layer:")   
    total_trainable = 0
    total =0
    for name, param in model.named_parameters():
        total += param.numel()
        if param.requires_grad:
            count = param.numel()
            total_trainable += param.numel()
            print(name, count)
    print(f"\Trainable/Total parameters: {total_trainable}, {total}")
    

def plot_last_3_channels(stacked, cmap='viridis'):
    """
    Plots the [H, W] planes of the last 3 channels from a stacked tensor.

    Args:
        stacked (Tensor): Input tensor of shape [L*B, C, H, W].
    """
    sample = stacked[0]  # [C, H, W]
    C = sample.shape[0]

    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    axes = axes.flatten()  # Flatten 2D array [2,5] -> [10]

    for ch in range(10):
        ax = axes[ch]
        img = sample[ch].cpu().detach().numpy()
        ax.imshow(img, cmap=cmap)
        ax.set_title(f'Channel {ch}')
        ax.axis('off')

    plt.tight_layout()
    plt.show()
    
    
def cutmix(x, y, alpha=0.5):
    """
    Perform CutMix augmentation on a batch of images.
    :param x: The input batch of images (tensor)
    :param y: The labels corresponding to the batch (tensor)
    :param alpha: The hyperparameter for the Beta distribution to sample the cut region size
    :return: Mixed images and mixed labels, and lambda
    """
    if alpha > 0:
        lam = torch.distributions.Beta(alpha, alpha).sample().item()
    else:
        lam = 1.0
    
    batch_size = x.size(0)
    index = torch.randperm(batch_size).cuda()  # Random permutation of indices

    # Get the cut region
    W = x.size(2)
    H = x.size(3)
    cut_rat = torch.sqrt(torch.tensor(1. - lam)).item()  # Calculate cut ratio
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    cx = torch.randint(0, W, (1,)).item()
    cy = torch.randint(0, H, (1,)).item()

    # Calculate the corners of the patch
    bbx1 = max(cx - cut_w // 2, 0)
    bby1 = max(cy - cut_h // 2, 0)
    bbx2 = min(cx + cut_w // 2, W)
    bby2 = min(cy + cut_h // 2, H)

    # CutMix
    x_cutmix = x.clone()
    x_cutmix[:, :, bby1:bby2, bbx1:bbx2] = x[index, :, bby1:bby2, bbx1:bbx2]

    # Mix labels
    targets_a = y.clone()
    targets_b = y[index]
    return x_cutmix, targets_a, targets_b, lam

def get_output_shapes(output):
    if torch.is_tensor(output):
        return tuple(output.shape)

    elif isinstance(output, dict):
        return {
            k: get_output_shapes(v)
            for k, v in output.items()
        }

    elif isinstance(output, (list, tuple)):
        # A shape represented as [1, 512, 14, 14]
        if all(isinstance(v, int) for v in output):
            return tuple(output)

        return [
            get_output_shapes(v)
            for v in output
        ]

    else:
        return type(output).__name__
    
def count_params_and_shapes(model, input_size=(1, 3, 448, 448)):

    device = next(model.parameters()).device
    dummy_input = torch.randn(*input_size).to(device)

    summary(model, input_data=(dummy_input), col_names=(
            "input_size",
            "output_size",
            "num_params",
            "trainable",
        ),
        depth=3,
    )
    
def detailed_params_and_shapes(model, input_size=(1, 3, 448, 448)):

    device = next(model.parameters()).device
    dummy_input = torch.randn(*input_size).to(device)

    summary(model, input_data=(dummy_input), col_names=(
            "input_size",
            "output_size",
            "num_params",
            "trainable",
        ),
        depth=3,
    )
    # ------------------------------------------------------------
    # Wrapper for models that return tuples/lists
    # ------------------------------------------------------------
    class FLOPWrapper(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, x):
            y = self.model(x)

            if isinstance(y, (tuple, list)):
                return y[0]

            return y

    hooks = []
    total_params = 0
    total_trainable = 0

    seen_params = set()
    layer_infos = []

    module_to_name = {m: n for n, m in model.named_modules()}

    # ------------------------------------------------------------
    # Hook
    # ------------------------------------------------------------
    def hook_fn(module, input, output):

        # Skip container modules
        if isinstance(module, (nn.Sequential, nn.ModuleList, nn.ModuleDict)):
            return

        name = module.__class__.__name__
        full_path = module_to_name.get(module, "")
        block = ".".join(full_path.split(".")[:-1])

        input_shape = tuple(input[0].shape) if isinstance(input, (tuple, list)) else tuple(input.shape)

        if isinstance(output, torch.Tensor):
            output_shape = tuple(output.shape)
        elif isinstance(output, (tuple, list)):
            output_shape = str([tuple(o.shape) for o in output if isinstance(o, torch.Tensor)])
        else:
            output_shape = str(output)

        kernel_shapes = []
        num_params = 0
        trainable_params = 0

        for p in module.parameters(recurse=False):

            if id(p) in seen_params:
                continue

            seen_params.add(id(p))

            num_params += p.numel()

            if p.requires_grad:
                trainable_params += p.numel()

            if p.ndim == 4:
                kernel_shapes.append(
                    (p.shape[1], p.shape[0], p.shape[2], p.shape[3])
                )
            elif p.ndim >= 2:
                kernel_shapes.append(tuple(p.shape))

        nonlocal total_params, total_trainable
        total_params += num_params
        total_trainable += trainable_params

        layer_infos.append(
            (
                block,
                name,
                input_shape,
                output_shape,
                trainable_params,
                kernel_shapes,
            )
        )

    # ------------------------------------------------------------
    # Register hooks
    # ------------------------------------------------------------
    for module in model.modules():
        if not isinstance(module, (nn.Sequential, nn.ModuleList, nn.ModuleDict)):
            hooks.append(module.register_forward_hook(hook_fn))

    # ------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------
    model.eval()


    with torch.no_grad():
        model(dummy_input)

    # ------------------------------------------------------------
    # Remove hooks
    # ------------------------------------------------------------
    for h in hooks:
        h.remove()

    # ------------------------------------------------------------
    # FLOPs
    # ------------------------------------------------------------
    try:
        flop_model = FLOPWrapper(model).eval()

        flops = FlopCountAnalysis(flop_model, dummy_input)
        flops.unsupported_ops_warnings(False)
        flops.uncalled_modules_warnings(False)

        total_flops = flops.total()

    except Exception as e:
        print("\nFLOP computation failed:", e)
        total_flops = 0

    # ------------------------------------------------------------
    # Print layer information
    # ------------------------------------------------------------
    print("\nLayer-wise grouped shape and parameter analysis:")

    prev_block = None

    for idx, (block, name, in_shape, output, params, kernels) in enumerate(layer_infos):
        out_shape = get_output_shapes(output)

        if block != prev_block:
            print(f"\nBlock: {block or '[root]'}")
            print("-" * 130)
            prev_block = block

        k_str = ", ".join(str(k) for k in kernels) if kernels else "-"

        print(
            f"{idx+1:>3}. {name:<20} ({params:,})".ljust(40)
            + f"| In: {str(in_shape):<22}"
            + f" → Out: {str(out_shape):<22}"
            + f"| Kernels: {k_str}"
        )

    # ------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------
    print("\n" + "=" * 80)

    print(f"Total Parameters           : {total_params:,}")
    print(f"Trainable Parameters       : {total_trainable:,}")

    if total_flops > 0:
        gflops = total_flops / 1e9
        gmacs = gflops / 2

        print(f"Total MACs                : {gmacs:.3f} GMACs")
        print(f"Total FLOPs               : {gflops:.3f} GFLOPs")

    print("=" * 80)
    
    gpuTime = measure_gpu_latency_cuda_events(model)
    print("GPU Time/input=milliseconds (ms):", gpuTime)
    


def measure_gpu_latency_cuda_events(
    model,
    input_shape=(1, 3, 448, 448),
    warmup_runs=100,
    benchmark_runs=1000,
    device="cuda",
):
    model = model.to(device)
    model.eval()

    x = torch.randn(*input_shape, device=device)

    # Warmup
    with torch.no_grad():
        for _ in range(warmup_runs):
            model(x)

    torch.cuda.synchronize()

    # Reset memory tracking
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    timings = []
    memory_samples = []

    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)

    with torch.no_grad():
        for _ in range(benchmark_runs):

            starter.record()

            model(x)

            ender.record()

            torch.cuda.synchronize()

            # Latency (ms)
            timings.append(starter.elapsed_time(ender))

            # Memory after inference (bytes)
            memory_samples.append(
                torch.cuda.memory_allocated(device)
            )

    # Compute statistics
    avg_latency_ms = sum(timings) / len(timings)

    avg_memory_MB = (
        sum(memory_samples) / len(memory_samples)
    ) / (1024 ** 2)

    peak_memory_MB = (
        torch.cuda.max_memory_allocated(device)
    ) / (1024 ** 2)

    reserved_memory_MB = (
        torch.cuda.memory_reserved(device)
    ) / (1024 ** 2)

    return {
        "avg_latency_ms": avg_latency_ms,
        "avg_memory_MB": avg_memory_MB,
        "peak_memory_MB": peak_memory_MB,
        "reserved_memory_MB": reserved_memory_MB,
    }