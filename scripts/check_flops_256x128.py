import torch
import torchvision.models as models
import timm
from thop import profile

# Check device
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# Input shape: (Batch_size=1, Channels=3, Height=256, Width=128)
input_tensor = torch.randn(1, 3, 256, 128).to(device)

def measure_flops(name, model):
    try:
        model = model.to(device).eval()
        macs, params = profile(model, inputs=(input_tensor, ), verbose=False)
        gflops = macs / 1e9
        params_m = params / 1e6
        print(f"| {name:<25} | {params_m:>10.2f}M | {gflops:>10.2f} |")
    except Exception as e:
        print(f"| {name:<25} | Error: {e} |")

def measure_flops_timm(name, model_id):
    try:
        model = timm.create_model(model_id, img_size=(256, 128), pretrained=False)
        model = model.to(device).eval()
        macs, params = profile(model, inputs=(input_tensor, ), verbose=False)
        gflops = macs / 1e9
        params_m = params / 1e6
        print(f"| {name:<25} | {params_m:>10.2f}M | {gflops:>10.2f} |")
    except Exception as e:
        print(f"| {name:<25} | Error: {e} |")

print("\nPROFILING PARAMS & GFLOPs FOR STANDARD MODELS (INPUT 256x128)...")
print("-" * 60)
print(f"| {'Model':<25} | {'Params (M)':<10} | {'GFLOPs':<10} |")
print(f"|{'-'*27}|{'-'*12}|{'-'*12}|")

# 1. ResNet50 (Standard CNN Backbone)
measure_flops("ResNet50", models.resnet50())

# 2. Swin & Vision Transformers (Standard Transformer Backbones)
measure_flops_timm("Swin-S", "swin_small_patch4_window7_224")
measure_flops_timm("Swin-L", "swin_large_patch4_window7_224")
measure_flops_timm("ViT-B/16", "vit_base_patch16_224")
measure_flops_timm("ViT-L/14", "vit_large_patch14_224")
print("-" * 60)
