import os
import torch
from evaluation.models import ALM_Inception_Wrapper

checkpoint_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'ALM-pedestrian-attribute', 'pa100k_epoch_8.pth.tar'))

print("Loading ALM Model...")
try:
    model = ALM_Inception_Wrapper(checkpoint_path=checkpoint_path, num_classes=26)
    model.eval()
    print("Model loaded successfully!")
    
    # Test with dummy input
    # Inception expects input sizes like (256, 128)
    dummy_input = torch.randn(2, 3, 256, 128)
    print("Running forward pass with dummy input (2, 3, 256, 128)...")
    
    with torch.no_grad():
        output = model(dummy_input)
        
    print(f"Forward pass successful! Output shape: {output.shape}")
except Exception as e:
    print(f"Error: {e}")
