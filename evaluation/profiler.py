import time
import torch
import numpy as np

class HardwareProfiler:
    """
    Class chuyên tính toán thông số phần cứng/Edge AI
    """
    def __init__(self, device):
        self.device = device

    def profile(self, model, input_size=(1, 3, 256, 128)):
        dummy_input = torch.randn(input_size).to(self.device)
        model.eval()
        
        macs, params = 0, 0
        try:
            from thop import profile as thop_profile
            macs, params = thop_profile(model, inputs=(dummy_input,), verbose=False)
        except ImportError:
            print("[Warning] Hãy chạy 'pip install thop' để đo chính xác GFLOPs/MACs.")
            
        gflops = macs * 2 / 1e9
        macs_g = macs / 1e9
        
        param_size = sum(p.nelement() * p.element_size() for p in model.parameters())
        buffer_size = sum(b.nelement() * b.element_size() for b in model.buffers())
        model_size_mb = (param_size + buffer_size) / (1024 ** 2)

        latencies = []
        with torch.no_grad():
            for _ in range(10):
                _ = model(dummy_input)
            for _ in range(50):
                start = time.time()
                _ = model(dummy_input)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                latencies.append(time.time() - start)
        
        avg_latency_ms = np.mean(latencies) * 1000
        throughput_fps = 1000 / avg_latency_ms if avg_latency_ms > 0 else 0

        vram_mb = 0
        if torch.cuda.is_available():
            vram_mb = torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)

        return {
            'Parameters (M)': params / 1e6,
            'MACs (G)': macs_g,
            'GFLOPs': gflops,
            'Model Size (MB)': model_size_mb,
            'Latency (ms)': avg_latency_ms,
            'Throughput (FPS)': throughput_fps,
            'Peak VRAM (MB)': vram_mb
        }
