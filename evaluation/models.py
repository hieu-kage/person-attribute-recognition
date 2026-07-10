import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
from torchvision.models import ShuffleNet_V2_X1_0_Weights
import timm
class Baseline_MobileNetV3(nn.Module):
    def __init__(self, num_classes=26):
        super(Baseline_MobileNetV3, self).__init__()
        self.model = models.mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
        in_features = self.model.classifier[3].in_features
        self.model.classifier[3] = nn.Linear(in_features, num_classes)
    def forward(self, x):
        return self.model(x)
class Baseline_ShuffleNetV2(nn.Module):
    def __init__(self, num_classes=26):
        super(Baseline_ShuffleNetV2, self).__init__()
        self.model = models.shufflenet_v2_x1_0(weights=ShuffleNet_V2_X1_0_Weights.DEFAULT)
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)
    def forward(self, x):
        return self.model(x)
class Baseline_GhostNet(nn.Module):
    def __init__(self, num_classes=26):
        super(Baseline_GhostNet, self).__init__()
        self.model = timm.create_model('ghostnet_100', pretrained=True, num_classes=num_classes)
    def forward(self, x):
        return self.model(x)
class Baseline_GhostNetV2(nn.Module):
    def __init__(self, num_classes=26):
        super(Baseline_GhostNetV2, self).__init__()
        self.model = timm.create_model('ghostnetv2_100', pretrained=True, num_classes=num_classes)
    def forward(self, x):
        return self.model(x)
class Baseline_EfficientNetLite0(nn.Module):
    def __init__(self, num_classes=26):
        super(Baseline_EfficientNetLite0, self).__init__()
        self.model = timm.create_model('efficientnet_lite0', pretrained=True, num_classes=num_classes)
    def forward(self, x):
        return self.model(x)
class Baseline_ResNet50(nn.Module):
    def __init__(self, num_classes=26):
        super(Baseline_ResNet50, self).__init__()
        self.model = timm.create_model('resnet50', pretrained=True, num_classes=num_classes)
    def forward(self, x):
        return self.model(x)
class Baseline_SwinTiny(nn.Module):
    def __init__(self, num_classes=26):
        super(Baseline_SwinTiny, self).__init__()
        self.model = timm.create_model('swin_tiny_patch4_window7_224', pretrained=True, num_classes=num_classes)
    def forward(self, x):
        return self.model(x)
class MultiBranchPAR_MobileNetV3(nn.Module):
    def __init__(self, branch_sizes=[4, 3, 2, 4, 13]):
        super(MultiBranchPAR_MobileNetV3, self).__init__()
        full_model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
        self.features = full_model.features
        self.pool = full_model.avgpool
        self.pre_classifier = nn.Sequential(
            full_model.classifier[0], 
            full_model.classifier[1], 
            full_model.classifier[2]  
        )
        in_features = full_model.classifier[3].in_features
        self.branches = nn.ModuleList([
            nn.Linear(in_features, size) for size in branch_sizes
        ])
    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.pre_classifier(x)
        branch_outputs = [branch(x) for branch in self.branches]
        return torch.cat(branch_outputs, dim=1)
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1   = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2   = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        out = self.conv1(x_cat)
        return self.sigmoid(out)
class CBAMBlock(nn.Module):
    def __init__(self, channels, ratio=16, kernel_size=7):
        super(CBAMBlock, self).__init__()
        self.ca = ChannelAttention(channels, ratio)
        self.sa = SpatialAttention(kernel_size)
    def forward(self, x):
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x
class PartAwareMobileNetV3(nn.Module):
    def __init__(self, num_classes=26, dropout_rate=0.2):
        super().__init__()
        backbone = models.mobilenet_v3_small(
            weights=MobileNet_V3_Small_Weights.DEFAULT
        )
        self.features = backbone.features
        out_channels = 576  
        self.cbam = CBAMBlock(channels=out_channels, ratio=16, kernel_size=7)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.part_pool = nn.AdaptiveAvgPool2d(1)
        self.bottleneck = nn.Sequential(
            nn.Linear(out_channels * 4, out_channels),
            nn.Hardswish(),
            nn.Dropout(p=dropout_rate)
        )
        self.classifier = nn.Linear(out_channels, num_classes)
    def forward(self, x):
        x = self.features(x)   
        x = self.cbam(x)       
        v_global = self.global_pool(x).flatten(1) 
        H = x.size(2)
        h_step = H // 3
        x_upper = x[:, :, 0:h_step, :]
        x_middle = x[:, :, h_step:2*h_step, :]
        x_lower = x[:, :, 2*h_step:, :]
        v_upper = self.part_pool(x_upper).flatten(1)   
        v_middle = self.part_pool(x_middle).flatten(1) 
        v_lower = self.part_pool(x_lower).flatten(1)   
        v_concat = torch.cat([v_global, v_upper, v_middle, v_lower], dim=1) 
        v_fusion = self.bottleneck(v_concat) 
        out = self.classifier(v_fusion) 
        return out
class ALM_Inception_Wrapper(nn.Module):
    def __init__(self, checkpoint_path, num_classes=26):
        super(ALM_Inception_Wrapper, self).__init__()
        import sys
        import os
        alm_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'ALM-pedestrian-attribute'))
        if alm_path not in sys.path:
            sys.path.insert(0, alm_path)
        from model.inception_iccv import inception_iccv
        self.model = inception_iccv(pretrained=False, num_classes=num_classes)
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        state_dict = checkpoint['state_dict']
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('module.'):
                new_state_dict[k[7:]] = v
            else:
                new_state_dict[k] = v
        self.model.load_state_dict(new_state_dict)
    def forward(self, x):
        outputs = self.model(x)
        if isinstance(outputs, (list, tuple)):
            out = torch.max(torch.max(torch.max(outputs[0], outputs[1]), outputs[2]), outputs[3])
            return out
        return outputs