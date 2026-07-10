import sys
import os
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
import torch
from torch.utils.data import DataLoader
from evaluation.evaluator import PAREvaluator
from evaluation.reporter import ReportGenerator
import argparse
from evaluation.dataset_loaders import PA100KDataset, PETADataset
from evaluation.models import Baseline_MobileNetV3, Baseline_ShuffleNetV2, Baseline_GhostNet, Baseline_GhostNetV2, Baseline_EfficientNetLite0, MultiBranchPAR_MobileNetV3, PartAwareMobileNetV3, ALM_Inception_Wrapper, Baseline_ResNet50, Baseline_SwinTiny
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PAR Evaluation Pipeline")
    parser.add_argument('--dataset', type=str, default='pa100k', choices=['pa100k', 'peta'], help='Chọn tập dữ liệu để đánh giá')
    parser.add_argument('--model_arch', type=str, default='ghostnet', choices=['mobilenetv3', 'shufflenetv2', 'ghostnet', 'ghostnetv2', 'efficientnet_lite0', 'multibranch', 'partaware', 'alm', 'resnet50', 'swintiny'], help='Chọn cấu trúc mô hình để đánh giá')
    parser.add_argument('--weights', type=str, default='', help='Đường dẫn tới file weights của model (nếu có)')
    parser.add_argument('--gradcam_attr', type=str, default=None, help='Chỉ định index của thuộc tính để chạy Grad-CAM (ví dụ: 12 hoặc tên thuộc tính)')
    args = parser.parse_args()
    print("=" * 60)
    print(" KHỞI ĐỘNG PAR EVALUATION PIPELINE ".center(60, "="))
    print("=" * 60)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[*] Đang sử dụng thiết bị: {device.upper()}")
    print(f"[*] Tập dữ liệu được chọn: {args.dataset.upper()}")
    print(f"[*] Cấu trúc Model: {args.model_arch.upper()}")
    attributes = None
    if args.dataset == 'pa100k':
        dataset = PA100KDataset(root_dir='data/PA100K', split='test')
        num_classes = dataset.num_classes
        attributes = dataset.attributes
    elif args.dataset == 'peta':
        dataset = PETADataset(root_dir='data/PETA', split='test')
        num_classes = dataset.num_classes
        attributes = dataset.attributes
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False)
    if args.model_arch == 'mobilenetv3':
        model = Baseline_MobileNetV3(num_classes=num_classes)
    elif args.model_arch == 'multibranch':
        model = MultiBranchPAR_MobileNetV3(branch_sizes=[4, 3, 2, 4, 13])
    elif args.model_arch == 'shufflenetv2':
        model = Baseline_ShuffleNetV2(num_classes=num_classes)
    elif args.model_arch == 'ghostnet':
        model = Baseline_GhostNet(num_classes=num_classes)
    elif args.model_arch == 'ghostnetv2':
        model = Baseline_GhostNetV2(num_classes=num_classes)
    elif args.model_arch == 'efficientnet_lite0':
        model = Baseline_EfficientNetLite0(num_classes=num_classes)
    elif args.model_arch == 'resnet50':
        model = Baseline_ResNet50(num_classes=num_classes)
    elif args.model_arch == 'swintiny':
        model = Baseline_SwinTiny(num_classes=num_classes)
    elif args.model_arch == 'partaware':
        model = PartAwareMobileNetV3(num_classes=num_classes)
    elif args.model_arch == 'alm':
        default_alm_weights = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'ALM-pedestrian-attribute', 'pa100k_epoch_8.pth.tar'))
        weights_path = args.weights if args.weights else default_alm_weights
        print(f"[*] Khởi tạo ALM với weights: {weights_path}")
        model = ALM_Inception_Wrapper(checkpoint_path=weights_path, num_classes=num_classes)
    if args.weights and args.model_arch != 'alm':
        weights_path = args.weights
        if not os.path.exists(weights_path) and os.path.exists(os.path.join("models", weights_path)):
            weights_path = os.path.join("models", weights_path)
        print(f"[*] Cố gắng load weights từ: {weights_path}")
        try:
            model.load_state_dict(torch.load(weights_path, map_location=device))
            print("   [+] Load weights thành công!")
        except Exception as e:
            print(f"   [-] Không thể load weights: {e}")
            print(f"   [-] Tiếp tục sử dụng weights mặc định/random của {args.model_arch.upper()}.")
    model_name = args.model_arch if not args.weights else f"{args.model_arch}_{args.weights.replace('/', '_').replace('.pth', '')}"
    eval_dir = f'eval_reports/{args.dataset}/{model_name}'
    explain_dir = f'explainability_results/{args.dataset}/{model_name}'
    evaluator = PAREvaluator(model, dataloader, device=device, explain_dir=explain_dir)
    gradcam_target = None
    if args.gradcam_attr is not None:
        if args.gradcam_attr.isdigit():
            gradcam_target = int(args.gradcam_attr)
        elif attributes is not None and args.gradcam_attr in attributes:
            gradcam_target = attributes.index(args.gradcam_attr)
        else:
            print(f"   [!] Không tìm thấy thuộc tính '{args.gradcam_attr}', sẽ chạy chế độ tự chọn Max.")
    evaluator.run_scenario_1_baseline()
    ReportGenerator.generate(evaluator.results, attributes=attributes, output_dir=eval_dir, model_name=model_name)
    print("\n[+] ĐÃ HOÀN THÀNH TOÀN BỘ LUỒNG ĐÁNH GIÁ END-TO-END!")