import torch
import numpy as np
import cv2
from .profiler import HardwareProfiler
from .metrics import MetricCalculator
class PAREvaluator:
    def __init__(self, model, dataloader, device='cuda' if torch.cuda.is_available() else 'cpu', explain_dir='explainability_results'):
        self.model = model.to(device)
        self.dataloader = dataloader
        self.device = device
        self.profiler = HardwareProfiler(device)
        self.results = {}
        self.explain_dir = explain_dir
    def _get_predictions(self, dataloader=None, preprocess_fn=None):
        self.model.eval()
        dl = dataloader if dataloader else self.dataloader
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for imgs, labels in dl:
                if preprocess_fn:
                    imgs = preprocess_fn(imgs)
                imgs = imgs.to(self.device)
                outputs = self.model(imgs)
                probs = torch.sigmoid(outputs).cpu().numpy()
                all_preds.append(probs)
                all_labels.append(labels.numpy())
        return np.vstack(all_labels), np.vstack(all_preds)
    def run_scenario_1_baseline(self):
        print("\n=> Đang chạy Kịch bản 1: Baseline Test...")
        hw_stats = self.profiler.profile(self.model)
        y_true, y_pred = self._get_predictions()
        acc_metrics = MetricCalculator.calculate_metrics(y_true, y_pred)
        params_m = hw_stats['Parameters (M)']
        ppp_f1 = acc_metrics['Macro F1'] / params_m if params_m > 0 else 0
        ppp_ma = acc_metrics['mA'] / params_m if params_m > 0 else 0
        combined_results = {**hw_stats, **acc_metrics}
        combined_results['PPP (Macro F1 / M Params)'] = ppp_f1
        combined_results['PPP (mA / M Params)'] = ppp_ma
        self.results['Scenario 1 (Baseline)'] = combined_results
        print(f"   [+] mA: {acc_metrics['mA']:.4f} | Macro F1: {acc_metrics['Macro F1']:.4f} | Ins F1: {acc_metrics['Instance F1']:.4f} | Ins Acc: {acc_metrics['Instance Acc']:.4f}")
        print(f"   [+] Parameters: {hw_stats['Parameters (M)']:.2f}M | GFLOPs: {hw_stats['GFLOPs']:.2f}")
        print(f"   [+] PPP (Macro F1/M): {ppp_f1:.4f} | PPP (mA/M): {ppp_ma:.4f}")
    def run_scenario_5_ablation(self, target_layer='classifier'):
        print(f"\n=> Đang chạy Kịch bản 4: Ablation (Gỡ bỏ module '{target_layer}')...")
        self.model.ablated_layer = target_layer
        try:
            hw_stats = self.profiler.profile(self.model)
            print(f"   [+] Khi gỡ {target_layer}: GFLOPs còn {hw_stats['GFLOPs']:.4f}, Size còn {hw_stats['Model Size (MB)']:.2f} MB")
            self.results[f'Scenario 4 (Ablation - removed {target_layer})'] = hw_stats
        finally:
            self.model.ablated_layer = None
    def run_scenario_6_gradcam(self, target_layer=None, explain_target_category=None):
        print("\n=> Đang chạy Kịch bản 5: Explainability (Grad-CAM)...")
        import os
        import matplotlib.pyplot as plt
        try:
            from pytorch_grad_cam import GradCAM
            from pytorch_grad_cam.utils.image import show_cam_on_image
            from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
        except ImportError:
            print("   [!] Chưa cài đặt pytorch-grad-cam. Vui lòng chạy: pip install grad-cam")
            return
        if target_layer is None:
            model_name = type(self.model).__name__
            if model_name == 'Baseline_MobileNetV3':
                target_layer = [self.model.model.features[-1]]
            elif model_name == 'MultiBranchPAR_MobileNetV3':
                target_layer = [self.model.features[-1]]
            elif model_name == 'PartAwareMobileNetV3':
                target_layer = [self.model.cbam]
            else:
                try:
                    target_layer = [self.model.features[-1]]
                except:
                    print("   [!] Không thể tự động tìm Conv layer cuối. Vui lòng truyền target_layer cụ thể.")
                    return
        cam = GradCAM(model=self.model, target_layers=target_layer)
        output_dir = self.explain_dir
        os.makedirs(output_dir, exist_ok=True)
        self.model.eval()
        selected_imgs = []
        import json
        cache_file = f'explainability_results/shared_cache_indices_{explain_target_category}.json'
        if explain_target_category is not None:
            if os.path.exists(cache_file):
                print(f"   [*] Đang dùng lại đúng 5 ảnh từ lần chạy trước để so sánh công bằng...")
                with open(cache_file, 'r') as f:
                    saved_indices = json.load(f)
                current_idx = 0
                for imgs, labels in self.dataloader:
                    for i in range(imgs.shape[0]):
                        if current_idx in saved_indices:
                            selected_imgs.append(imgs[i:i+1])
                        current_idx += 1
                        if len(selected_imgs) >= 5: break
                    if len(selected_imgs) >= 5: break
            else:
                print(f"   [*] Đang tìm kiếm 5 ảnh (True Positive) cho thuộc tính mục tiêu (Index {explain_target_category})...")
                saved_indices = []
                current_idx = 0
                for imgs, labels in self.dataloader:
                    for i in range(imgs.shape[0]):
                        if labels[i][explain_target_category] == 1:
                            img_t = imgs[i:i+1].to(self.device)
                            with torch.no_grad():
                                out = self.model(img_t)
                                prob = torch.sigmoid(out)[0, explain_target_category].item()
                            if prob >= 0.5:
                                selected_imgs.append(imgs[i:i+1])
                                saved_indices.append(current_idx)
                        current_idx += 1
                        if len(selected_imgs) >= 5: break
                    if len(selected_imgs) >= 5: break
                os.makedirs('explainability_results', exist_ok=True)
                with open(cache_file, 'w') as f:
                    json.dump(saved_indices, f)
        if len(selected_imgs) < 5:
            imgs, labels = next(iter(self.dataloader))
            needed = 5 - len(selected_imgs)
            for i in range(min(needed, imgs.shape[0])):
                selected_imgs.append(imgs[i:i+1])
        num_imgs = len(selected_imgs)
        for i in range(num_imgs):
            img_tensor = selected_imgs[i].to(self.device)
            out = self.model(img_tensor)
            prob = torch.sigmoid(out)[0].cpu().detach().numpy()
            if explain_target_category is not None:
                target_category = explain_target_category
            else:
                target_category = int(np.argmax(prob))
            targets = [ClassifierOutputTarget(target_category)]
            attr_name = str(target_category)
            if hasattr(self.dataloader.dataset, 'attributes'):
                attr_name = self.dataloader.dataset.attributes[target_category]
                attr_name_safe = "".join([c for c in attr_name if c.isalpha() or c.isdigit() or c==' ']).rstrip()
            else:
                attr_name_safe = attr_name
            grayscale_cam = cam(input_tensor=img_tensor, targets=targets)
            grayscale_cam = grayscale_cam[0, :]
            img_np = img_tensor[0].cpu().numpy().transpose(1, 2, 0)
            img_np = np.clip((img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-5), 0, 1)
            visualization = show_cam_on_image(img_np, grayscale_cam, use_rgb=True)
            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            axes[0].imshow(img_np)
            axes[0].set_title("Original Image")
            axes[0].axis('off')
            axes[1].imshow(grayscale_cam, cmap='jet')
            axes[1].set_title(f"Heatmap\n({attr_name})")
            axes[1].axis('off')
            axes[2].imshow(visualization)
            axes[2].set_title(f"Overlay\nProb: {prob[target_category]:.2f}")
            axes[2].axis('off')
            save_path = os.path.join(output_dir, f'gradcam_img_{i}_{attr_name_safe}.png')
            plt.tight_layout()
            plt.savefig(save_path, dpi=150)
            plt.close()
        print(f"   [+] Đã lưu {num_imgs} ảnh Grad-CAM vào thư mục: {output_dir}")
    def _evaluate_subset(self, labels_csv, subset_type, subset_dict_key, class_prefix):
        import pandas as pd
        import os
        if not os.path.exists(labels_csv):
            print(f"   [!] Không tìm thấy file {labels_csv}. Vui lòng chạy analyze_dataset.py trước.")
            return {}
        df = pd.read_csv(labels_csv)
        level_dict = dict(zip(df['image_name'], df[subset_dict_key]))
        metrics_data = {}
        for level in df[subset_dict_key].unique():
            if pd.notna(level):
                metrics_data[f"{class_prefix}_{level}"] = {'t': [], 'p': []}
        self.model.eval()
        current_idx = 0
        img_names = getattr(self.dataloader.dataset, 'img_names', None)
        if img_names is None:
            print("   [!] Dataset không có thuộc tính 'img_names' để đối chiếu.")
            return {}
        with torch.no_grad():
            for imgs, labels in self.dataloader:
                imgs = imgs.to(self.device)
                outputs = self.model(imgs)
                probs = torch.sigmoid(outputs).cpu().numpy()
                labels_np = labels.numpy()
                for i in range(imgs.shape[0]):
                    if current_idx >= len(img_names):
                        break
                    name = img_names[current_idx]
                    level = level_dict.get(name)
                    if level and f"{class_prefix}_{level}" in metrics_data:
                        metrics_data[f"{class_prefix}_{level}"]['t'].append(labels_np[i])
                        metrics_data[f"{class_prefix}_{level}"]['p'].append(probs[i])
                    current_idx += 1
        results = {}
        for subset_name, data in metrics_data.items():
            if len(data['t']) > 0:
                t_arr = np.array(data['t'])
                p_arr = np.array(data['p'])
                res = MetricCalculator.calculate_metrics(t_arr, p_arr)
                results[f"Real Data: {subset_name}"] = res
                print(f"   [+] {subset_name} (N={len(data['t'])}): mA={res['mA']:.4f}, Macro F1={res['Macro F1']:.4f}, Ins F1={res['Instance F1']:.4f}")
        return results
    def run_scenario_2_resolution(self, labels_csv='data/dataset_subsets_PA100k/phase2_final_labels.csv'):
        print("\n=> Đang chạy Kịch bản 2: Đánh giá trên các Subsets Độ phân giải (Resolution)...")
        res = self._evaluate_subset(labels_csv, 'Resolution', 'area_level', 'Resolution')
        if res: self.results['Scenario 2 (Resolution)'] = res
    def run_scenario_3_blur(self, labels_csv='data/dataset_subsets_PA100k/phase2_final_labels.csv'):
        print("\n=> Đang chạy Kịch bản 3: Đánh giá trên các Subsets Độ mờ (Blur)...")
        res = self._evaluate_subset(labels_csv, 'Blur', 'blur_score_level', 'Blur')
        if res: self.results['Scenario 3 (Blur)'] = res
    def run_scenario_4_occlusion(self, labels_csv='data/dataset_subsets_PA100k/phase2_final_labels.csv'):
        print("\n=> Đang chạy Kịch bản 4: Đánh giá trên các Subsets Che khuất (Occlusion)...")
        res = self._evaluate_subset(labels_csv, 'Occlusion', 'visible_ratio_level', 'Occlusion')
        if res: self.results['Scenario 4 (Occlusion)'] = res