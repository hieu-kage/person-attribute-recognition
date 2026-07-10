# Person Attribute Recognition (PAR)

Dự án nhận diện thuộc tính người đi bộ (Pedestrian Attribute Recognition) sử dụng kiến trúc GhostNet và phương pháp cân bằng dữ liệu Feature Re-sampled Decoupled Learning (FRDL).

## 1. Giới thiệu (Overview)

Bài toán nhận diện thuộc tính người (PAR) là một bài toán Multi-label Classification, trong đó mỗi người trong ảnh có thể có nhiều thuộc tính đồng thời (ví dụ: `Male`, `Hat`, `Backpack`, `Shorts`).
Dự án này sử dụng:
- **Dataset:** PA-100K (100,000 ảnh người đi bộ từ camera giám sát ngoài trời).
- **Mô hình Base:** Baseline_GhostNet (Nhẹ, tối ưu hóa cho Edge AI).
- **Phương pháp Cân bằng dữ liệu:** FRDL (Feature Re-sampled Decoupled Learning)+Weight BCE được áp dụng để giải quyết vấn đề cực kỳ mất cân bằng của các nhãn thiểu số (minority attributes).

## 2. Cấu trúc Thư mục (Directory Structure)

```text
Person-attribute-recognition/
├── data/                       # Chứa PA100K dataset (ảnh, annotation.mat)
├── evaluation/                 # Các module hỗ trợ Pipeline đánh giá
│   ├── dataset_loaders.py      # Dataloader cho PA-100K và PETA
│   ├── evaluator.py            # Luồng đánh giá (Baseline, GradCAM, Ablation)
│   ├── metrics.py              # Tính toán mA, F1, Precision, Recall
│   ├── models.py               # Định nghĩa kiến trúc các mô hình (GhostNet, MobileNetV3...)
│   └── reporter.py             # Xuất báo cáo CSV
├── eval_reports/               # Báo cáo CSV được sinh ra sau khi chạy Pipeline
├── explainability_results/     # Ảnh Grad-CAM sinh ra để giải thích mô hình
├── models/                     # Chứa các file trọng số (weights - .pth) của mô hình
├── notebooks/                  # Chứa Jupyter Notebooks dùng để Train và Tuning FRDL
├── run_pipeline.py             # Script chính để chạy Đánh giá toàn diện (End-to-End)
└── README.md                   # Tài liệu hướng dẫn
```

## 3. Cài đặt (Installation)

Yêu cầu:
- Python 3.8+
- PyTorch 2.0+

```bash
pip install -r requirements.txt
# Nếu bạn muốn sử dụng tính năng giải thích Grad-CAM:
pip install grad-cam
```

## 4. Đánh giá Mô hình (Evaluation)

Script `run_pipeline.py` là một công cụ đánh giá (Evaluation Pipeline) toàn diện. Bạn có thể truyền các tham số qua dòng lệnh để chấm điểm mô hình theo cấu trúc tự động.

**Cú pháp cơ bản:**
```bash
python run_pipeline.py --dataset pa100k --model_arch ghostnet --weights model_pa100k_backbone3_best.pth
```

**Các tham số:**
- `--dataset`: Chọn tập dữ liệu (`pa100k`, `peta`).
- `--model_arch`: Kiến trúc mô hình (`ghostnet`, `ghostnetv2`, `mobilenetv3`, `shufflenetv2`, `resnet50`, v.v.).
- `--weights`: Đường dẫn file trọng số nằm trong thư mục `models/` (ví dụ: `model_pa100k_ghostnet_FRDL_best1.pth`).

Kết quả đánh giá (bao gồm Thông số mô hình, mA, Macro F1, Instance F1, Instance Precision) sẽ được in ra Terminal và lưu thành file báo cáo `.csv` bên trong thư mục `eval_reports/`.
