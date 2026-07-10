import os
import sys
import argparse
import logging

# Ensure root directory of the project and local directory are in sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.dirname(__file__))

from evaluation.dataset_loaders import PA100KDataset
from extractors import WidthExtractor, HeightExtractor, BlurExtractor, OcclusionExtractor
from clusterers import ResolutionClusterer, BlurClusterer, OcclusionClusterer
from orchestrators import ExtractionPipeline, ClusteringPipeline, SubsetGenerator

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')

def main():
    parser = argparse.ArgumentParser(description="Dataset Splitting and Analyzing Pipeline")
    parser.add_argument("--dataset_dir", type=str, default="data/PA100K", help="Path to PA-100K dataset root")
    parser.add_argument("--output_dir", type=str, default="data/dataset_subsets_PA100k", help="Directory to save output CSVs and visual samples")
    parser.add_argument("--split", type=str, default="test", choices=["test", "all", "train", "val"], help="Which split to extract features from ('test', 'all', 'train', 'val')")
    parser.add_argument("--quick_test", action="store_true", help="Run a quick test on the first 50 images")
    parser.add_argument("--num_samples", type=int, default=20, help="Number of random image samples to copy for visual verification")
    args = parser.parse_args()

    # Ensure output directory exists (different from the script running folder)
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 1. Load Dataset
    logging.info(f"Loading PA-100K dataset split '{args.split}' from {args.dataset_dir}...")
    try:
        if args.split == "all":
            image_paths = []
            for s in ['train', 'val', 'test']:
                logging.info(f"Loading split '{s}'...")
                dataset = PA100KDataset(root_dir=args.dataset_dir, split=s)
                image_paths.extend([os.path.join(dataset.img_dir, name) for name in dataset.img_names])
        else:
            dataset = PA100KDataset(root_dir=args.dataset_dir, split=args.split)
            image_paths = [os.path.join(dataset.img_dir, name) for name in dataset.img_names]
    except Exception as e:
        logging.error(f"Failed to load dataset: {e}")
        sys.exit(1)
    
    if args.quick_test:
        logging.info("Running in QUICK TEST mode (first 50 images)...")
        image_paths = image_paths[:50]
        
    # Paths for intermediate and final results
    raw_filename = "phase1_all_raw.csv" if args.split == "all" else "phase1_raw.csv"
    raw_csv = os.path.join(args.output_dir, raw_filename)
    final_csv = os.path.join(args.output_dir, "phase2_final_labels.csv")

    # 2. Run Extraction Pipeline
    logging.info("Initializing extractors...")
    if args.split == "all":
        # Skip OcclusionExtractor for split 'all' to avoid heavy YOLO inference on 100k images
        extractors = [WidthExtractor(), HeightExtractor(), BlurExtractor()]
    else:
        extractors = [WidthExtractor(), HeightExtractor(), BlurExtractor(), OcclusionExtractor()]
    extraction_pipeline = ExtractionPipeline(extractors)
    df_raw = extraction_pipeline.run(image_paths, output_csv=raw_csv)

    # 2.1 Add split column to raw CSV
    logging.info("Adding split column to raw features...")
    img_to_split = {}
    try:
        if args.split == "all":
            for s in ['train', 'val', 'test']:
                ds = PA100KDataset(root_dir=args.dataset_dir, split=s)
                for name in ds.img_names:
                    img_to_split[name] = s
        else:
            ds = PA100KDataset(root_dir=args.dataset_dir, split=args.split)
            for name in ds.img_names:
                img_to_split[name] = args.split
        
        df_raw['split'] = df_raw['image_name'].map(img_to_split)
        if args.split == "all" and 'visible_ratio' in df_raw.columns:
            df_raw = df_raw.drop(columns=['visible_ratio'])
        df_raw.to_csv(raw_csv, index=False)
        logging.info("Split column added successfully.")
    except Exception as e:
        logging.warning(f"Could not add split column: {e}")

    # Only run test clustering and subset generation if target split is 'test'
    if args.split != "test":
        logging.info(f"Raw features for split '{args.split}' saved to {raw_csv}. Skipping test clustering/subset generation.")
        logging.info("Dataset analysis complete!")
        return

    # 3. Run Clustering Pipeline
    logging.info("Initializing clusterers...")
    clusterers = [ResolutionClusterer(), BlurClusterer(), OcclusionClusterer()]
    clustering_pipeline = ClusteringPipeline(clusterers)
    clustering_pipeline.run(input_csv=raw_csv, output_csv=final_csv)

    # 4. Generate Subsets and Copy Samples
    logging.info(f"Generating subsets and copying visual samples in {args.output_dir}...")
    generator = SubsetGenerator(num_samples=args.num_samples)
    generator.run(input_csv=final_csv, output_dir=args.output_dir)

    logging.info("Dataset splitting and analysis complete!")

if __name__ == "__main__":
    main()
