import os
import shutil
import pandas as pd
import cv2
import logging
import random
from typing import List

try:
    from .extractors import BaseExtractor
    from .clusterers import BaseClusterer
except ImportError:
    from extractors import BaseExtractor
    from clusterers import BaseClusterer

class ExtractionPipeline:
    """
    Coordinates the feature extraction process.
    """
    def __init__(self, extractors: List[BaseExtractor], checkpoint_interval: int = 5000):
        self.extractors = extractors
        self.checkpoint_interval = checkpoint_interval
        
    def run(self, image_paths: List[str], output_csv: str = "phase1_raw.csv"):
        results = []
        logging.info(f"Starting extraction for {len(image_paths)} images...")
        
        # Check if checkpoint exists
        if os.path.exists(output_csv):
            existing_df = pd.read_csv(output_csv)
            processed = set(existing_df['image_name'].tolist())
            results = existing_df.to_dict('records')
            logging.info(f"Loaded {len(processed)} existing records from {output_csv}")
        else:
            processed = set()
            
        for i, img_path in enumerate(image_paths):
            img_name = os.path.basename(img_path)
            if img_name in processed:
                continue
                
            img_bgr = cv2.imread(img_path)
            
            row = {'image_name': img_name, 'image_path': img_path}
            for ext in self.extractors:
                # Map extractor class to column name based on spec
                cls_name = ext.__class__.__name__
                if "Width" in cls_name:
                    col_name = "width"
                elif "Height" in cls_name:
                    col_name = "height"
                elif "Blur" in cls_name:
                    col_name = "blur_score"
                elif "Occlusion" in cls_name:
                    col_name = "visible_ratio"
                else:
                    col_name = cls_name.lower()
                    
                val = ext.extract(img_path, img_bgr)
                row[col_name] = val
                
            results.append(row)
            
            if (i + 1) % self.checkpoint_interval == 0:
                logging.info(f"Checkpoint: Processed {i+1} / {len(image_paths)}")
                pd.DataFrame(results).to_csv(output_csv, index=False)
                
        # Final save
        df = pd.DataFrame(results)
        df.to_csv(output_csv, index=False)
        logging.info(f"Extraction complete. Saved to {output_csv}")
        return df

class ClusteringPipeline:
    """
    Coordinates the clustering of extracted features.
    """
    def __init__(self, clusterers: List[BaseClusterer]):
        self.clusterers = clusterers
        
    def run(self, input_csv: str = "phase1_raw.csv", output_csv: str = "phase2_final_labels.csv"):
        logging.info("Starting clustering...")
        df = pd.read_csv(input_csv)
        
        for clusterer in self.clusterers:
            logging.info(f"Running {clusterer.__class__.__name__}...")
            df = clusterer.cluster(df)
            
        df.to_csv(output_csv, index=False)
        logging.info(f"Clustering complete. Saved to {output_csv}")
        return df

class SubsetGenerator:
    """
    Generates subset CSVs and copies random samples for visual evaluation.
    """
    def __init__(self, num_samples: int = 20):
        self.num_samples = num_samples
        
    def run(self, input_csv: str = "phase2_final_labels.csv", output_dir: str = "output"):
        logging.info(f"Starting subset generation in {output_dir}...")
        df = pd.read_csv(input_csv)
        
        subsets_dir = os.path.join(output_dir, "subsets")
        os.makedirs(subsets_dir, exist_ok=True)
        
        master_index = []
        
        # Mappings from generic folder name to the column name created by K-Means
        attributes = {
            "resolution": "area_level",
            "blur": "blur_score_level",
            "occlusion": "visible_ratio_level"
        }
        
        for attr_folder, col_name in attributes.items():
            if col_name not in df.columns:
                continue
                
            attr_dir = os.path.join(subsets_dir, attr_folder)
            os.makedirs(attr_dir, exist_ok=True)
            
            unique_labels = df[col_name].unique()
            for label in unique_labels:
                if pd.isna(label):
                    continue
                    
                subset_df = df[df[col_name] == label]
                subset_name = f"{attr_folder}_{label}"
                csv_path = os.path.join(attr_dir, f"{label}.csv")
                
                # Save single column
                subset_df[['image_name']].to_csv(csv_path, index=False)
                # Ensure relative paths for flexibility
                rel_path = os.path.relpath(csv_path, output_dir)
                master_index.append({"subset_name": subset_name, "file_path": rel_path})
                
                # Copy samples
                self._copy_samples(subset_df, attr_dir, f"samples_{label}", feature_col=col_name.replace("_level", ""))
                
        # Hard cases (Blurry + Severe)
        if "blur_score_level" in df.columns and "visible_ratio_level" in df.columns:
            hard_dir = os.path.join(subsets_dir, "hard_cases")
            os.makedirs(hard_dir, exist_ok=True)
            
            hard_df = df[(df["blur_score_level"] == "blurry") & (df["visible_ratio_level"] == "severe")]
            if not hard_df.empty:
                csv_path = os.path.join(hard_dir, "blurry_severe.csv")
                hard_df[['image_name']].to_csv(csv_path, index=False)
                rel_path = os.path.relpath(csv_path, output_dir)
                master_index.append({"subset_name": "hard_blurry_severe", "file_path": rel_path})
                self._copy_samples(hard_df, hard_dir, "samples_blurry_severe", feature_col="blur_score")
                
        master_df = pd.DataFrame(master_index)
        master_path = os.path.join(output_dir, "master_subset_index.csv")
        master_df.to_csv(master_path, index=False)
        logging.info(f"Subset generation complete. Master index at {master_path}")
        
    def _copy_samples(self, df: pd.DataFrame, parent_dir: str, sample_folder: str, feature_col: str = None):
        sample_dir = os.path.join(parent_dir, sample_folder)
        if os.path.exists(sample_dir):
            try:
                shutil.rmtree(sample_dir)
            except Exception as e:
                logging.warning(f"Could not clear old samples directory: {e}")
        os.makedirs(sample_dir, exist_ok=True)
        
        sample_size = min(self.num_samples, len(df))
        if sample_size == 0:
            return
            
        if feature_col is not None and feature_col in df.columns or feature_col == "area":
            temp_df = df.copy()
            if feature_col == "area":
                temp_df["temp_val"] = temp_df["width"] * temp_df["height"]
            else:
                temp_df["temp_val"] = temp_df[feature_col]
                
            median_val = temp_df["temp_val"].median()
            temp_df["dist_to_center"] = (temp_df["temp_val"] - median_val).abs()
            sampled_df = temp_df.sort_values(by="dist_to_center").head(sample_size)
        else:
            sampled_df = df.sample(n=sample_size, random_state=42)
            
        for _, row in sampled_df.iterrows():
            src_path = row['image_path']
            dst_path = os.path.join(sample_dir, row['image_name'])
            try:
                if os.path.exists(src_path):
                    shutil.copy2(src_path, dst_path)
            except Exception as e:
                logging.error(f"Error copying sample {src_path}: {e}")

class StatisticsReporter:
    """
    Reports the distribution of attributes across the dataset.
    """
    def run(self, input_csv: str = "phase2_final_labels.csv"):
        if not os.path.exists(input_csv):
            return
            
        df = pd.read_csv(input_csv)
        total = len(df)
        logging.info(f"--- Statistics Report (Total: {total}) ---")
        
        cols = ["area_level", "blur_score_level", "visible_ratio_level"]
        for col in cols:
            if col in df.columns:
                counts = df[col].value_counts()
                percentages = (counts / total) * 100
                logging.info(f"\nAttribute: {col}")
                for label, pct in percentages.items():
                    logging.info(f"  {label}: {pct:.2f}% ({counts[label]} images)")
