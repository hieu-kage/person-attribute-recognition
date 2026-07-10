import os
import time
import numpy as np
import scipy.io as sio
import cv2
import pandas as pd
from multiprocessing import Pool, cpu_count

def process_single_image(args):
    img_dir, img_name = args
    img_path = os.path.join(img_dir, img_name)
    try:
        img = cv2.imread(img_path)
        if img is not None:
            h, w = img.shape[:2]
            area = h * w
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            image_var = gray.var()
            blur_score = laplacian_var / (image_var + 1e-6)
            return img_name, area, blur_score
        else:
            return img_name, None, None
    except Exception:
        return img_name, None, None

def main():
    dataset_root = 'data/PA100K'
    mat_path = os.path.join(dataset_root, 'annotation', 'annotation.mat')
    img_dir = os.path.join(dataset_root, 'data', 'release_data', 'release_data')
    
    print("Loading annotation mat file...")
    data = sio.loadmat(mat_path)
    train_images = [img[0][0] for img in data['train_images_name']]
    val_images = [img[0][0] for img in data['val_images_name']]
    test_images = [img[0][0] for img in data['test_images_name']]
    all_images = train_images + val_images + test_images
    
    # Track which split each image belongs to
    splits = (['train'] * len(train_images)) + (['val'] * len(val_images)) + (['test'] * len(test_images))
    
    print(f"Total images to process: {len(all_images)}")
    
    # Prepare arguments for multiprocessing
    tasks = [(img_dir, name) for name in all_images]
    
    num_workers = cpu_count()
    print(f"Using {num_workers} processes...")
    
    start_time = time.time()
    
    with Pool(num_workers) as pool:
        results = pool.map(process_single_image, tasks)
        
    elapsed = time.time() - start_time
    print(f"Processed all images in {elapsed:.2f} seconds.")
    
    # Create DataFrame
    data_list = []
    for (img_name, area, blur_score), split in zip(results, splits):
        data_list.append({
            'image_name': img_name,
            'area': area,
            'blur_score': blur_score,
            'split': split
        })
        
    df = pd.DataFrame(data_list)
    output_dir = 'data/dataset_subsets_PA100k'
    os.makedirs(output_dir, exist_ok=True)
    df.to_csv(os.path.join(output_dir, 'phase1_all_raw.csv'), index=False)
    print("Saved all raw features to data/dataset_subsets_PA100k/phase1_all_raw.csv")

if __name__ == '__main__':
    main()
