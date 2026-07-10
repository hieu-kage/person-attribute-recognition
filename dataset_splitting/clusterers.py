from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from typing import List

class BaseClusterer(ABC):
    """
    Abstract base class for running K-Means clustering.
    Following Single Responsibility Principle.
    """
    def __init__(self, column_name: str, labels: List[str]):
        self.column_name = column_name
        self.labels = labels 
        self.kmeans = KMeans(n_clusters=len(labels), random_state=42, n_init=10)

    def _sort_and_map_centroids(self, df: pd.DataFrame, cluster_col: str) -> pd.DataFrame:
        """
        K-Means assigns random cluster IDs. This method calculates the actual centroid
        values, sorts them, and maps the random IDs to the meaningful Text Labels 
        passed during initialization (e.g., 0,1,2 -> "low", "medium", "high").
        """
        # Calculate centroids
        centroids = df.groupby(cluster_col)[self.column_name].mean().sort_values()
        
        # Mapping from cluster ID to sorted rank (0 to len-1)
        # centroids.index is the cluster ID, ordered by mean value
        mapping = {cluster_id: self.labels[rank] for rank, cluster_id in enumerate(centroids.index)}
        
        # Map the cluster IDs to text labels
        mapped_col = f"{self.column_name}_level"
        df[mapped_col] = df[cluster_col].map(mapping)
        
        return df

    @abstractmethod
    def cluster(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Applies clustering to the dataframe.
        """
        pass

class ResolutionClusterer(BaseClusterer):
    """
    Clusters the (width, height) 2D features into 'low', 'medium', 'high' resolution levels.
    """
    def __init__(self):
        super().__init__(column_name="area", labels=["low", "medium", "high"])

    def cluster(self, df: pd.DataFrame) -> pd.DataFrame:
        if 'width' not in df.columns or 'height' not in df.columns:
            return df
            
        df['area'] = df['width'] * df['height']
        data = df[['width', 'height']].values
        df['area_cluster'] = self.kmeans.fit_predict(data)
        
        # Sort and map based on mean area of the 2D clusters
        df = self._sort_and_map_centroids(df, 'area_cluster')
        df.drop(columns=['area_cluster', 'area'], inplace=True)
        return df

class BlurClusterer(BaseClusterer):
    """
    Clusters the 'blur_score' column into 'blurry', 'medium', 'sharp'.
    """
    def __init__(self):
        # For blur variance, lower is blurry, higher is sharp.
        # So sorting ascending means: low variance -> blurry, high variance -> sharp
        super().__init__(column_name="blur_score", labels=["blurry", "medium", "sharp"])

    def cluster(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.column_name not in df.columns:
            return df
            
        data = df[[self.column_name]].values
        df['blur_cluster'] = self.kmeans.fit_predict(data)
        
        df = self._sort_and_map_centroids(df, 'blur_cluster')
        df.drop(columns=['blur_cluster'], inplace=True)
        return df

class OcclusionClusterer:
    """
    Classifies the 'visible_ratio' column based on the new orientation-robust occlusion logic.
    
    OcclusionExtractor returns a float class ID:
      0.0 -> Clear_FullBody
      1.0 -> Lower_Occluded
      2.0 -> Upper_Occluded
      3.0 -> Head_Truncated
      4.0 -> Heavy_Occluded
     -1.0 -> No_Detection
    """
    def __init__(self):
        self.column_name = "visible_ratio"
        self.labels = ["Clear_FullBody", "Lower_Occluded", "Upper_Occluded", "Head_Truncated", "Heavy_Occluded", "No_Detection"]

    def cluster(self, df: pd.DataFrame) -> pd.DataFrame:
        import numpy as np
        if self.column_name not in df.columns:
            return df
            
        mapped_col = f"{self.column_name}_level"
        
        conditions = [
            df[self.column_name] == 0.0,
            df[self.column_name] == 1.0,
            df[self.column_name] == 2.0,
            df[self.column_name] == 3.0,
            df[self.column_name] == 4.0,
            df[self.column_name] == -1.0
        ]
        choices = ["Clear_FullBody", "Lower_Occluded", "Upper_Occluded", "Head_Truncated", "Heavy_Occluded", "No_Detection"]
        
        df[mapped_col] = np.select(conditions, choices, default="No_Detection")
        
        return df
