import os
from abc import ABC, abstractmethod
import cv2
import numpy as np
import logging

class BaseExtractor(ABC):
    """
    Abstract base class for all feature extractors.
    Following Single Responsibility Principle.
    """
    @abstractmethod
    def extract(self, image_path: str, image_bgr: np.ndarray) -> float:
        """
        Extracts a specific feature from the given image.
        
        Args:
            image_path: Path to the image (useful for logging or fallback).
            image_bgr: BGR numpy array of the image loaded via OpenCV.
            
        Returns:
            float: The extracted feature value.
        """
        pass

class WidthExtractor(BaseExtractor):
    """
    Extracts the bounding box width of the image.
    """
    def extract(self, image_path: str, image_bgr: np.ndarray) -> float:
        if image_bgr is None or image_bgr.size == 0:
            return 0.0
        return float(image_bgr.shape[1])

class HeightExtractor(BaseExtractor):
    """
    Extracts the bounding box height of the image.
    """
    def extract(self, image_path: str, image_bgr: np.ndarray) -> float:
        if image_bgr is None or image_bgr.size == 0:
            return 0.0
        return float(image_bgr.shape[0])

class BlurExtractor(BaseExtractor):
    """
    Calculates the Laplacian variance after resizing to a fixed low resolution (32x64)
    to completely eliminate image size/resolution bias (correlation drops to ~0.05).
    Lower values indicate higher blur.
    """
    def extract(self, image_path: str, image_bgr: np.ndarray) -> float:
        if image_bgr is None or image_bgr.size == 0:
            return 0.0
        
        # Resize to fixed low resolution (32x64) using INTER_AREA or INTER_LINEAR to avoid size bias
        h, w = image_bgr.shape[:2]
        if h * w > 32 * 64:
            resized = cv2.resize(image_bgr, (32, 64), interpolation=cv2.INTER_AREA)
        else:
            resized = cv2.resize(image_bgr, (32, 64), interpolation=cv2.INTER_LINEAR)
            
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        score = cv2.Laplacian(gray, cv2.CV_64F).var()
        return float(score)

class OcclusionExtractor(BaseExtractor):
    """
    Estimates body completeness for cropped pedestrian images (PA-100K).
    
    Sử dụng YOLOv8 Pose để đánh giá 3 vùng cơ thể (Head, Upper, Lower) độc lập trái/phải,
    để giải quyết bài toán tự che khuất do hướng nhìn (Self-occlusion by Orientation).
    """
    HEAD_ANY = [0, 1, 2, 3, 4]     # nose, eyes, ears
    UPPER_LEFT = [5, 7, 9]         # left shoulder, left elbow, left wrist
    UPPER_RIGHT = [6, 8, 10]       # right shoulder, right elbow, right wrist
    LOWER_LEFT = [11, 13, 15]      # left hip, left knee, left ankle
    LOWER_RIGHT = [12, 14, 16]     # right hip, right knee, right ankle
    
    CONF_THRESHOLD = 0.3
    
    def __init__(self):
        try:
            from ultralytics import YOLO
            import logging
            import os
            logging.info("Initializing YOLO26m-pose for OcclusionExtractor...")
            model_path = "yolo26m-pose.pt"
            if not os.path.exists(model_path) and os.path.exists(os.path.join("models", "yolo26m-pose.pt")):
                model_path = os.path.join("models", "yolo26m-pose.pt")
            self.model = YOLO(model_path)
        except ImportError:
            raise ImportError("Please install ultralytics to use OcclusionExtractor: pip install ultralytics")

    def extract(self, image_path: str, image_bgr: np.ndarray) -> float:
        import numpy as np
        if image_bgr is None or image_bgr.size == 0:
            return -1.0
            
        results = self.model(image_bgr, conf=0.1, verbose=False)
        
        if not results or len(results[0].boxes) == 0 or results[0].keypoints is None:
            return -1.0 
            
        result = results[0]
        
        boxes = result.boxes.xyxy.cpu().numpy()
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        
        if len(areas) == 0:
            return -1.0
            
        largest_idx = np.argmax(areas)
        
        if result.keypoints.data is None or len(result.keypoints.data) == 0:
            return -1.0
            
        keypoints = result.keypoints.data[largest_idx].cpu().numpy()
        
        if keypoints.shape[0] < 17:
            return -1.0
        
        confs = keypoints[:, 2]
        
        # 1. Đánh giá vùng Đầu (Head)
        head_visible = False
        if np.any(confs[self.HEAD_ANY] > self.CONF_THRESHOLD):
            head_visible = True
        else:
            # Ước lượng hình học từ hai vai (quay lưng)
            left_s_y = keypoints[5, 1] if confs[5] > self.CONF_THRESHOLD else -1
            right_s_y = keypoints[6, 1] if confs[6] > self.CONF_THRESHOLD else -1
            
            shoulder_y = -1
            if left_s_y > 0 and right_s_y > 0:
                shoulder_y = (left_s_y + right_s_y) / 2.0
            elif left_s_y > 0:
                shoulder_y = left_s_y
            elif right_s_y > 0:
                shoulder_y = right_s_y
                
            if shoulder_y > 0:
                bbox_y1 = boxes[largest_idx][1]
                bbox_h = boxes[largest_idx][3] - boxes[largest_idx][1]
                # Cổ/vai cách đỉnh bbox > 12% chiều cao ảnh crop -> đầu vẫn nằm trong khung hình
                if (shoulder_y - bbox_y1) > 0.12 * bbox_h:
                    head_visible = True

        # 2. Đánh giá Thân trên (Upper Body) - Chỉ cần 1 bên Trái HOẶC Phải
        upper_visible = False
        if np.sum(confs[self.UPPER_LEFT] > self.CONF_THRESHOLD) >= 2 or \
           np.sum(confs[self.UPPER_RIGHT] > self.CONF_THRESHOLD) >= 2:
            upper_visible = True
            
        # 3. Đánh giá Thân dưới (Lower Body) - Chỉ cần 1 bên Trái HOẶC Phải
        lower_visible = False
        if np.sum(confs[self.LOWER_LEFT] > self.CONF_THRESHOLD) >= 2 or \
           np.sum(confs[self.LOWER_RIGHT] > self.CONF_THRESHOLD) >= 2:
            lower_visible = True
            
        # Phân loại 5 cấp độ Che khuất
        if head_visible and upper_visible and lower_visible:
            return 0.0 # Clear_FullBody
        elif head_visible and upper_visible and not lower_visible:
            return 1.0 # Lower_Occluded
        elif head_visible and not upper_visible and lower_visible:
            return 2.0 # Upper_Occluded
        elif not head_visible and upper_visible and lower_visible:
            return 3.0 # Head_Truncated
        else:
            # Thấy < 2 vùng (ví dụ chỉ thấy đầu, hoặc chỉ tay, hoặc mất cả 3)
            return 4.0 # Heavy_Occluded
