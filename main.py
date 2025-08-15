import cv2
import numpy as np
import os
import logging
import matplotlib.pyplot as plt

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger()

# ===== DEPTH MAP GENERATION =====
def create_depth_map(img):
    """Convert RGB image to simulated depth map for art gallery scenes"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    depth = 1 - (gray.astype(np.float32) / 255.0)
    depth = depth * 3.5 + 0.5
    edges = cv2.Canny(gray, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 1000: continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        if len(approx) == 4:
            mask = np.zeros_like(gray)
            cv2.drawContours(mask, [cnt], -1, 255, -1)
            depth[mask > 0] = depth[mask > 0] * 0.7
    depth += np.random.normal(0, 0.1, depth.shape)
    return cv2.GaussianBlur(depth, (11, 11), 0)

# ===== CANVAS DETECTION SYSTEM =====
class CanvasDetector:
    def __init__(self):
        self.fx = 365.0  # Focal length x
        self.fy = 365.0  # Focal length y
        self.cx = 256    # Optical center x
        self.cy = 212    # Optical center y
        self.max_distance = 4.0
        logger.info("Canvas detector initialized")

    def detect(self, depth_frame):
        try:
            clean_depth = self._clean_depth(depth_frame)
            canvas_contour = self._find_canvas_contour(clean_depth)
            if canvas_contour is None:
                logger.warning("No canvas detected")
                return None, None, None
            distance = self._calculate_distance(depth_frame, canvas_contour)
            size = self._calculate_size(canvas_contour, distance)
            return round(distance, 2), round(size, 1), canvas_contour
        except Exception as e:
            logger.error(f"Detection error: {str(e)}")
            return None, None, None

    def _clean_depth(self, depth_frame):
        cleaned = np.where(depth_frame == 0, self.max_distance, depth_frame)
        return cv2.medianBlur(cleaned.astype(np.float32), 5)

    def _find_canvas_contour(self, depth_frame):
        _, mask = cv2.threshold(depth_frame, self.max_distance - 1.0, 255, cv2.THRESH_BINARY_INV)
        mask = mask.astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_contour = None
        max_area = 0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 1000: continue
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                x, y, w, h = cv2.boundingRect(approx)
                aspect = max(w, h) / min(w, h)
                if aspect < 2.5 and area > max_area:
                    max_area = area
                    best_contour = approx
        return best_contour

    def _calculate_distance(self, depth_frame, contour):
        mask = np.zeros_like(depth_frame)
        cv2.drawContours(mask, [contour], -1, 1, -1)
        return np.mean(depth_frame[mask == 1])

    def _calculate_size(self, contour, distance):
        rect = cv2.minAreaRect(contour)
        width_px = max(rect[1])
        return (width_px * distance) / self.fx * 100  # Convert to cm

# ===== IMAGE PROCESSING AND TESTING =====
def process_and_test_images(image_folder="images"):
    os.makedirs("depth_maps", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    image_files = [f for f in os.listdir(image_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    if not image_files:
        logger.error(f"No images found in {image_folder}")
        return []
    
    detector = CanvasDetector()
    results = []
    
    for filename in image_files:
        try:
            logger.info(f"Processing {filename}")
            img_path = os.path.join(image_folder, filename)
            img = cv2.imread(img_path)
            if img is None:
                logger.error(f"Could not read {filename}")
                continue
            depth = create_depth_map(img)
            depth = cv2.resize(depth, (512, 424))
            depth_path = os.path.join("depth_maps", f"depth_{filename.split('.')[0]}.npy")
            np.save(depth_path, depth)
            
            distance, size, contour = detector.detect(depth)
            
            if distance is None or size is None:
                logger.warning(f"Skipping {filename} due to missing detection data.")
                continue
            
            logger.info(f"Passing to visualization: Distance={distance}, Size={size}")
            result_img = create_visualization(img, depth, contour, distance, size, filename)
            result_path = os.path.join("results", f"result_{filename}")
            cv2.imwrite(result_path, result_img)
            
            results.append({
                "image": filename,
                "result_image": result_path,
                "distance": distance,
                "size": size
            })
        except Exception as e:
            logger.error(f"Error processing {filename}: {str(e)}")
    
    return results

def create_visualization(img, depth, contour, distance, size, filename):
    """Create result visualization with side-by-side comparison"""
    depth_vis = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    depth_vis = cv2.cvtColor(depth_vis, cv2.COLOR_GRAY2BGR)
    
    if contour is not None:
        img_resized = cv2.resize(img, (512, 424))
        cv2.drawContours(img_resized, [contour], -1, (0, 255, 0), 3)
        cv2.drawContours(depth_vis, [contour], -1, (0, 255, 0), 3)
        cv2.putText(depth_vis, f"Distance: {distance}m", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(depth_vis, f"Size: {size}cm", (10, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    else:
        cv2.putText(depth_vis, "No canvas detected", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        img_resized = cv2.resize(img, (512, 424))
    
    combined = np.hstack((img_resized, depth_vis))
    cv2.putText(combined, f"Art Gallery Canvas Detection: {filename}", 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    return combined

# ===== MAIN EXECUTION =====
if __name__ == "__main__":
    logger.info("Starting art gallery projector system test")
    results = process_and_test_images()
    
    if results:
        logger.info("Test completed successfully!")
    else:
        logger.error("No results generated. Check the images folder.")
