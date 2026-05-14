import numpy as np
import cv2

class HomographyEstimator:
    def __init__(self, image_points, world_points):
        self.image_points = np.array(image_points, dtype=np.float32)
        self.world_points = np.array(world_points, dtype=np.float32)
        self.H = cv2.getPerspectiveTransform(self.image_points, self.world_points)
    def image_to_world(self, point_xy):
        pt = np.array([[point_xy]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pt, self.H)
        return tuple(transformed[0][0])
    def speed_kmh(self, prev_xy, curr_xy, dt_s=2.0):
        p1 = np.array(self.image_to_world(prev_xy))
        p2 = np.array(self.image_to_world(curr_xy))
        dist_m = np.linalg.norm(p2 - p1)
        return float((dist_m / dt_s) * 3.6)
