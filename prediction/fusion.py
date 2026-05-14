import math

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

class DensityAdaptiveFusion:
    def __init__(self, jam_density, yellow_s, all_red_s, buffer_s):
        self.jam_density = jam_density
        self.yellow_s = yellow_s
        self.all_red_s = all_red_s
        self.buffer_s = buffer_s
    def physics_weight(self, density):
        x = (density / self.jam_density) - 0.5
        return sigmoid(5.0 * x)
    def fuse(self, ttc_physics, ttc_ml, density):
        w = self.physics_weight(density)
        fused = w * ttc_physics + (1 - w) * ttc_ml
        green = fused + self.yellow_s + self.all_red_s + self.buffer_s
        return {
            'ttc_physics_s': float(ttc_physics),
            'ttc_ml_s': float(ttc_ml),
            'physics_weight': float(w),
            'final_time_to_clear_s': float(fused),
            'recommended_green_signal_s': float(green),
        }
