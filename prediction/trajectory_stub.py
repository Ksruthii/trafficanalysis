import numpy as np


class TrajectoryModel:
    def predict(self, speed_history_kmh, count_history):
        speeds = np.array(speed_history_kmh, dtype=float) if len(speed_history_kmh) else np.array([10.0])
        counts = np.array(count_history, dtype=float) if len(count_history) else np.array([1.0])

        mean_speed = float(np.mean(speeds))
        peak_count = float(np.max(counts))
        avg_count = float(np.mean(counts))

        density_factor = min(max(avg_count / 10.0, 0.05), 2.0)
        speed_factor = max(0.6, 12.0 / max(mean_speed, 1.0))

        estimate = (1.5 + 0.9 * density_factor) * speed_factor + 0.15 * peak_count
        return float(max(estimate, 1.0))