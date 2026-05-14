def recommended_green_time(ttc_s, yellow_s=3.0, all_red_s=1.0, buffer_s=2.0) -> float:
    return float(ttc_s + yellow_s + all_red_s + buffer_s)
