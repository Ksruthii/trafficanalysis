import math

def physics_ttc(vehicle_count, sf0, beta, density):
    sf = max(sf0 * math.exp(-beta * density), 1e-6)
    return (vehicle_count / sf) * 3600.0
