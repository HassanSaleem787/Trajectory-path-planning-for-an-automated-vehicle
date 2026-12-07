#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# ============================================================
# PARAMETERS
# ============================================================

L = 1.686

EGO_SPEEDS = np.linspace(4.0, 5.0, 4)

OBSTACLE_X = 50.0
OBSTACLE_Y = 0.0

ay_max = 3.5
delta_max = np.deg2rad(25.0)

d_min = 0.5

LANE_W = 3.75
LANE_OPTIONS = [LANE_W]

OBS_LENGTH = 4.5
OBS_WIDTH = 1.8

EGO_LENGTH = 4.0
EGO_WIDTH = 1.8

START_GAP_MIN = 15.0
START_GAP_MAX = 25.0

RETURN_GAP_MIN = 25.0
RETURN_GAP_MAX = 45.0

OUT_LENGTH_MIN = 18.0
OUT_LENGTH_MAX = 28.0

RETURN_LENGTH_MIN = 18.0
RETURN_LENGTH_MAX = 28.0

DT = 0.05
MAX_PLOT_TRAJECTORIES = 500


# ============================================================
# AUTOMATIC COUNTER-STEERING SCALE
# ============================================================

def automatic_counter_scale(lane_change_length, gap, ego_speed):
    length_effect = (lane_change_length - 12.0) / 8.0
    gap_effect = (gap - 8.0) / 20.0
    speed_effect = ego_speed / 5.0

    scale = 0.45 + 0.20 * length_effect + 0.15 * gap_effect - 0.08 * speed_effect

    return np.clip(scale, 0.40, 0.85)


# ============================================================
# QUINTIC SMOOTHSTEP
# ============================================================

def smoothstep_quintic(u):
    return 10 * u**3 - 15 * u**4 + 6 * u**5


def smoothstep_quintic_d1(u):
    return 30 * u**2 - 60 * u**3 + 30 * u**4


def smoothstep_quintic_d2(u):
    return 60 * u - 180 * u**2 + 120 * u**3


# ============================================================
# PHASE POINTS FOR STATIC OBSTACLE
# ============================================================

def phase_points(lc_out_length, lc_return_length, start_gap, return_gap):
    combined_half_length = (OBS_LENGTH + EGO_LENGTH) / 2.0

    x1 = OBSTACLE_X - combined_half_length - start_gap
    x4 = OBSTACLE_X + combined_half_length + return_gap

    x2 = x1 + lc_out_length
    x3 = x4 - lc_return_length

    pass_length = x3 - x2

    return x1, x2, x3, x4, pass_length


# ============================================================
# PATH PROFILE
# ============================================================

def path_profile(x, lc_out_length, lc_return_length, start_gap, return_gap,
                 ego_speed, target_y):

    x1, x2, x3, x4, _ = phase_points(
        lc_out_length,
        lc_return_length,
        start_gap,
        return_gap
    )

    out_counter_scale = automatic_counter_scale(
        lc_out_length,
        start_gap,
        ego_speed
    )

    return_counter_scale = automatic_counter_scale(
        lc_return_length,
        return_gap,
        ego_speed
    )

    y = np.zeros_like(x)
    dy_dx = np.zeros_like(x)
    d2y_dx2 = np.zeros_like(x)

    # Outward lane change
    mask = (x >= x1) & (x <= x2)
    u = (x[mask] - x1) / lc_out_length

    y[mask] = target_y * smoothstep_quintic(u)
    dy_dx[mask] = target_y * smoothstep_quintic_d1(u) / lc_out_length

    raw_d2 = target_y * smoothstep_quintic_d2(u) / (lc_out_length ** 2)

    d2y_dx2[mask] = np.where(
        raw_d2 < 0.0,
        raw_d2 * out_counter_scale,
        raw_d2
    )

    # Passing phase
    mask = (x > x2) & (x <= x3)
    y[mask] = target_y
    dy_dx[mask] = 0.0
    d2y_dx2[mask] = 0.0

    # Return lane change
    mask = (x > x3) & (x <= x4)
    u = (x[mask] - x3) / lc_return_length

    y[mask] = target_y * (1.0 - smoothstep_quintic(u))
    dy_dx[mask] = -target_y * smoothstep_quintic_d1(u) / lc_return_length

    raw_d2 = -target_y * smoothstep_quintic_d2(u) / (lc_return_length ** 2)

    d2y_dx2[mask] = np.where(
        raw_d2 > 0.0,
        raw_d2 * return_counter_scale,
        raw_d2
    )

    return y, dy_dx, d2y_dx2, out_counter_scale, return_counter_scale


# ============================================================
# SIMULATION
# ============================================================

def simulate(lc_out_length, lc_return_length, start_gap, return_gap,
             ego_speed, target_y):

    _, _, _, x4, _ = phase_points(
        lc_out_length,
        lc_return_length,
        start_gap,
        return_gap
    )

    x = np.arange(0.0, x4 + 30.0, ego_speed * DT)
    t = x / ego_speed

    y, dy_dx, d2y_dx2, out_counter_scale, return_counter_scale = path_profile(
        x,
        lc_out_length,
        lc_return_length,
        start_gap,
        return_gap,
        ego_speed,
        target_y
    )

    psi = np.arctan(dy_dx)
    kappa = d2y_dx2 / ((1.0 + dy_dx**2) ** 1.5)

    delta = np.arctan(L * kappa)
    ay = ego_speed**2 * kappa

    obs_x = np.full_like(x, OBSTACLE_X)

    return x, y, psi, delta, ay, t, obs_x, out_counter_scale, return_counter_scale


# ============================================================
# CLEARANCE CHECK
# ============================================================

def signed_distance_to_static_inflated_obstacle(x, y):
    inflated_half_length = (OBS_LENGTH + EGO_LENGTH) / 2.0
    inflated_half_width = (OBS_WIDTH + EGO_WIDTH) / 2.0

    dx = np.abs(x - OBSTACLE_X) - inflated_half_length
    dy = np.abs(y - OBSTACLE_Y) - inflated_half_width

    outside_distance = np.sqrt(
        np.maximum(dx, 0.0)**2 + np.maximum(dy, 0.0)**2
    )

    inside_distance = np.minimum(np.maximum(dx, dy), 0.0)

    return outside_distance + inside_distance


def min_clearance(x, y):
    return np.min(signed_distance_to_static_inflated_obstacle(x, y))


# ============================================================
# GAP CALCULATION
# ============================================================

def start_bumper_gap(x1):
    ego_front = x1 + EGO_LENGTH / 2.0
    obstacle_rear = OBSTACLE_X - OBS_LENGTH / 2.0

    return obstacle_rear - ego_front


def return_bumper_gap(x4):
    ego_rear = x4 - EGO_LENGTH / 2.0
    obstacle_front = OBSTACLE_X + OBS_LENGTH / 2.0

    return ego_rear - obstacle_front


# ============================================================
# MAIN / COUNTER PEAK VALUES
# ============================================================

def get_main_counter_peaks(x, ay, x1, x2, x3, x4):

    out_mask = (x >= x1) & (x <= x2)
    out_ay = ay[out_mask]

    out_positive = out_ay[out_ay > 0.0]
    out_negative = out_ay[out_ay < 0.0]

    out_main = np.max(np.abs(out_positive)) if len(out_positive) else 0.0
    out_counter = np.max(np.abs(out_negative)) if len(out_negative) else 0.0

    return_mask = (x >= x3) & (x <= x4)
    return_ay = ay[return_mask]

    return_negative = return_ay[return_ay < 0.0]
    return_positive = return_ay[return_ay > 0.0]

    return_main = np.max(np.abs(return_negative)) if len(return_negative) else 0.0
    return_counter = np.max(np.abs(return_positive)) if len(return_positive) else 0.0

    return out_main, out_counter, return_main, return_counter


# ============================================================
# PLANNER
# ============================================================

def plan():

    lc_out_lengths = np.linspace(OUT_LENGTH_MIN, OUT_LENGTH_MAX, 6)
    lc_return_lengths = np.linspace(RETURN_LENGTH_MIN, RETURN_LENGTH_MAX, 6)

    start_gaps = np.linspace(START_GAP_MIN, START_GAP_MAX, 4)
    return_gaps = np.linspace(RETURN_GAP_MIN, RETURN_GAP_MAX, 5)

    desired_start_gap = (START_GAP_MIN + START_GAP_MAX) / 2.0
    desired_return_gap = (RETURN_GAP_MIN + RETURN_GAP_MAX) / 2.0

    total_trajectories = 0
    feasible_results = []
    feasible_trajectories = []

    for target_y in LANE_OPTIONS:
        for ego_speed in EGO_SPEEDS:
            for lc_out_length in lc_out_lengths:
                for lc_return_length in lc_return_lengths:
                    for start_gap in start_gaps:
                        for return_gap in return_gaps:

                            x1, x2, x3, x4, pass_length = phase_points(
                                lc_out_length,
                                lc_return_length,
                                start_gap,
                                return_gap
                            )

                            if pass_length <= 0.0:
                                continue

                            total_trajectories += 1

                            (
                                x,
                                y,
                                psi,
                                delta,
                                ay,
                                t,
                                obs_x,
                                out_counter_scale,
                                return_counter_scale
                            ) = simulate(
                                lc_out_length,
                                lc_return_length,
                                start_gap,
                                return_gap,
                                ego_speed,
                                target_y
                            )

                            max_ay = np.max(np.abs(ay))
                            max_delta = np.max(np.abs(delta))
                            clearance = min_clearance(x, y)

                            if max_ay > ay_max:
                                continue

                            if max_delta > delta_max:
                                continue

                            if clearance < d_min:
                                continue

                            out_main, out_counter, return_main, return_counter = get_main_counter_peaks(
                                x,
                                ay,
                                x1,
                                x2,
                                x3,
                                x4
                            )

                            actual_start_gap = start_bumper_gap(x1)
                            actual_return_gap = return_bumper_gap(x4)

                            gap_error = (
                                abs(actual_start_gap - desired_start_gap)
                                + abs(actual_return_gap - desired_return_gap)
                            )

                            total_maneuver_length = x4 - x1

                            cost = (
                                0.3 * np.mean(ay**2)
                                + 25.0 / (clearance + 1e-3)
                                + 0.03 * gap_error
                                - 0.2 * ego_speed
                            )

                            side_name = "LEFT / positive lateral side"

                            feasible_trajectories.append({
                                "x": x,
                                "y": y,
                                "side": side_name
                            })

                            feasible_results.append({
                                "mode": "OVERTAKE",
                                "side": side_name,
                                "target_y": target_y,
                                "ego_speed": ego_speed,
                                "lc_out_length": lc_out_length,
                                "lc_return_length": lc_return_length,
                                "start_gap": actual_start_gap,
                                "return_gap": actual_return_gap,
                                "pass_length": pass_length,
                                "total_maneuver_length": total_maneuver_length,
                                "cost": cost,
                                "clearance": clearance,
                                "max_ay": max_ay,
                                "max_delta_rad": max_delta,
                                "max_delta_deg": np.rad2deg(max_delta),
                                "out_main_ay": out_main,
                                "out_counter_ay": out_counter,
                                "return_main_ay": return_main,
                                "return_counter_ay": return_counter,
                                "out_counter_scale": out_counter_scale,
                                "return_counter_scale": return_counter_scale,
                                "x": x,
                                "y": y,
                                "psi": psi,
                                "delta": delta,
                                "ay": ay,
                                "time": t,
                                "obs_x": obs_x,
                                "x1": x1,
                                "x2": x2,
                                "x3": x3,
                                "x4": x4
                            })

    feasible_results.sort(key=lambda r: r["cost"])

    if feasible_results:
        return total_trajectories, feasible_results, feasible_trajectories, feasible_results[0]

    return total_trajectories, feasible_results, feasible_trajectories, {"mode": "NO_FEASIBLE_OVERTAKE"}


# ============================================================
# PLOTS
# ============================================================

def plot_trajectory(best, feasible_trajectories):

    fig, ax = plt.subplots(figsize=(14, 6))

    for idx, traj in enumerate(feasible_trajectories[:MAX_PLOT_TRAJECTORIES]):
        ax.plot(
            traj["x"],
            traj["y"],
            color="blue",
            alpha=0.06,
            linewidth=1,
            label="Feasible trajectories" if idx == 0 else None
        )

    ax.plot(
        best["x"],
        best["y"],
        color="red",
        linewidth=3,
        label="Selected optimal trajectory"
    )

    ax.axhline(0.0, color="black", linewidth=1, label="Original lane center")
    ax.axhline(LANE_W, color="black", linestyle="--", linewidth=1, label="Left overtaking lane")

    for xpos in [best["x1"], best["x2"], best["x3"], best["x4"]]:
        ax.axvline(xpos, color="gray", linestyle=":", linewidth=1)

    ax.set_xlabel("x position [m]")
    ax.set_ylabel("y position [m]")
    ax.set_title("Scenario 1: Static Obstacle Left-Side Overtaking")
    ax.grid(True)

    ax.set_xlim(0, max(best["x"]) + 20)
    ax.set_ylim(-30, 30)

    obs_rect = Rectangle(
        (OBSTACLE_X - OBS_LENGTH / 2.0, OBSTACLE_Y - OBS_WIDTH / 2.0),
        OBS_LENGTH,
        OBS_WIDTH,
        linewidth=2,
        edgecolor="black",
        facecolor="gray",
        alpha=0.75,
        label="Static obstacle"
    )

    inflated_length = OBS_LENGTH + EGO_LENGTH + 2.0 * d_min
    inflated_width = OBS_WIDTH + EGO_WIDTH + 2.0 * d_min

    inflated_rect = Rectangle(
        (OBSTACLE_X - inflated_length / 2.0, OBSTACLE_Y - inflated_width / 2.0),
        inflated_length,
        inflated_width,
        linewidth=2,
        edgecolor="orange",
        facecolor="orange",
        alpha=0.22,
        linestyle="--",
        label="Inflated safety zone"
    )

    ax.add_patch(obs_rect)
    ax.add_patch(inflated_rect)

    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.show()


def plot_lateral_acceleration(best):

    plt.figure(figsize=(12, 5))

    plt.plot(best["time"], best["ay"], linewidth=2, label="Lateral acceleration")

    plt.axhline(ay_max, linestyle="--", label="ay limit")
    plt.axhline(-ay_max, linestyle="--", label="-ay limit")

    for xpos in [best["x1"], best["x2"], best["x3"], best["x4"]]:
        plt.axvline(xpos / best["ego_speed"], color="gray", linestyle=":", linewidth=1)

    plt.ylim(-4.5, 4.5)
    plt.yticks(np.arange(-4, 5, 1))

    plt.xlabel("Time [s]")
    plt.ylabel("Lateral acceleration [m/s²]")
    plt.title("Lateral Acceleration with Automatically Scaled Counter-Steering")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_steering_angle(best):

    delta_deg = np.rad2deg(best["delta"])

    plt.figure(figsize=(12, 5))

    plt.plot(best["time"], delta_deg, linewidth=2, label="Steering angle")

    plt.axhline(np.rad2deg(delta_max), linestyle="--", label="maximum steering limit")
    plt.axhline(-np.rad2deg(delta_max), linestyle="--", label="-maximum steering limit")

    for xpos in [best["x1"], best["x2"], best["x3"], best["x4"]]:
        plt.axvline(xpos / best["ego_speed"], color="gray", linestyle=":", linewidth=1)

    plt.ylim(-30, 30)
    plt.yticks(np.arange(-30, 31, 10))

    plt.xlabel("Time [s]")
    plt.ylabel("Steering angle [deg]")
    plt.title("Steering Angle with Automatically Scaled Counter-Steering")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    total_trajectories, feasible_results, feasible_trajectories, result = plan()

    print("========== STATIC OBSTACLE SCENARIO RESULT ==========")
    print("Total trajectories generated:", total_trajectories)
    print("Feasible overtaking trajectories:", len(feasible_results))

    if result["mode"] == "OVERTAKE":

        best = result

        print("\n========== DECISION ==========")
        print("Decision: OVERTAKE")
        print("Selected side:", best["side"])
        print("Target lateral position:", best["target_y"], "m")

        print("\n========== SELECTED SPEED ==========")
        print("Selected ego speed:", round(best["ego_speed"], 2), "m/s =", round(best["ego_speed"] * 3.6, 1), "km/h")

        print("\n========== TRAJECTORY DETAILS ==========")
        print("Outward lane-change length:", round(best["lc_out_length"], 2), "m")
        print("Return lane-change length:", round(best["lc_return_length"], 2), "m")
        print("Start gap:", round(best["start_gap"], 2), "m")
        print("Return gap:", round(best["return_gap"], 2), "m")
        print("Passing length:", round(best["pass_length"], 2), "m")
        print("Total overtaking length:", round(best["total_maneuver_length"], 2), "m")
        print("Cost value:", round(best["cost"], 4))
        print("Minimum clearance:", round(best["clearance"], 4), "m")
        print("Maximum lateral acceleration:", round(best["max_ay"], 4), "m/s²")
        print("Maximum steering angle:", round(best["max_delta_deg"], 4), "deg")

        print("\n========== PHASE POINTS ==========")
        print("x1 start lane change:", round(best["x1"], 2), "m")
        print("x2 end lane change:", round(best["x2"], 2), "m")
        print("x3 start return:", round(best["x3"], 2), "m")
        print("x4 end return:", round(best["x4"], 2), "m")

        print("\n========== TIME DETAILS ==========")
        print("Lane-change time:", round((best["x2"] - best["x1"]) / best["ego_speed"], 3), "s")
        print("Passing time:", round((best["x3"] - best["x2"]) / best["ego_speed"], 3), "s")
        print("Return time:", round((best["x4"] - best["x3"]) / best["ego_speed"], 3), "s")
        print("Total maneuver time:", round((best["x4"] - best["x1"]) / best["ego_speed"], 3), "s")

        print("\n========== MAIN / COUNTER INFORMATION ==========")
        print("Outward main ay:", round(best["out_main_ay"], 4), "m/s²")
        print("Outward counter ay:", round(best["out_counter_ay"], 4), "m/s²")
        print("Return main ay:", round(best["return_main_ay"], 4), "m/s²")
        print("Return counter ay:", round(best["return_counter_ay"], 4), "m/s²")
        print("Outward counter scale:", round(best["out_counter_scale"], 3))
        print("Return counter scale:", round(best["return_counter_scale"], 3))

        plot_trajectory(best, feasible_trajectories)
        plot_lateral_acceleration(best)
        plot_steering_angle(best)

    else:
        print("\nNo feasible overtaking trajectory found.")