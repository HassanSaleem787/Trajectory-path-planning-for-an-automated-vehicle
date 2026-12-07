#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.animation import FuncAnimation

# ============================================================
# PARAMETERS
# ============================================================

L = 1.686

OBSTACLE_SPEEDS = np.linspace(2.8, 3.8, 3)
EGO_SPEEDS = np.linspace(4.0, 5.0, 4)

RELATIVE_SPEED_MIN = 1.0

OBSTACLE_X0 = 20.0
OBSTACLE_Y = 0.0

ay_max = 3.8
delta_max = np.deg2rad(25.0)

d_min = 0.5

LANE_W = 3.75

# Fixed left-side overtaking only
LANE_OPTIONS = [LANE_W]

OBS_LENGTH = 4.5
OBS_WIDTH = 1.8

EGO_LENGTH = 4.0
EGO_WIDTH = 1.8

START_GAP_MIN = 5.0
START_GAP_MAX = 10.0

RETURN_GAP_MIN = 12.0
RETURN_GAP_MAX = 20.0

OUT_LENGTH_MIN = 12.0
OUT_LENGTH_MAX = 18.0

RETURN_LENGTH_MIN = 12.0
RETURN_LENGTH_MAX = 18.0

DT = 0.05

SAFE_FOLLOW_GAP = 8.0
MAX_COMFORT_BRAKE = 4.0

MAX_PLOT_TRAJECTORIES = 500


# ============================================================
# MOVING OBSTACLE
# ============================================================

def obstacle_x_at_time(t, obstacle_speed):
    return OBSTACLE_X0 + obstacle_speed * t


# ============================================================
# AUTOMATIC COUNTER-STEERING SCALE
# ============================================================

def automatic_counter_scale(lane_change_length, gap, ego_speed, obstacle_speed):
    relative_speed = ego_speed - obstacle_speed

    length_effect = (lane_change_length - 12.0) / 8.0
    gap_effect = (gap - 5.0) / 20.0
    speed_effect = relative_speed / 3.0

    scale = 0.45 + 0.20 * length_effect + 0.15 * gap_effect - 0.10 * speed_effect

    return np.clip(scale, 0.40, 0.85)


# ============================================================
# QUINTIC SMOOTHSTEP
# ============================================================

def smoothstep_quintic(u):
    return 10*u**3 - 15*u**4 + 6*u**5


def smoothstep_quintic_d1(u):
    return 30*u**2 - 60*u**3 + 30*u**4


def smoothstep_quintic_d2(u):
    return 60*u - 180*u**2 + 120*u**3


# ============================================================
# PHASE POINTS
# ============================================================

def phase_points(lc_out_length, lc_return_length, start_gap, return_gap,
                 ego_speed, obstacle_speed):

    if ego_speed <= obstacle_speed:
        raise ValueError("Ego speed must be greater than obstacle speed.")

    speed_factor = 1.0 - obstacle_speed / ego_speed
    combined_half_length = (OBS_LENGTH + EGO_LENGTH) / 2.0

    x1 = (OBSTACLE_X0 - combined_half_length - start_gap) / speed_factor
    x4 = (OBSTACLE_X0 + combined_half_length + return_gap) / speed_factor

    x2 = x1 + lc_out_length
    x3 = x4 - lc_return_length

    pass_length = x3 - x2

    return x1, x2, x3, x4, pass_length


# ============================================================
# PATH PROFILE
# ============================================================

def path_profile(x, lc_out_length, lc_return_length, start_gap, return_gap,
                 ego_speed, obstacle_speed, target_y):

    x1, x2, x3, x4, _ = phase_points(
        lc_out_length,
        lc_return_length,
        start_gap,
        return_gap,
        ego_speed,
        obstacle_speed
    )

    out_counter_scale = automatic_counter_scale(
        lc_out_length,
        start_gap,
        ego_speed,
        obstacle_speed
    )

    return_counter_scale = automatic_counter_scale(
        lc_return_length,
        return_gap,
        ego_speed,
        obstacle_speed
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

    d2y_dx2[mask] = np.where(raw_d2 < 0.0, raw_d2 * out_counter_scale, raw_d2)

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

    d2y_dx2[mask] = np.where(raw_d2 > 0.0, raw_d2 * return_counter_scale, raw_d2)

    return y, dy_dx, d2y_dx2, out_counter_scale, return_counter_scale


# ============================================================
# SIMULATION
# ============================================================

def simulate(lc_out_length, lc_return_length, start_gap, return_gap,
             ego_speed, obstacle_speed, target_y):

    _, _, _, x4, _ = phase_points(
        lc_out_length,
        lc_return_length,
        start_gap,
        return_gap,
        ego_speed,
        obstacle_speed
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
        obstacle_speed,
        target_y
    )

    psi = np.arctan(dy_dx)
    kappa = d2y_dx2 / ((1.0 + dy_dx**2) ** 1.5)

    delta = np.arctan(L * kappa)
    ay = ego_speed**2 * kappa

    obs_x = obstacle_x_at_time(t, obstacle_speed)

    return x, y, psi, delta, ay, t, obs_x, out_counter_scale, return_counter_scale


# ============================================================
# CLEARANCE CHECK
# ============================================================

def signed_distance_to_moving_inflated_obstacle(x, y, obs_x):

    inflated_half_length = (OBS_LENGTH + EGO_LENGTH) / 2.0
    inflated_half_width = (OBS_WIDTH + EGO_WIDTH) / 2.0

    dx = np.abs(x - obs_x) - inflated_half_length
    dy = np.abs(y - OBSTACLE_Y) - inflated_half_width

    outside_distance = np.sqrt(
        np.maximum(dx, 0.0)**2 + np.maximum(dy, 0.0)**2
    )

    inside_distance = np.minimum(np.maximum(dx, dy), 0.0)

    return outside_distance + inside_distance


def min_clearance(x, y, obs_x):
    return np.min(signed_distance_to_moving_inflated_obstacle(x, y, obs_x))


# ============================================================
# GAP CALCULATION
# ============================================================

def start_bumper_gap(x1, ego_speed, obstacle_speed):

    t1 = x1 / ego_speed

    ego_front = x1 + EGO_LENGTH / 2.0
    obstacle_rear = obstacle_x_at_time(t1, obstacle_speed) - OBS_LENGTH / 2.0

    return obstacle_rear - ego_front


def return_bumper_gap(x4, ego_speed, obstacle_speed):

    t4 = x4 / ego_speed

    ego_rear = x4 - EGO_LENGTH / 2.0
    obstacle_front = obstacle_x_at_time(t4, obstacle_speed) + OBS_LENGTH / 2.0

    return ego_rear - obstacle_front


# ============================================================
# MAIN / COUNTER PEAK VALUES
# ============================================================

def get_main_counter_peaks(x, ay, x1, x2, x3, x4):

    out_mask = (x >= x1) & (x <= x2)
    out_ay = ay[out_mask]

    out_main = np.max(np.abs(out_ay)) if len(out_ay) else 0.0
    out_counter = np.min(np.abs(out_ay)) if len(out_ay) else 0.0

    return_mask = (x >= x3) & (x <= x4)
    return_ay = ay[return_mask]

    return_main = np.max(np.abs(return_ay)) if len(return_ay) else 0.0
    return_counter = np.min(np.abs(return_ay)) if len(return_ay) else 0.0

    return out_main, out_counter, return_main, return_counter


# ============================================================
# BRAKING FALLBACK
# ============================================================

def calculate_braking_fallback():

    ego_speed = max(EGO_SPEEDS)
    obstacle_speed = min(OBSTACLE_SPEEDS)

    initial_gap = OBSTACLE_X0 - (OBS_LENGTH + EGO_LENGTH) / 2.0
    relative_speed = ego_speed - obstacle_speed

    if relative_speed <= 0:
        required_decel = 0.0
    else:
        available_gap = max(initial_gap - SAFE_FOLLOW_GAP, 0.1)
        required_decel = (relative_speed ** 2) / (2.0 * available_gap)

    feasible_brake = required_decel <= MAX_COMFORT_BRAKE

    return {
        "mode": "BRAKE",
        "ego_speed": ego_speed,
        "obstacle_speed": obstacle_speed,
        "initial_gap": initial_gap,
        "relative_speed": relative_speed,
        "required_decel": required_decel,
        "feasible_brake": feasible_brake
    }


# ============================================================
# PLANNER
# ============================================================

def plan():

    # Reduced trajectory search grid for faster execution
    lc_out_lengths = np.linspace(OUT_LENGTH_MIN, OUT_LENGTH_MAX, 6)
    lc_return_lengths = np.linspace(RETURN_LENGTH_MIN, RETURN_LENGTH_MAX, 6)

    start_gaps = np.linspace(START_GAP_MIN, START_GAP_MAX, 3)
    return_gaps = np.linspace(RETURN_GAP_MIN, RETURN_GAP_MAX, 3)

    desired_start_gap = (START_GAP_MIN + START_GAP_MAX) / 2.0
    desired_return_gap = (RETURN_GAP_MIN + RETURN_GAP_MAX) / 2.0

    total_trajectories = 0
    feasible_results = []
    feasible_trajectories = []

    for target_y in LANE_OPTIONS:
        for obstacle_speed in OBSTACLE_SPEEDS:
            for ego_speed in EGO_SPEEDS:

                if ego_speed <= obstacle_speed:
                    continue

                if ego_speed - obstacle_speed < RELATIVE_SPEED_MIN:
                    continue

                for lc_out_length in lc_out_lengths:
                    for lc_return_length in lc_return_lengths:
                        for start_gap in start_gaps:
                            for return_gap in return_gaps:

                                x1, x2, x3, x4, pass_length = phase_points(
                                    lc_out_length,
                                    lc_return_length,
                                    start_gap,
                                    return_gap,
                                    ego_speed,
                                    obstacle_speed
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
                                    obstacle_speed,
                                    target_y
                                )

                                max_ay = np.max(np.abs(ay))
                                max_delta = np.max(np.abs(delta))
                                clearance = min_clearance(x, y, obs_x)

                                if max_ay > ay_max:
                                    continue

                                if max_delta > delta_max:
                                    continue

                                if clearance < d_min:
                                    continue

                                out_main, out_counter, return_main, return_counter = get_main_counter_peaks(
                                    x, ay, x1, x2, x3, x4
                                )

                                actual_start_gap = start_bumper_gap(x1, ego_speed, obstacle_speed)
                                actual_return_gap = return_bumper_gap(x4, ego_speed, obstacle_speed)

                                gap_error = (
                                    abs(actual_start_gap - desired_start_gap)
                                    + abs(actual_return_gap - desired_return_gap)
                                )

                                total_maneuver_length = x4 - x1

                                cost = (
                                    0.3 * np.mean(ay**2)
                                    + 0.05 * total_maneuver_length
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
                                    "obstacle_speed": obstacle_speed,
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

    braking_result = calculate_braking_fallback()

    return total_trajectories, feasible_results, feasible_trajectories, braking_result


# ============================================================
# PLOTS
# ============================================================

def plot_trajectory(best, feasible_trajectories):

    fig, ax = plt.subplots(figsize=(14, 6))

    # Plot only limited number of feasible trajectories to improve speed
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

    ax.plot(
        best["obs_x"],
        np.zeros_like(best["obs_x"]),
        color="gray",
        linestyle="--",
        linewidth=2,
        label="Moving obstacle path"
    )

    ax.axhline(0.0, color="black", linewidth=1, label="Original lane center")
    ax.axhline(LANE_W, color="black", linestyle="--", linewidth=1, label="Left overtaking lane")

    for xpos in [best["x1"], best["x2"], best["x3"], best["x4"]]:
        ax.axvline(xpos, color="gray", linestyle=":", linewidth=1)

    ax.set_xlabel("x position [m]")
    ax.set_ylabel("y position [m]")
    ax.set_title("Left-Side Overtaking Trajectory")
    ax.grid(True)

    ax.set_xlim(0, max(best["x"]) + 20)
    ax.set_ylim(-30,30)

    ego_rect = Rectangle(
        (0, 0),
        EGO_LENGTH,
        EGO_WIDTH,
        linewidth=2,
        edgecolor="red",
        facecolor="red",
        alpha=0.75,
        label="Ego vehicle"
    )

    obs_rect = Rectangle(
        (0, 0),
        OBS_LENGTH,
        OBS_WIDTH,
        linewidth=2,
        edgecolor="black",
        facecolor="gray",
        alpha=0.75,
        label="Moving obstacle"
    )

    inflated_length = OBS_LENGTH + EGO_LENGTH + 2.0 * d_min
    inflated_width = OBS_WIDTH + EGO_WIDTH + 2.0 * d_min

    inflated_rect = Rectangle(
        (0, 0),
        inflated_length,
        inflated_width,
        linewidth=2,
        edgecolor="orange",
        facecolor="orange",
        alpha=0.22,
        linestyle="--",
        label="Inflated safety zone"
    )

    ax.add_patch(ego_rect)
    ax.add_patch(obs_rect)
    ax.add_patch(inflated_rect)

    time_text = ax.text(
        0.02,
        0.80,
        "",
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=dict(facecolor="white", alpha=0.75)
    )

    ax.legend(loc="upper right")

    frames = range(0, len(best["x"]), 3)

    def update(i):

        ego_x = best["x"][i]
        ego_y = best["y"][i]
        obs_x = best["obs_x"][i]

        ego_rect.set_xy((ego_x - EGO_LENGTH / 2.0, ego_y - EGO_WIDTH / 2.0))
        obs_rect.set_xy((obs_x - OBS_LENGTH / 2.0, OBSTACLE_Y - OBS_WIDTH / 2.0))
        inflated_rect.set_xy((obs_x - inflated_length / 2.0, OBSTACLE_Y - inflated_width / 2.0))

        time_text.set_text(
            f"Time: {best['time'][i]:.2f} s\n"
            f"Ego speed: {best['ego_speed'] * 3.6:.1f} km/h\n"
            f"Obstacle speed: {best['obstacle_speed'] * 3.6:.1f} km/h\n"
            f"Side: {best['side']}\n"
            f"Max steering: {best['max_delta_deg']:.2f} deg\n"
            f"Max ay: {best['max_ay']:.2f} m/s²"
        )

        return ego_rect, obs_rect, inflated_rect, time_text

    ani = FuncAnimation(
        fig,
        update,
        frames=frames,
        interval=40,
        blit=True,
        repeat=True
    )

    plt.show()


def plot_lateral_acceleration(best):

    plt.figure(figsize=(12, 5))

    plt.plot(best["time"], best["ay"], linewidth=2, label="Lateral acceleration")

    plt.axhline(ay_max, linestyle="--", label="ay limit")
    plt.axhline(-ay_max, linestyle="--", label="-ay limit")

    for xpos in [best["x1"], best["x2"], best["x3"], best["x4"]]:
        plt.axvline(xpos / best["ego_speed"], color="gray", linestyle=":", linewidth=1)

    plt.xlabel("Time [s]")
    plt.ylabel("Lateral acceleration [m/s²]")
    plt.title("Lateral Acceleration with Automatically Scaled Counter-Steering")
    plt.grid(True)
    plt.legend()
    plt.show()


def plot_steering_angle(best):

    delta_deg = np.rad2deg(best["delta"])

    plt.figure(figsize=(12, 5))

    plt.plot(best["time"], delta_deg, linewidth=2, label="Steering angle")

    plt.axhline(np.rad2deg(delta_max), linestyle="--", label="maximum steering limit")
    plt.axhline(-np.rad2deg(delta_max), linestyle="--", label="-maximum steering limit")

    for xpos in [best["x1"], best["x2"], best["x3"], best["x4"]]:
        plt.axvline(xpos / best["ego_speed"], color="gray", linestyle=":", linewidth=1)

    plt.xlabel("Time [s]")
    plt.ylabel("Steering angle [deg]")
    plt.title("Steering Angle with Automatically Scaled Counter-Steering")
    plt.grid(True)
    plt.legend()
    plt.show()


def plot_braking_fallback(braking_result):

    ego_speed = braking_result["ego_speed"]
    obstacle_speed = braking_result["obstacle_speed"]
    decel = braking_result["required_decel"]

    t = np.arange(0.0, 10.0, DT)

    ego_v = np.maximum(ego_speed - decel * t, obstacle_speed)
    ego_x = np.cumsum(ego_v * DT)

    obs_x = OBSTACLE_X0 + obstacle_speed * t

    gap = obs_x - ego_x - (OBS_LENGTH + EGO_LENGTH) / 2.0

    plt.figure(figsize=(12, 5))
    plt.plot(t, gap, linewidth=2, label="Gap to obstacle")
    plt.axhline(SAFE_FOLLOW_GAP, linestyle="--", label="Safe following gap")
    plt.xlabel("Time [s]")
    plt.ylabel("Gap [m]")
    plt.title("Braking Fallback Scenario")
    plt.grid(True)
    plt.legend()
    plt.show()


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    total_trajectories, feasible_results, feasible_trajectories, result = plan()

    print("========== EGO AND OBSTACLE SPEED RANGE RESULT ==========")
    print("Total trajectories generated:", total_trajectories)
    print("Feasible overtaking trajectories:", len(feasible_results))

    if result["mode"] == "OVERTAKE":

        best = result

        print("\n========== DECISION ==========")
        print("Decision: OVERTAKE")
        print("Selected side:", best["side"])
        print("Target lateral position:", best["target_y"], "m")

        print("\n========== SELECTED SPEEDS ==========")
        print("Obstacle speed:", round(best["obstacle_speed"], 2), "m/s =", round(best["obstacle_speed"] * 3.6, 1), "km/h")
        print("Selected ego speed:", round(best["ego_speed"], 2), "m/s =", round(best["ego_speed"] * 3.6, 1), "km/h")
        print("Relative speed:", round(best["ego_speed"] - best["obstacle_speed"], 2), "m/s")

        print("\n========== TRAJECTORY DETAILS ==========")
        print("Outward lane-change length:", round(best["lc_out_length"], 2), "m")
        print("Return lane-change length:", round(best["lc_return_length"], 2), "m")
        print("Passing length:", round(best["pass_length"], 2), "m")
        print("Total overtaking length:", round(best["total_maneuver_length"], 2), "m")
        print("Cost value:", round(best["cost"], 4))
        print("Minimum clearance:", round(best["clearance"], 4), "m")
        print("Maximum lateral acceleration:", round(best["max_ay"], 4), "m/s²")
        print("Maximum steering angle:", round(best["max_delta_deg"], 4), "deg")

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

        print("\n========== DECISION ==========")
        print("Decision: BRAKE")
        print("Reason: No feasible overtaking trajectory found.")

        print("\n========== BRAKING DETAILS ==========")
        print("Ego speed:", round(result["ego_speed"], 2), "m/s =", round(result["ego_speed"] * 3.6, 1), "km/h")
        print("Obstacle speed:", round(result["obstacle_speed"], 2), "m/s =", round(result["obstacle_speed"] * 3.6, 1), "km/h")
        print("Initial gap:", round(result["initial_gap"], 2), "m")
        print("Relative speed:", round(result["relative_speed"], 2), "m/s")
        print("Required deceleration:", round(result["required_decel"], 3), "m/s²")
        print("Comfort braking feasible:", result["feasible_brake"])

        plot_braking_fallback(result)