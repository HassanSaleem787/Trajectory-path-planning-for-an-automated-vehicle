#!/usr/bin/env python3

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from matplotlib.animation import FuncAnimation

# ============================================================
# PARAMETERS
# ============================================================

L = 1.686

OBSTACLE_SPEEDS = np.array([0.0])
EGO_SPEEDS = np.linspace(4.0, 5.5, 4)

RELATIVE_SPEED_MIN = 1.0

OBSTACLE_X0 = 30.0
OBSTACLE_Y = 0.0

PEDESTRIAN_X = OBSTACLE_X0 + 8.0
PEDESTRIAN_Y_START = -3.0
PEDESTRIAN_Y_END = 10.0
PEDESTRIAN_SPEED = 1.00
PEDESTRIAN_RADIUS = 0.35

PED_PREDICTION_SAFE_DISTANCE = 2.5

# Ego is allowed to continue overtaking only when:
# pedestrian_y >= PEDESTRIAN_Y_END + PED_PREDICTION_SAFE_DISTANCE
PEDESTRIAN_CLEAR_Y = PEDESTRIAN_Y_END + PED_PREDICTION_SAFE_DISTANCE

ay_max = 3.8
delta_max = np.deg2rad(25.0)

d_min = 0.5

LANE_W = 3.75
TARGET_Y = LANE_W

OBS_LENGTH = 4.5
OBS_WIDTH = 1.8

EGO_LENGTH = 4.0
EGO_WIDTH = 1.8

START_GAP_MIN = 5.0
START_GAP_MAX = 10.0

RETURN_GAP_MIN = 5.0
RETURN_GAP_MAX = 10.0

OUT_LENGTH_MIN = 12.0
OUT_LENGTH_MAX = 18.0

RETURN_LENGTH_MIN = 12.0
RETURN_LENGTH_MAX = 18.0

DT = 0.05

MAX_BRAKE_DECEL = 4.0
ACCEL_AFTER_WAIT = 1.2

# Extra conservative margin outside pedestrian safety circle.
# Ego rectangle must remain outside this radius during overtake.
PEDESTRIAN_RADIUS_EXTRA_BUFFER = 0.25

MAX_PLOT_TRAJECTORIES = 200


# ============================================================
# MOTION MODELS
# ============================================================

def obstacle_x_at_time(t, obstacle_speed):
    return OBSTACLE_X0 + obstacle_speed * t


def pedestrian_y_at_time(t):
    """
    Pedestrian moves with constant speed until it reaches the clearance line.

    Important:
    The crossing endpoint is PEDESTRIAN_Y_END.
    The ego vehicle may continue overtaking only after the pedestrian reaches:
    PEDESTRIAN_Y_END + PED_PREDICTION_SAFE_DISTANCE.
    """
    y = PEDESTRIAN_Y_START + PEDESTRIAN_SPEED * t
    return np.minimum(y, PEDESTRIAN_CLEAR_Y)


# ============================================================
# AUTOMATIC COUNTER-STEERING SCALE
# Same method as Scenario 2, adapted for Scenario 3.
# It scales the counter-steering part of curvature.
# ============================================================

def automatic_counter_scale(lane_change_length, gap, ego_speed, obstacle_speed):
    relative_speed = ego_speed - obstacle_speed

    length_effect = (lane_change_length - 12.0) / 8.0
    gap_effect = (gap - 5.0) / 20.0
    speed_effect = relative_speed / 3.0

    scale = 0.45 + 0.20 * length_effect + 0.15 * gap_effect - 0.10 * speed_effect

    return np.clip(scale, 0.40, 0.85)


# ============================================================
# SMOOTHSTEP
# ============================================================

def smoothstep_quintic(u):
    return 10 * u**3 - 15 * u**4 + 6 * u**5


def smoothstep_quintic_d1(u):
    return 30 * u**2 - 60 * u**3 + 30 * u**4


def smoothstep_quintic_d2(u):
    return 60 * u - 180 * u**2 + 120 * u**3


# ============================================================
# PHASE POINTS
# ============================================================

def phase_points(lc_out_length, lc_return_length, start_gap, return_gap,
                 ego_speed, obstacle_speed):

    speed_factor = 1.0 - obstacle_speed / ego_speed
    combined_half_length = (OBS_LENGTH + EGO_LENGTH) / 2.0

    x1 = (OBSTACLE_X0 - combined_half_length - start_gap) / speed_factor
    x4 = (OBSTACLE_X0 + combined_half_length + return_gap) / speed_factor

    x2 = x1 + lc_out_length
    x3 = x4 - lc_return_length

    pass_length = x3 - x2

    return x1, x2, x3, x4, pass_length


# ============================================================
# PATH GENERATION WITH SCENARIO-2 COUNTER-STEERING LOGIC
# ============================================================

def path_profile(x, lc_out_length, lc_return_length, start_gap, return_gap,
                 ego_speed, obstacle_speed):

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

    # ========================================================
    # Lane change into adjacent lane
    # Main steering = positive curvature
    # Counter-steering = negative curvature, scaled like Scenario 2
    # ========================================================

    mask = (x >= x1) & (x <= x2)
    u = (x[mask] - x1) / lc_out_length

    y[mask] = TARGET_Y * smoothstep_quintic(u)
    dy_dx[mask] = TARGET_Y * smoothstep_quintic_d1(u) / lc_out_length

    raw_d2 = TARGET_Y * smoothstep_quintic_d2(u) / (lc_out_length ** 2)

    d2y_dx2[mask] = np.where(
        raw_d2 < 0.0,
        raw_d2 * out_counter_scale,
        raw_d2
    )

    # ========================================================
    # Straight passing phase in adjacent lane
    # ========================================================

    mask = (x > x2) & (x <= x3)
    y[mask] = TARGET_Y
    dy_dx[mask] = 0.0
    d2y_dx2[mask] = 0.0

    # ========================================================
    # Return to original lane
    # Main steering = negative curvature
    # Counter-steering = positive curvature, scaled like Scenario 2
    # ========================================================

    mask = (x > x3) & (x <= x4)
    u = (x[mask] - x3) / lc_return_length

    y[mask] = TARGET_Y * (1.0 - smoothstep_quintic(u))
    dy_dx[mask] = -TARGET_Y * smoothstep_quintic_d1(u) / lc_return_length

    raw_d2 = -TARGET_Y * smoothstep_quintic_d2(u) / (lc_return_length ** 2)

    d2y_dx2[mask] = np.where(
        raw_d2 > 0.0,
        raw_d2 * return_counter_scale,
        raw_d2
    )

    return y, dy_dx, d2y_dx2, out_counter_scale, return_counter_scale


# ============================================================
# SIMULATION
# ============================================================

def simulate_overtake(lc_out_length, lc_return_length, start_gap, return_gap,
                      ego_speed, obstacle_speed):

    _, _, _, x4, _ = phase_points(
        lc_out_length,
        lc_return_length,
        start_gap,
        return_gap,
        ego_speed,
        obstacle_speed
    )

    x = np.arange(0.0, x4 + 25.0, ego_speed * DT)
    t = x / ego_speed

    y, dy_dx, d2y_dx2, out_counter_scale, return_counter_scale = path_profile(
        x,
        lc_out_length,
        lc_return_length,
        start_gap,
        return_gap,
        ego_speed,
        obstacle_speed
    )

    psi = np.arctan(dy_dx)
    kappa = d2y_dx2 / ((1.0 + dy_dx**2) ** 1.5)

    delta = np.arctan(L * kappa)
    ay = ego_speed**2 * kappa

    obs_x = obstacle_x_at_time(t, obstacle_speed)
    ped_x = np.full_like(t, PEDESTRIAN_X)
    ped_y = pedestrian_y_at_time(t)

    return (
        x,
        y,
        psi,
        delta,
        ay,
        t,
        obs_x,
        ped_x,
        ped_y,
        out_counter_scale,
        return_counter_scale
    )


# ============================================================
# CLEARANCE CHECKS
# ============================================================

def min_obstacle_clearance(x, y, obs_x):
    inflated_half_length = (OBS_LENGTH + EGO_LENGTH) / 2.0
    inflated_half_width = (OBS_WIDTH + EGO_WIDTH) / 2.0

    dx = np.abs(x - obs_x) - inflated_half_length
    dy = np.abs(y - OBSTACLE_Y) - inflated_half_width

    outside = np.sqrt(np.maximum(dx, 0.0)**2 + np.maximum(dy, 0.0)**2)
    inside = np.minimum(np.maximum(dx, dy), 0.0)

    return np.min(outside + inside)



def ego_rectangle_to_pedestrian_clearance(ego_x, ego_y, ped_x, ped_y):
    """
    Distance from pedestrian center to the ego vehicle rectangular body.
    If clearance >= pedestrian safety radius, ego body is outside safety zone.
    """

    dx = np.maximum(np.abs(ego_x - ped_x) - EGO_LENGTH / 2.0, 0.0)
    dy = np.maximum(np.abs(ego_y - ped_y) - EGO_WIDTH / 2.0, 0.0)

    return np.sqrt(dx**2 + dy**2)


def future_ego_body_clearance_after_index(x, y, time, ped_x, ped_y, start_index):
    """
    Predict future ego-rectangle vs pedestrian-safety-circle clearance
    from the decision index onward.

    Positive margin = ego remains outside pedestrian safety radius.
    Negative margin = ego body overlaps/cuts the pedestrian safety radius.
    """

    clearance = ego_rectangle_to_pedestrian_clearance(
        x[start_index:],
        y[start_index:],
        ped_x[start_index:],
        ped_y[start_index:]
    )

    margin = clearance - (PED_PREDICTION_SAFE_DISTANCE + PEDESTRIAN_RADIUS_EXTRA_BUFFER)

    return np.min(margin)


def future_pedestrian_clearance_after_x2(x, y, ped_x, ped_y, x2):
    decision_index = np.argmin(np.abs(x - x2))

    future_dist = np.sqrt(
        (x[decision_index:] - ped_x[decision_index:])**2
        + (y[decision_index:] - ped_y[decision_index:])**2
    )

    body_margin = future_ego_body_clearance_after_index(
        x,
        y,
        np.zeros_like(x),
        ped_x,
        ped_y,
        decision_index
    )

    return np.min(future_dist), decision_index, body_margin


def get_main_counter_peaks(x, ay, x1, x2, x3, x4):
    out_mask = (x >= x1) & (x <= x2)
    out_ay = ay[out_mask]

    if len(out_ay) > 0:
        out_main = np.max(out_ay)
        out_counter = np.min(out_ay)
    else:
        out_main = 0.0
        out_counter = 0.0

    return_mask = (x >= x3) & (x <= x4)
    return_ay = ay[return_mask]

    if len(return_ay) > 0:
        return_main = np.min(return_ay)
        return_counter = np.max(return_ay)
    else:
        return_main = 0.0
        return_counter = 0.0

    return out_main, out_counter, return_main, return_counter



# ============================================================
# SAFE STOP AND SAFE CONTINUE DECISION
# ============================================================

def build_brake_segment(best, brake_index):
    v0 = best["ego_speed"]
    t0 = best["time"][brake_index]
    x0 = best["x"][brake_index]
    y0 = best["y"][brake_index]
    psi0 = best["psi"][brake_index]

    t_brake_local = np.arange(DT, v0 / MAX_BRAKE_DECEL + DT, DT)
    v_brake = np.maximum(v0 - MAX_BRAKE_DECEL * t_brake_local, 0.0)
    brake_distance = np.cumsum(v_brake * DT)

    x_brake = x0 + brake_distance
    y_brake = np.full_like(x_brake, y0)
    psi_brake = np.full_like(x_brake, psi0)
    time_brake = t0 + t_brake_local

    ax_brake = np.where(v_brake > 0.0, -MAX_BRAKE_DECEL, 0.0)
    ay_brake = np.zeros_like(t_brake_local)
    delta_brake = np.zeros_like(t_brake_local)

    return x_brake, y_brake, psi_brake, time_brake, v_brake, ax_brake, ay_brake, delta_brake


def check_ego_body_outside_ped_radius(x_path, y_path, time_path):
    ped_x_path = np.full_like(time_path, PEDESTRIAN_X)
    ped_y_path = pedestrian_y_at_time(time_path)

    clearance = ego_rectangle_to_pedestrian_clearance(
        x_path,
        y_path,
        ped_x_path,
        ped_y_path
    )

    margin = clearance - (PED_PREDICTION_SAFE_DISTANCE + PEDESTRIAN_RADIUS_EXTRA_BUFFER)
    return np.min(margin)


def find_safe_brake_start_index(best, requested_index):
    """
    Move brake start earlier if needed so the ego body does not enter the
    pedestrian safety radius before/during braking and waiting.
    """

    requested_index = int(requested_index)

    for candidate_index in range(requested_index, -1, -1):
        x_brake, y_brake, _, time_brake, _, _, _, _ = build_brake_segment(best, candidate_index)

        stop_x = x_brake[-1]
        stop_y = y_brake[-1]
        stop_time = time_brake[-1]

        # Temporarily wait a long enough time. The final continue decision
        # will separately check safety before moving again.
        wait_times = np.arange(stop_time, stop_time + 30.0, DT)
        x_wait = np.full_like(wait_times, stop_x)
        y_wait = np.full_like(wait_times, stop_y)

        x_check = np.concatenate([best["x"][:candidate_index + 1], x_brake, x_wait])
        y_check = np.concatenate([best["y"][:candidate_index + 1], y_brake, y_wait])
        time_check = np.concatenate([best["time"][:candidate_index + 1], time_brake, wait_times])

        min_margin = check_ego_body_outside_ped_radius(x_check, y_check, time_check)

        if min_margin >= 0.0:
            return candidate_index, True, min_margin

    # If no perfectly safe braking index exists, brake from the start.
    x_brake, y_brake, _, time_brake, _, _, _, _ = build_brake_segment(best, 0)
    x_check = np.concatenate([best["x"][:1], x_brake])
    y_check = np.concatenate([best["y"][:1], y_brake])
    time_check = np.concatenate([best["time"][:1], time_brake])
    min_margin = check_ego_body_outside_ped_radius(x_check, y_check, time_check)

    return 0, False, min_margin


def build_continue_candidate(best, i0, stop_x, stop_y, continue_start_time):
    """
    Builds the future continue path and timing from stop position.
    This does not move the car unless the predicted clearance is safe.
    """

    original_remaining_x = best["x"][i0 + 1:]
    original_remaining_y = best["y"][i0 + 1:]

    if len(original_remaining_x) == 0:
        return (
            np.array([]), np.array([]), np.array([]), np.array([]),
            np.array([]), np.array([]), np.array([]), np.array([])
        )

    path_s = original_remaining_x - original_remaining_x[0]
    continue_x = stop_x + path_s
    continue_y = original_remaining_y.copy()

    dx_path = np.gradient(continue_x)
    dy_path = np.gradient(continue_y)
    continue_psi = np.arctan2(dy_path, dx_path)

    v0 = best["ego_speed"]

    continue_time = [continue_start_time]
    continue_speed = [0.0]
    continue_ax = [ACCEL_AFTER_WAIT]
    continue_ay = [0.0]
    continue_delta = [0.0]

    current_time = continue_start_time
    current_speed = 0.0

    for k in range(1, len(continue_x)):
        ds = continue_x[k] - continue_x[k - 1]
        current_speed = min(current_speed + ACCEL_AFTER_WAIT * DT, v0)

        if current_speed < 1e-6:
            dt_step = DT
        else:
            dt_step = max(ds / current_speed, DT)

        current_time += dt_step

        continue_time.append(current_time)
        continue_speed.append(current_speed)
        continue_ax.append(ACCEL_AFTER_WAIT if current_speed < v0 else 0.0)

        src_idx = min(i0 + 1 + k, len(best["ay"]) - 1)
        continue_ay.append(best["ay"][src_idx])
        continue_delta.append(best["delta"][src_idx])

    return (
        continue_x,
        continue_y,
        continue_psi,
        np.array(continue_time),
        np.array(continue_speed),
        np.array(continue_ax),
        np.array(continue_ay),
        np.array(continue_delta)
    )


def find_safe_continue_time(best, i0, stop_x, stop_y, stop_time):
    """
    This is the important fix:
    Ego is allowed to continue/overtake ONLY when the predicted future
    ego body remains outside the pedestrian safety radius for the complete
    remaining trajectory.
    """

    t_candidate = stop_time

    while t_candidate - stop_time <= 60.0:

        # New rule:
        # Do not continue overtaking in the adjacent lane until the pedestrian
        # has moved beyond the crossing endpoint by at least the safety radius.
        pedestrian_clear_condition = pedestrian_y_at_time(t_candidate) >= PEDESTRIAN_CLEAR_Y

        if not pedestrian_clear_condition:
            t_candidate += DT
            continue

        candidate = build_continue_candidate(best, i0, stop_x, stop_y, t_candidate)

        continue_x, continue_y, _, continue_time, _, _, _, _ = candidate

        if len(continue_x) == 0:
            return t_candidate, candidate, True, 999.0

        min_margin = check_ego_body_outside_ped_radius(
            continue_x,
            continue_y,
            continue_time
        )

        if min_margin >= 0.0:
            return t_candidate, candidate, True, min_margin

        t_candidate += DT

    # Fallback if no safe continue time is found within 60 s.
    candidate = build_continue_candidate(best, i0, stop_x, stop_y, t_candidate)
    continue_x, continue_y, _, continue_time, _, _, _, _ = candidate

    if len(continue_x) > 0:
        min_margin = check_ego_body_outside_ped_radius(
            continue_x,
            continue_y,
            continue_time
        )
    else:
        min_margin = 999.0

    return t_candidate, candidate, False, min_margin

# ============================================================
# BRAKE / WAIT / CONTINUE SIMULATION
# ============================================================

def create_brake_after_lane_change_result(best):
    """
    Scenario 3 behavior:
    1. Follow selected path until decision point.
    2. If overtake would cut pedestrian safety radius, brake earlier if required.
    3. Wait.
    4. Continue ONLY after predicting that the complete remaining path stays
       outside the pedestrian safety radius.
    """

    requested_i0 = best["decision_index"]
    i0, safe_brake_possible, brake_margin = find_safe_brake_start_index(best, requested_i0)

    x_before = best["x"][:i0 + 1]
    y_before = best["y"][:i0 + 1]
    psi_before = best["psi"][:i0 + 1]
    time_before = best["time"][:i0 + 1]
    ay_before = best["ay"][:i0 + 1]
    delta_before = best["delta"][:i0 + 1]

    t0 = best["time"][i0]
    x0 = best["x"][i0]
    y0 = best["y"][i0]
    v0 = best["ego_speed"]

    (
        x_brake,
        y_brake,
        psi_brake,
        time_brake,
        v_brake,
        ax_brake,
        ay_brake,
        delta_brake
    ) = build_brake_segment(best, i0)

    stop_x = x_brake[-1]
    stop_y = y_brake[-1]
    stop_time = time_brake[-1]

    (
        safe_continue_time,
        continue_candidate,
        safe_continue_possible,
        continue_margin
    ) = find_safe_continue_time(best, i0, stop_x, stop_y, stop_time)

    (
        continue_x,
        continue_y,
        continue_psi,
        continue_time,
        continue_speed,
        continue_ax,
        continue_ay,
        continue_delta
    ) = continue_candidate

    # Actual wait interval: from stop time until safe continue decision time.
    wait_times = np.arange(stop_time, safe_continue_time, DT)

    x_wait = np.full_like(wait_times, stop_x)
    y_wait = np.full_like(wait_times, stop_y)
    psi_wait = np.full_like(wait_times, psi_brake[-1])

    speed_wait = np.zeros_like(wait_times)
    ax_wait = np.zeros_like(wait_times)
    ay_wait = np.zeros_like(wait_times)
    delta_wait = np.zeros_like(wait_times)

    # Combine all phases
    x_full = np.concatenate([x_before, x_brake, x_wait, continue_x])
    y_full = np.concatenate([y_before, y_brake, y_wait, continue_y])
    psi_full = np.concatenate([psi_before, psi_brake, psi_wait, continue_psi])
    time_full = np.concatenate([time_before, time_brake, wait_times, continue_time])

    speed_before = np.full_like(time_before, v0)
    ax_before = np.zeros_like(time_before)

    speed_full = np.concatenate([speed_before, v_brake, speed_wait, continue_speed])
    ax_full = np.concatenate([ax_before, ax_brake, ax_wait, continue_ax])
    ay_full = np.concatenate([ay_before, ay_brake, ay_wait, continue_ay])
    delta_full = np.concatenate([delta_before, delta_brake, delta_wait, continue_delta])

    obs_x = obstacle_x_at_time(time_full, best["obstacle_speed"])
    ped_x = np.full_like(time_full, PEDESTRIAN_X)
    ped_y = pedestrian_y_at_time(time_full)

    final_margin = check_ego_body_outside_ped_radius(x_full, y_full, time_full)

    return {
        "mode": "BRAKE_WAIT_UNTIL_SAFE_THEN_OVERTAKE",
        "ego_speed": v0,
        "ego_speed_initial": v0,
        "braking_decel": MAX_BRAKE_DECEL,
        "decision_time": t0,
        "decision_x": x0,
        "decision_y": y0,
        "stop_x": stop_x,
        "stop_y": stop_y,
        "wait_start_time": stop_time,
        "wait_end_time": safe_continue_time,
        "pedestrian_clear_y_required": PEDESTRIAN_CLEAR_Y,
        "pedestrian_y_at_continue": pedestrian_y_at_time(safe_continue_time),
        "safe_brake_possible": safe_brake_possible,
        "safe_continue_possible": safe_continue_possible,
        "brake_margin": brake_margin,
        "continue_margin": continue_margin,
        "final_pedestrian_radius_margin": final_margin,
        "requested_decision_index": requested_i0,
        "actual_brake_index": i0,
        "x": x_full,
        "y": y_full,
        "psi": psi_full,
        "time": time_full,
        "speed": speed_full,
        "ax": ax_full,
        "ay": ay_full,
        "delta": delta_full,
        "obs_x": obs_x,
        "ped_x": ped_x,
        "ped_y": ped_y,
        "future_ped_clearance": best["future_ped_clearance"],
        "pedestrian_body_margin": best["pedestrian_body_margin"],
        "obstacle_clearance": best["obstacle_clearance"],
        "x1": best["x1"],
        "x2": best["x2"],
        "x3": best["x3"],
        "x4": best["x4"],
        "out_main_ay": best["out_main_ay"],
        "out_counter_ay": best["out_counter_ay"],
        "return_main_ay": best["return_main_ay"],
        "return_counter_ay": best["return_counter_ay"],
        "out_counter_scale": best["out_counter_scale"],
        "return_counter_scale": best["return_counter_scale"],
        "selected_parameters": {
            "ego_speed": best["ego_speed"],
            "obstacle_speed": best["obstacle_speed"],
            "lc_out_length": best["lc_out_length"],
            "lc_return_length": best["lc_return_length"],
            "start_gap": best["start_gap"],
            "return_gap": best["return_gap"],
            "pass_length": best["pass_length"],
            "total_maneuver_length": best["total_maneuver_length"],
            "cost": best["cost"],
            "max_ay": best["max_ay"],
            "max_delta_deg": best["max_delta_deg"]
        }
    }


# ============================================================
# PLANNER
# ============================================================

def plan():
    lc_out_lengths = np.linspace(OUT_LENGTH_MIN, OUT_LENGTH_MAX, 6)
    lc_return_lengths = np.linspace(RETURN_LENGTH_MIN, RETURN_LENGTH_MAX, 6)

    start_gaps = np.linspace(START_GAP_MIN, START_GAP_MAX, 3)
    return_gaps = np.linspace(RETURN_GAP_MIN, RETURN_GAP_MAX, 3)

    feasible_results = []
    feasible_trajectories = []
    total_trajectories = 0

    rejected_obstacle = 0
    rejected_ay = 0
    rejected_delta = 0
    rejected_pass_length = 0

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
                                rejected_pass_length += 1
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
                                ped_x,
                                ped_y,
                                out_counter_scale,
                                return_counter_scale
                            ) = simulate_overtake(
                                lc_out_length,
                                lc_return_length,
                                start_gap,
                                return_gap,
                                ego_speed,
                                obstacle_speed
                            )

                            max_ay = np.max(np.abs(ay))
                            max_delta = np.max(np.abs(delta))
                            obstacle_clearance = min_obstacle_clearance(x, y, obs_x)

                            if max_ay > ay_max:
                                rejected_ay += 1
                                continue

                            if max_delta > delta_max:
                                rejected_delta += 1
                                continue

                            if obstacle_clearance < d_min:
                                rejected_obstacle += 1
                                continue

                            future_ped_clearance, decision_index, pedestrian_body_margin = future_pedestrian_clearance_after_x2(
                                x, y, ped_x, ped_y, x2
                            )

                            out_main, out_counter, return_main, return_counter = get_main_counter_peaks(
                                x, ay, x1, x2, x3, x4
                            )

                            total_maneuver_length = x4 - x1

                            cost = (
                                0.3 * np.mean(ay**2)
                                + 0.05 * total_maneuver_length
                                + 25.0 / (obstacle_clearance + 1e-3)
                                + 25.0 / (future_ped_clearance + 1e-3)
                                - 0.2 * ego_speed
                            )

                            feasible_trajectories.append({
                                "x": x,
                                "y": y
                            })

                            feasible_results.append({
                                "mode": "OVERTAKE_CANDIDATE",
                                "ego_speed": ego_speed,
                                "obstacle_speed": obstacle_speed,
                                "lc_out_length": lc_out_length,
                                "lc_return_length": lc_return_length,
                                "start_gap": start_gap,
                                "return_gap": return_gap,
                                "pass_length": pass_length,
                                "total_maneuver_length": total_maneuver_length,
                                "cost": cost,
                                "obstacle_clearance": obstacle_clearance,
                                "future_ped_clearance": future_ped_clearance,
                                "pedestrian_body_margin": pedestrian_body_margin,
                                "max_ay": max_ay,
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
                                "ped_x": ped_x,
                                "ped_y": ped_y,
                                "x1": x1,
                                "x2": x2,
                                "x3": x3,
                                "x4": x4,
                                "decision_index": decision_index
                            })

    feasible_results.sort(key=lambda r: r["cost"])

    rejection_summary = {
        "rejected_pass_length": rejected_pass_length,
        "rejected_ay": rejected_ay,
        "rejected_delta": rejected_delta,
        "rejected_obstacle": rejected_obstacle
    }

    if not feasible_results:
        raise RuntimeError("No geometrically feasible lane-change trajectory found.")

    best = feasible_results[0]

    if best["pedestrian_body_margin"] < 0.0:
        result = create_brake_after_lane_change_result(best)
    else:
        best["mode"] = "CONTINUE_OVERTAKE"
        best["selected_parameters"] = {
            "ego_speed": best["ego_speed"],
            "obstacle_speed": best["obstacle_speed"],
            "lc_out_length": best["lc_out_length"],
            "lc_return_length": best["lc_return_length"],
            "start_gap": best["start_gap"],
            "return_gap": best["return_gap"],
            "pass_length": best["pass_length"],
            "total_maneuver_length": best["total_maneuver_length"],
            "cost": best["cost"],
            "max_ay": best["max_ay"],
            "max_delta_deg": best["max_delta_deg"]
        }
        result = best

    return total_trajectories, feasible_results, feasible_trajectories, result, rejection_summary


# ============================================================
# PLOTS: ONLY THREE OUTPUTS
# ============================================================

def plot_trajectory(result, feasible_trajectories):
    fig, ax = plt.subplots(figsize=(14, 6))

    for idx, traj in enumerate(feasible_trajectories[:MAX_PLOT_TRAJECTORIES]):
        ax.plot(
            traj["x"],
            traj["y"],
            color="blue",
            alpha=0.10,
            linewidth=1,
            label="Feasible trajectories" if idx == 0 else None
        )

    ax.plot(
        result["x"],
        result["y"],
        color="red",
        linewidth=3,
        label="Selected optimal trajectory"
    )

    ax.plot(
        result["ped_x"],
        result["ped_y"],
        color="green",
        linewidth=2,
        label="Pedestrian path"
    )

    ax.axhline(0.0, color="black", linewidth=1, label="Original lane")
    ax.axhline(LANE_W, color="black", linestyle="--", linewidth=1, label="Adjacent lane")

    ax.axvline(
        PEDESTRIAN_X,
        color="green",
        linestyle=":",
        linewidth=2,
        label="Pedestrian crossing x"
    )

    ax.axhline(
        PEDESTRIAN_CLEAR_Y,
        color="green",
        linestyle=":",
        linewidth=1,
        label="Pedestrian clear y = endpoint + safety radius"
    )

    decision_x = result.get("decision_x", result.get("x2", None))
    if decision_x is not None:
        ax.axvline(
            decision_x,
            color="purple",
            linestyle=":",
            linewidth=2,
            label="Decision / brake point"
        )

    obs_rect = Rectangle(
        (OBSTACLE_X0 - OBS_LENGTH / 2.0, OBSTACLE_Y - OBS_WIDTH / 2.0),
        OBS_LENGTH,
        OBS_WIDTH,
        linewidth=2,
        edgecolor="black",
        facecolor="gray",
        alpha=0.65,
        label="Obstacle vehicle"
    )

    ped_safe = Circle(
        (PEDESTRIAN_X, PEDESTRIAN_Y_START),
        PED_PREDICTION_SAFE_DISTANCE,
        color="green",
        alpha=0.15,
        label="Pedestrian safety radius"
    )

    ax.add_patch(obs_rect)
    ax.add_patch(ped_safe)

    ego_rect = Rectangle(
        (0, 0),
        EGO_LENGTH,
        EGO_WIDTH,
        linewidth=2,
        edgecolor="red",
        facecolor="red",
        alpha=0.75
    )

    ped_circle = Circle(
        (PEDESTRIAN_X, PEDESTRIAN_Y_START),
        PEDESTRIAN_RADIUS,
        color="green",
        alpha=0.9
    )

    ax.add_patch(ego_rect)
    ax.add_patch(ped_circle)

    text_box = ax.text(
        0.02,
        0.77,
        "",
        transform=ax.transAxes,
        fontsize=10,
        bbox=dict(facecolor="white", alpha=0.75)
    )

    ax.set_xlim(0, max(max(result["x"]), PEDESTRIAN_X) + 10)
    ax.set_ylim(-30, 30)
    ax.set_xlabel("x position [m]")
    ax.set_ylabel("y position [m]")
    ax.set_title("Trajectory Plot: Brake/Wait Until Full Overtake Path Is Outside Pedestrian Radius")
    ax.grid(True)
    ax.legend(loc="upper right")

    # Equal-time animation frames.
    # This prevents the pedestrian from visually speeding up after ego braking/waiting.
    ANIMATION_SPEEDUP = 3      # 2, 3, 4 or 5
    animation_times = np.arange(
    result["time"][0],
    result["time"][-1],
    DT * ANIMATION_SPEEDUP
)
    frames = range(len(animation_times))

    def update(frame_index):
        current_time = animation_times[frame_index]

        # Ego follows nearest available trajectory sample.
        idx = np.argmin(np.abs(result["time"] - current_time))

        ego_x_now = result["x"][idx]
        ego_y_now = result["y"][idx]

        # Pedestrian is calculated directly from real time.
        # Therefore pedestrian speed remains constant until PEDESTRIAN_Y_END.
        ped_x_now = PEDESTRIAN_X
        ped_y_now = pedestrian_y_at_time(current_time)

        ego_rect.set_xy(
            (
                ego_x_now - EGO_LENGTH / 2.0,
                ego_y_now - EGO_WIDTH / 2.0
            )
        )

        ped_circle.center = (ped_x_now, ped_y_now)
        ped_safe.center = (ped_x_now, ped_y_now)

        speed = result["speed"][idx] if "speed" in result else result["ego_speed"]

        dist_to_ped = np.sqrt(
            (ego_x_now - ped_x_now)**2
            + (ego_y_now - ped_y_now)**2
        )

        text_box.set_text(
            f"Time: {current_time:.2f} s\n"
            f"Ego speed: {speed * 3.6:.1f} km/h\n"
            f"Mode: {result['mode']}\n"
            f"Future pedestrian clearance: {result['future_ped_clearance']:.2f} m\n"
            f"Distance to pedestrian: {dist_to_ped:.2f} m\n"
            f"Ped clear y required: {PEDESTRIAN_CLEAR_Y:.2f} m"
        )

        return ego_rect, ped_circle, ped_safe, text_box

    ani = FuncAnimation(
        fig,
        update,
        frames=frames,
        interval=int(DT * 1000),
        blit=True,
        repeat=True
    )

    plt.show()


def phase_time(result, x_value):
    return result["time"][np.argmin(np.abs(result["x"] - x_value))]


def plot_lateral_acceleration(result):
    plt.figure(figsize=(12, 5))

    plt.plot(
        result["time"],
        result["ay"],
        linewidth=2,
        label="Lateral acceleration"
    )

    plt.axhline(ay_max, linestyle="--", label="ay limit")
    plt.axhline(-ay_max, linestyle="--", label="-ay limit")
    plt.axhline(0.0, color="black", linewidth=1)

    for xpos in [result["x1"], result["x2"], result["x3"], result["x4"]]:
        plt.axvline(
            phase_time(result, xpos),
            color="gray",
            linestyle=":",
            linewidth=1
        )

    plt.xlabel("Time [s]")
    plt.ylabel("Lateral acceleration [m/s²]")
    plt.title("Lateral Acceleration with Automatically Scaled Counter-Steering")
    plt.grid(True)
    plt.legend()
    plt.show()


def plot_steering_angle(result):
    delta_deg = np.rad2deg(result["delta"])

    plt.figure(figsize=(12, 5))

    plt.plot(
        result["time"],
        delta_deg,
        linewidth=2,
        label="Steering angle"
    )

    plt.axhline(np.rad2deg(delta_max), linestyle="--", label="maximum steering limit")
    plt.axhline(-np.rad2deg(delta_max), linestyle="--", label="-maximum steering limit")
    plt.axhline(0.0, color="black", linewidth=1)

    for xpos in [result["x1"], result["x2"], result["x3"], result["x4"]]:
        plt.axvline(
            phase_time(result, xpos),
            color="gray",
            linestyle=":",
            linewidth=1
        )

    plt.xlabel("Time [s]")
    plt.ylabel("Steering angle [deg]")
    plt.title("Steering Angle with Automatically Scaled Counter-Steering")
    plt.grid(True)
    plt.legend()
    plt.show()


# ============================================================
# TERMINAL OUTPUT
# ============================================================

def print_terminal_summary(total, feasible_results, result, rejection_summary):
    print("\n========== SCENARIO 3 WITH SCENARIO-2 COUNTER-STEERING ==========")
    print(f"Total trajectories generated: {total}")
    print(f"Feasible geometric trajectories: {len(feasible_results)}")

    print("\n========== REJECTION SUMMARY ==========")
    print(f"Rejected by pass length: {rejection_summary['rejected_pass_length']}")
    print(f"Rejected by lateral acceleration: {rejection_summary['rejected_ay']}")
    print(f"Rejected by steering angle: {rejection_summary['rejected_delta']}")
    print(f"Rejected by obstacle clearance: {rejection_summary['rejected_obstacle']}")

    print("\n========== SELECTED TRAJECTORY PARAMETERS ==========")
    params = result.get("selected_parameters", {})

    if params:
        print(f"Ego speed: {params['ego_speed']:.3f} m/s ({params['ego_speed'] * 3.6:.2f} km/h)")
        print(f"Obstacle speed: {params['obstacle_speed']:.3f} m/s")
        print(f"Lane-change out length: {params['lc_out_length']:.3f} m")
        print(f"Lane-change return length: {params['lc_return_length']:.3f} m")
        print(f"Start gap: {params['start_gap']:.3f} m")
        print(f"Return gap: {params['return_gap']:.3f} m")
        print(f"Pass length: {params['pass_length']:.3f} m")
        print(f"Total maneuver length: {params['total_maneuver_length']:.3f} m")
        print(f"Cost: {params['cost']:.3f}")
        print(f"Max lateral acceleration: {params['max_ay']:.3f} m/s²")
        print(f"Max steering angle: {params['max_delta_deg']:.3f} deg")

    print("\n========== COUNTER-STEERING INFORMATION ==========")
    print(f"Outward main ay: {result.get('out_main_ay', np.nan):.4f} m/s²")
    print(f"Outward counter ay: {result.get('out_counter_ay', np.nan):.4f} m/s²")
    print(f"Return main ay: {result.get('return_main_ay', np.nan):.4f} m/s²")
    print(f"Return counter ay: {result.get('return_counter_ay', np.nan):.4f} m/s²")
    print(f"Outward counter scale: {result.get('out_counter_scale', np.nan):.3f}")
    print(f"Return counter scale: {result.get('return_counter_scale', np.nan):.3f}")

    print("\n========== SAFETY RESULTS ==========")
    print(f"Obstacle clearance: {result.get('obstacle_clearance', np.nan):.3f} m")
    print(f"Future pedestrian clearance: {result['future_ped_clearance']:.3f} m")
    print(f"Pedestrian safety threshold: {PED_PREDICTION_SAFE_DISTANCE:.3f} m")
    print(f"Predicted ego-body margin at original overtake decision: {result.get('pedestrian_body_margin', np.nan):.3f} m")
    print(f"Final ego-body margin outside pedestrian radius: {result.get('final_pedestrian_radius_margin', np.nan):.3f} m")

    print("\n========== DECISION ==========")
    print(f"Decision mode: {result['mode']}")

    if result["mode"] == "BRAKE_WAIT_UNTIL_SAFE_THEN_OVERTAKE":
        print(f"Decision time: {result['decision_time']:.3f} s")
        print(f"Decision x: {result['decision_x']:.3f} m")
        print(f"Decision y: {result['decision_y']:.3f} m")
        print(f"Stop x: {result['stop_x']:.3f} m")
        print(f"Stop y: {result['stop_y']:.3f} m")
        print(f"Wait start time: {result['wait_start_time']:.3f} s")
        print(f"Wait end time: {result['wait_end_time']:.3f} s")
        print(f"Waiting duration: {result['wait_end_time'] - result['wait_start_time']:.3f} s")
        print(f"Pedestrian clear-y required: {result.get('pedestrian_clear_y_required', np.nan):.3f} m")
        print(f"Pedestrian y at continue: {result.get('pedestrian_y_at_continue', np.nan):.3f} m")
        print(f"Brake deceleration: {result['braking_decel']:.3f} m/s²")
        print(f"Acceleration after wait: {ACCEL_AFTER_WAIT:.3f} m/s²")
        print(f"Safe brake possible: {result.get('safe_brake_possible')}")
        print(f"Safe continue possible: {result.get('safe_continue_possible')}")
        print(f"Brake-phase margin: {result.get('brake_margin', np.nan):.3f} m")
        print(f"Continue-phase margin: {result.get('continue_margin', np.nan):.3f} m")
        print(f"Final pedestrian-radius margin: {result.get('final_pedestrian_radius_margin', np.nan):.3f} m")
        print(f"Requested decision index: {result.get('requested_decision_index')}")
        print(f"Actual brake index used: {result.get('actual_brake_index')}")

    print("\n========== TOP 5 LOWEST-COST FEASIBLE TRAJECTORIES ==========")
    for idx, item in enumerate(feasible_results[:5], start=1):
        print(
            f"{idx}. cost={item['cost']:.3f}, "
            f"ego_speed={item['ego_speed']:.3f} m/s, "
            f"out_len={item['lc_out_length']:.2f} m, "
            f"return_len={item['lc_return_length']:.2f} m, "
            f"start_gap={item['start_gap']:.2f} m, "
            f"return_gap={item['return_gap']:.2f} m, "
            f"obs_clear={item['obstacle_clearance']:.3f} m, "
            f"ped_clear={item['future_ped_clearance']:.3f} m, "
            f"out_scale={item['out_counter_scale']:.3f}, "
            f"return_scale={item['return_counter_scale']:.3f}"
        )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    total, feasible_results, feasible_trajectories, result, rejection_summary = plan()

    print_terminal_summary(total, feasible_results, result, rejection_summary)

    plot_trajectory(result, feasible_trajectories)
    plot_lateral_acceleration(result)
    plot_steering_angle(result)
