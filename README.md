# Local Planning of Evasive Maneuvers for an Automated Vehicle

Python planner that finds a smooth, collision-free overtaking path around an obstacle in the ego lane. It checks every candidate path against vehicle limits and safety distances, then picks the best one with a cost function.

The planned trajectories were then tested in the **CARLA simulator** (videos below).

The project covers 3 scenarios:

| Script | Scenario | What the planner does |
|---|---|---|
| `Final_Code_Scenario_1.py` | Static vehicle ahead | Overtakes on the left lane and returns to the original lane |
| `Final_Code_Scenario_2.py` | Slow-moving vehicle ahead | Overtakes a moving vehicle; falls back to braking if no safe path exists |
| `Final_Code_Scenario_3.py` | Pedestrian crossing during overtake | Predicts the pedestrian's motion; brakes, waits and only continues when the rest of the path stays outside the pedestrian safety radius |

## Method

- **Path shape:** quintic (5th-order) smoothstep polynomials for the lane change out and back, with a straight passing phase in between.
- **Vehicle model:** kinematic bicycle model (wheelbase 1.686 m) to compute steering angle and lateral acceleration from path curvature.
- **Counter-steering:** the counter-steering part of each lane change is scaled automatically based on lane-change length, gap and speed.
- **Search:** grid of ego speeds, lane-change lengths, start gaps and return gaps.
- **Constraints:** max lateral acceleration (3.5–3.8 m/s²), max steering angle (25°), minimum clearance to the inflated obstacle (0.5 m).
- **Cost function:** lateral acceleration, maneuver length, clearance, gap error and speed.

## Requirements

- Python 3
- `numpy`
- `matplotlib` (Scenario 3 uses the `TkAgg` backend, so `tkinter` must be installed)

```bash
pip install numpy matplotlib
```

## How to run

```bash
python3 Final_Code_Scenario_1.py
python3 Final_Code_Scenario_2.py
python3 Final_Code_Scenario_3.py
```

Each script prints the selected trajectory and safety results in the terminal, then shows:

1. Trajectory plot (all feasible paths in blue, selected path in red; Scenarios 2 and 3 are animated)
2. Lateral acceleration over time
3. Steering angle over time

## CARLA simulation videos

The selected trajectories were driven in CARLA and recorded with 4 camera views (top view, ego front bumper, obstacle front bumper, chase camera).

- [Scenario 1: Static vehicle ahead](videos/scenario_1.mp4)
- [Scenario 2: Slow-moving vehicle ahead](videos/scenario_2.mp4)
- [Scenario 3: Pedestrian crossing during overtake](videos/scenario_3.mp4)

> The scripts in this repo are the trajectory planners. The CARLA script that runs the vehicles in the simulator is not included yet.
