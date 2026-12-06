# MICRO-452 – Thymio navigation project

A Thymio robot drives to a goal on a playground filmed by a webcam from above. It combines:

- **Computer vision**: ArUco markers give the playground, the Thymio pose and the goal; black shapes are the obstacles.
- **Global navigation**: A* path from the Thymio to the goal around the obstacles.
- **Filtering**: extended Kalman filter fusing the camera pose with the wheel odometry (keeps working when the camera is hidden).
- **Local navigation**: avoids unexpected obstacles with the proximity sensors, then rejoins the path.
- **Kidnapping**: when the robot is lifted (ground sensors = 0) it stops, and once put down it relocalizes and recomputes the path.

## Setup

```
pip install -r requirements.txt
```

- Python 3, a USB webcam above the playground, and **Thymio Suite** running (for `tdmclient`).
- Print the markers in `img/aruco/` (`DICT_6X6_250`): 0–3 at the playground corners (top-left, top-right, bottom-right, bottom-left), 4 on top of the Thymio (top edge towards the front), 5 on the goal.

## Run

Open **`report.ipynb`** and run the cells from top to bottom: choose the camera, put every marker in the frame, check the obstacles and the path, connect the Thymio, then start the run. In the OpenCV windows, `q` stops the run and `Esc` cancels the setup.

## Repository

| Path | Content |
|---|---|
| `report.ipynb` | full pipeline (main entry point) |
| `computer_vision/` | camera, ArUco detection, top view, poses, obstacles; constants in `constants.py` |
| `global_navigation/` | map, A* path planning and smoothing; settings in `config.py` |
| `engine/` | main loop (`runner.py`), Kalman filter (`filtering.py`), local navigation (`local_navigation.py`), Thymio I/O (`thymio.py`), run settings (`config.py`) |
| `img/` | ArUco markers to print and test images |