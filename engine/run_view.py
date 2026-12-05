"""Live multi-view window of the main loop (OpenCV, BGR).

Four panels in a 2 x 2 grid:
    1. raw camera image : detected ArUco markers and the playground outline
    2. top view          : runner.draw_run() without the global path: transformed image with the
                           poses and the Kalman uncertainty on top (runner.draw_uncertainty)
    3. top view          : runner.draw_run() with the global path and the target waypoint
    4. status            : state, motors, Kalman pose and uncertainty as text
"""

import cv2
import numpy as np

import computer_vision as vision


BLUE, GREEN, ORANGE, RED = (255, 0, 0), (0, 170, 0), (0, 200, 255), (0, 0, 255)
WHITE, BLACK = (255, 255, 255), (0, 0, 0)
MARKER_COLORS = {vision.THYMIO_ID: BLUE, vision.GOAL_ID: GREEN}


def _title(image, text):
    cv2.rectangle(image, (0, 0), (image.shape[1], 30), WHITE, -1)
    cv2.putText(image, text, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65, BLACK, 2, cv2.LINE_AA)


def draw_raw(camera_image, markers, transform, size):
    """Panel 1: camera image with the detected markers and the playground outline, turned by
    quarter turns so that ArUco 0 is at the top left (rotation found from the transform)."""
    if camera_image is None:
        return np.zeros((size[1], size[0], 3), np.uint8)
    shape = camera_image.shape
    outline, rotation = None, 0
    if transform is not None:
        width, height = size
        corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]]).reshape(-1, 1, 2)
        outline = cv2.perspectiveTransform(corners, np.linalg.inv(transform)).reshape(-1, 2)
        # outline corner i is where ArUco i is in the camera image
        rotation = vision.upright_rotation({i: point for i, point in enumerate(outline)}) or 0
    image = vision.rotate_image(camera_image, rotation).copy()
    if outline is not None:
        outline = vision.rotate_points(outline, rotation, shape)
        cv2.polylines(image, [np.round(outline).astype(np.int32)], True, RED, 3, cv2.LINE_AA)
    for marker_id, quad in (markers or {}).items():
        color = MARKER_COLORS.get(marker_id, ORANGE)
        quad = np.round(vision.rotate_points(np.asarray(quad).reshape(-1, 2), rotation, shape)).astype(np.int32)
        cv2.polylines(image, [quad], True, color, 4, cv2.LINE_AA)
        top_left = quad[np.argmin(quad.sum(axis=1))]
        cv2.putText(image, str(marker_id), (int(top_left[0]), int(top_left[1]) - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    1.2, color, 3, cv2.LINE_AA)
    return image


def screen_size(default=(1600, 900)):
    """(width, height) of the main screen in pixels (tkinter), or `default` if unknown."""
    try:
        import tkinter
        root = tkinter.Tk()
        root.withdraw()
        size = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
        return size if min(size) > 0 else default
    except Exception:
        return default


def _fit_into(panel, width, height, background=(40, 40, 40)):
    """Panel scaled to fit (width, height), keeping its proportions, centred on a background."""
    factor = min(width / panel.shape[1], height / panel.shape[0])
    new_size = (max(int(panel.shape[1] * factor), 1), max(int(panel.shape[0] * factor), 1))
    resized = cv2.resize(panel, new_size, interpolation=cv2.INTER_AREA)
    cell = np.full((height, width, 3), background, np.uint8)
    x, y = (width - new_size[0]) // 2, (height - new_size[1]) // 2
    cell[y:y + new_size[1], x:x + new_size[0]] = resized
    return cell


def compose(panels, titles, fit, columns=2, title_height=30):
    """Panels in a grid (`columns` per row), each in an equal cell with its title in a strip above,
    filling `fit` = (width, height)."""
    rows = -(-len(panels) // columns)
    cell_width = max(int(fit[0] // columns), 50)
    cell_height = max(int(fit[1] // rows) - title_height, 50)
    cells = []
    for panel, title in zip(panels, titles):
        strip = np.full((title_height, cell_width, 3), 255, np.uint8)
        _title(strip, title)
        cells.append(np.vstack([strip, _fit_into(panel, cell_width, cell_height)]))
    while len(cells) % columns:
        cells.append(np.full_like(cells[0], 40))
    return np.vstack([np.hstack(cells[i:i + columns]) for i in range(0, len(cells), columns)])


def with_blocked_area(warped, blocked, color=(0, 165, 255), alpha=0.35):
    """Copy of the top view with the planner's blocked cells tinted orange (as nav.draw_navigation)."""
    if blocked is None:
        return warped
    height, width = warped.shape[:2]
    mask = cv2.resize(np.asarray(blocked, np.uint8), (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)
    image = warped.copy()
    image[mask] = ((1 - alpha) * image[mask] + alpha * np.array(color)).astype(np.uint8)
    return image


def draw_info(lines, size):
    """Text panel (dark background), one entry of `lines` per line."""
    width, height = size
    image = np.full((height, width, 3), 30, np.uint8)
    font_scale = width / 1100
    step = int(48 * font_scale) + 8
    y = step
    for line in lines:
        cv2.putText(image, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, WHITE, 2, cv2.LINE_AA)
        y += step
    return image


def draw_views(camera_image, frame, transform, warped, scale, waypoints, log, camera_pose, estimate, covariance,
               target, state, goal_distance, kidnapped=False, note="", fit=(1600, 900), info=(), blocked=None):
    """The full live window, 2 x 2:
        1. raw camera            | 2. top view + Kalman uncertainty (runner.draw_run, no path)
        3. top view + global path | 4. status (`info` lines)
    fit: (width, height) the whole image must fit in (the window size).
    blocked: occupancy grid of the planner (grid["occupied"]): shown in orange on view 3, the area the
    robot centre must stay out of (the rest is the safe zone)."""
    from .runner import draw_run            # here: runner imports this module
    size = warped.shape[1::-1]
    markers = frame["markers"] if frame is not None else None
    note = f"{note} | q: stop" if note else "q: stop"
    panels = [draw_raw(camera_image, markers, transform, size),
              draw_run(warped, scale, waypoints, camera_pose, estimate, target, state, goal_distance, note,
                       P=covariance, max_width=None, show_path=False),
              draw_run(with_blocked_area(warped, blocked), scale, waypoints, camera_pose, estimate, target, state,
                       goal_distance, note, P=None, max_width=None, show_path=True),
              draw_info(list(info) or ["waiting for the first camera measurement"], size)]
    titles = ["1. Camera image" + ("" if camera_image is None else f" ({len(markers or {})} markers)"),
              "2. Top view + uncertainty", "3. Top view + global path + safe zone", "4. Status"]
    return compose(panels, titles, fit)


class LiveWindow:
    """Resizable OpenCV window. It opens at `fraction` of the screen; afterwards each image is
    drawn at the window's current size (drag the window edge to resize), so text stays sharp."""

    def __init__(self, name, fraction=0.9):
        self.name, self.fraction, self.opened = name, fraction, False

    def size(self):
        """(width, height) to draw the next image at."""
        if not self.opened:
            width, height = screen_size()
            return int(width * self.fraction), int(height * self.fraction)
        try:
            _, _, width, height = cv2.getWindowImageRect(self.name)
        except cv2.error:
            width = height = 0
        if width < 100 or height < 100:
            return self.last_size
        return width, height

    def show(self, image):
        """Show the image; True if 'q' was pressed or the window was closed."""
        if not self.opened:
            cv2.namedWindow(self.name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(self.name, image.shape[1], image.shape[0])
            self.opened = True
        self.last_size = image.shape[1], image.shape[0]
        cv2.imshow(self.name, image)
        key = cv2.waitKey(1) & 0xFF
        closed = cv2.getWindowProperty(self.name, cv2.WND_PROP_VISIBLE) < 1
        return key == ord("q") or closed

    def close(self):
        if self.opened:
            cv2.destroyWindow(self.name)
            cv2.waitKey(1)
            self.opened = False
