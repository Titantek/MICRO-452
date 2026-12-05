"""Live multi-view window of the main loop (OpenCV, BGR).

Two panels side by side:
    1. raw camera image : detected ArUco markers and the playground outline
    2. top view          : runner.draw_run() without the global path: transformed image with the
                           poses and the Kalman uncertainty on top (runner.draw_uncertainty)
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


def compose(panels, titles, fit, title_height=30):
    """Panels side by side at the same height, each with its title in a strip above it, as large
    as possible inside `fit` = (width, height)."""
    fit_width, fit_height = fit
    ratios = [p.shape[1] / p.shape[0] for p in panels]
    height = max(int(min(fit_height - title_height, fit_width / sum(ratios))), 50)
    columns = []
    for panel, ratio, title in zip(panels, ratios, titles):
        panel = cv2.resize(panel, (max(int(round(ratio * height)), 1), height), interpolation=cv2.INTER_AREA)
        strip = np.full((title_height, panel.shape[1], 3), 255, np.uint8)
        _title(strip, title)
        columns.append(np.vstack([strip, panel]))
    return np.hstack(columns)


def draw_views(camera_image, frame, transform, warped, scale, waypoints, log, camera_pose, estimate, covariance,
               target, state, goal_distance, kidnapped=False, note="", fit=(1600, 900)):
    """The full live window: raw camera | runner.draw_run() top view with the Kalman uncertainty.
    fit: (width, height) the whole image must fit in (the window size)."""
    from .runner import draw_run            # here: runner imports this module
    size = warped.shape[1::-1]
    markers = frame["markers"] if frame is not None else None
    note = f"{note} | q: stop" if note else "q: stop"
    panels = [draw_raw(camera_image, markers, transform, size),
              draw_run(warped, scale, waypoints, camera_pose, estimate, target, state, goal_distance, note,
                       P=covariance, max_width=None, show_path=False)]
    titles = ["1. Camera image" + ("" if camera_image is None else f" ({len(markers or {})} markers)"),
              "2. Top view + uncertainty"]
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
