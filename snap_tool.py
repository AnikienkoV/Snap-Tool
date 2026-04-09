import threading
import time
import numpy as np
import cv2
import mss
import pyautogui
from pynput import mouse, keyboard

# Configuration defaults
DEFAULT_SNAP_RADIUS = 50
DEFAULT_FPS = 3
DEFAULT_ANALYSIS_SCALE = 1
DEFAULT_HOUGH_THRESH = 50
DEFAULT_MIN_LINE_LENGTH = 150
DEFAULT_MAX_LINE_GAP = 100
MAX_RADIUS = 300
WINDOW_NAME = "Snap Tool"
DISPLAY_WIDTH = 400
DISPLAY_HEIGHT = 300
DEBUG_SAVE_FRAMES = False

state = {
    "snap_enabled": True,
    "snap_radius": DEFAULT_SNAP_RADIUS,
    "target_fps": DEFAULT_FPS,
    "analysis_scale": DEFAULT_ANALYSIS_SCALE,
    "hough_thresh": DEFAULT_HOUGH_THRESH,
    "min_line_length": DEFAULT_MIN_LINE_LENGTH,
    "max_line_gap": DEFAULT_MAX_LINE_GAP,
    "running": True,
    "last_screenshot": None,
    "last_intersections": [],
    "last_analysis_time": 0.0,
    "cursor_pos": pyautogui.position(),
    "screen_size": pyautogui.size(),
}
state_lock = threading.Lock()

stop_event = threading.Event()


def clamp(value, min_value, max_value):
    return max(min_value, min(value, max_value))


def check_contrast(image, point, radius=5):
    x, y = point
    h, w = image.shape[:2]
    x1 = int(max(0, x - radius))
    y1 = int(max(0, y - radius))
    x2 = int(min(w, x + radius))
    y2 = int(min(h, y + radius))
    roi = image[y1:y2, x1:x2]
    if roi.size == 0:
        return 0
    laplacian_var = cv2.Laplacian(roi, cv2.CV_64F).var()
    return laplacian_var


def line_intersection(line1, line2):
    x1, y1, x2, y2 = line1
    x3, y3, x4, y4 = line2
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return None
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    return px, py


def angle_between_lines(line1, line2):
    x1, y1, x2, y2 = line1
    x3, y3, x4, y4 = line2
    dx1, dy1 = x2 - x1, y2 - y1
    dx2, dy2 = x4 - x3, y4 - y3
    mag1 = np.hypot(dx1, dy1)
    mag2 = np.hypot(dx2, dy2)
    if mag1 < 1e-6 or mag2 < 1e-6:
        return None
    dot = dx1 * dx2 + dy1 * dy2
    cos_angle = clamp(dot / (mag1 * mag2), -1.0, 1.0)
    angle = np.degrees(np.arccos(cos_angle))
    return min(angle, 180 - angle)


def detect_lines_and_intersections(image, monitor_offset):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    scaled = cv2.resize(gray, None, fx=state["analysis_scale"], fy=state["analysis_scale"], interpolation=cv2.INTER_LINEAR)
    blurred = cv2.GaussianBlur(scaled, (5, 5), 0)
    edges = cv2.Canny(blurred, 100, 200)
    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi/180, threshold=state["hough_thresh"], 
                            minLineLength=state["min_line_length"], maxLineGap=state["max_line_gap"])
    if lines is None:
        return []
    detected_lines = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        global_x1 = int(x1 / state["analysis_scale"] + monitor_offset[0])
        global_y1 = int(y1 / state["analysis_scale"] + monitor_offset[1])
        global_x2 = int(x2 / state["analysis_scale"] + monitor_offset[0])
        global_y2 = int(y2 / state["analysis_scale"] + monitor_offset[1])
        detected_lines.append((global_x1, global_y1, global_x2, global_y2))
    intersections = []
    for x1, y1, x2, y2 in detected_lines:
        intersections.append((x1, y1, 0))
        intersections.append((x2, y2, 0))
    return intersections


def screenshot_region(center_x, center_y):
    monitor = {"left": 0, "top": 0, "width": state["screen_size"].width, "height": state["screen_size"].height}
    with mss.mss() as sct:
        frame = np.array(sct.grab(monitor))
    return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR), (0, 0)


def on_scroll(x, y, dx, dy):
    with state_lock:
        current = state["snap_radius"]
        state["snap_radius"] = clamp(current + (15 if dy > 0 else -15), 10, MAX_RADIUS)
        print(f"Snap radius set to {state['snap_radius']}")


def on_move(x, y):
    with state_lock:
        state["cursor_pos"] = (x, y)


def on_press(key):
    if key == keyboard.Key.esc:
        stop_event.set()
        with state_lock:
            state["running"] = False
        return False
    elif key == keyboard.Key.pause:
        toggle_snap()


def toggle_snap():
    with state_lock:
        state["snap_enabled"] = not state["snap_enabled"]
        print("Snap enabled" if state["snap_enabled"] else "Snap disabled")


def create_control_window():
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 800, 700)
    cv2.createTrackbar("Snap radius", WINDOW_NAME, DEFAULT_SNAP_RADIUS, MAX_RADIUS, lambda v: None)
    cv2.createTrackbar("FPS", WINDOW_NAME, DEFAULT_FPS, 60, lambda v: None)
    cv2.createTrackbar("Scale", WINDOW_NAME, DEFAULT_ANALYSIS_SCALE, 3, lambda v: None)
    cv2.createTrackbar("Hough thresh", WINDOW_NAME, DEFAULT_HOUGH_THRESH, 200, lambda v: None)
    cv2.createTrackbar("Min line len", WINDOW_NAME, DEFAULT_MIN_LINE_LENGTH, 300, lambda v: None)
    cv2.createTrackbar("Max gap", WINDOW_NAME, DEFAULT_MAX_LINE_GAP, 100, lambda v: None)


def update_state_from_ui():
    with state_lock:
        state["snap_radius"] = clamp(cv2.getTrackbarPos("Snap radius", WINDOW_NAME), 10, MAX_RADIUS)
        state["target_fps"] = clamp(cv2.getTrackbarPos("FPS", WINDOW_NAME), 1, 60)
        state["analysis_scale"] = max(1, cv2.getTrackbarPos("Scale", WINDOW_NAME))
        state["hough_thresh"] = max(10, cv2.getTrackbarPos("Hough thresh", WINDOW_NAME))
        state["min_line_length"] = max(5, cv2.getTrackbarPos("Min line len", WINDOW_NAME))
        state["max_line_gap"] = max(1, cv2.getTrackbarPos("Max gap", WINDOW_NAME))


def draw_overlay(display_image, intersections, cursor_local, scale_x, scale_y):
    overlay = display_image.copy()
    for x, y, angle in intersections:
        rel_x = x * scale_x
        rel_y = y * scale_y
        if 0 <= rel_x < display_image.shape[1] and 0 <= rel_y < display_image.shape[0]:
            cv2.circle(overlay, (int(rel_x), int(rel_y)), 6, (0, 255, 255), 2)
    radius = int(state["snap_radius"] * scale_x)
    cv2.circle(overlay, cursor_local, radius, (0, 200, 0), 2)
    cv2.circle(overlay, cursor_local, 4, (0, 255, 0), -1)
    cv2.addWeighted(overlay, 0.6, display_image, 0.4, 0, display_image)
    return display_image


def select_best_snap(intersections, cursor_pos):
    best = None
    best_dist = float("inf")
    for x, y, angle in intersections:
        dist = np.hypot(cursor_pos[0] - x, cursor_pos[1] - y)
        if dist < best_dist and dist <= state["snap_radius"]:
            best_dist = dist
            best = (x, y)
    return best


def main_loop():
    create_control_window()
    prev_gray = None
    last_capture_time = 0.0
    cursor_x, cursor_y = state["cursor_pos"]

    while True:
        if stop_event.is_set():
            break
        update_state_from_ui()
        cursor_x, cursor_y = pyautogui.position()
        frame, monitor_offset = screenshot_region(cursor_x, cursor_y)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        intersections = state["last_intersections"]

        screen_w, screen_h = state["screen_size"]
        scale_x = DISPLAY_WIDTH / screen_w
        scale_y = DISPLAY_HEIGHT / screen_h

        if prev_gray is None or np.mean(np.abs(gray.astype(np.int16) - prev_gray.astype(np.int16))) > 1.0:
            intersections = detect_lines_and_intersections(frame, monitor_offset)
            with state_lock:
                state["last_intersections"] = intersections
            prev_gray = gray
            state["last_analysis_time"] = time.time()

        best_snap = select_best_snap(intersections, (cursor_x, cursor_y)) if state["snap_enabled"] else None
        if best_snap is not None:
            pyautogui.moveTo(best_snap[0], best_snap[1], duration=0.01)

        cursor_local = (int(cursor_x * scale_x), int(cursor_y * scale_y))
        display_image = cv2.resize(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
        debug_image = draw_overlay(display_image, intersections, cursor_local, scale_x, scale_y)

        text = [
            f"Snap: {'ON' if state['snap_enabled'] else 'OFF'}  Radius: {state['snap_radius']}",
            f"FPS: {state['target_fps']}  Scale: {state['analysis_scale']}  Lines:{len(intersections)}",
            "Scroll mouse wheel to change radius",
            "Space to pause/resume snap, Esc to exit",
        ]
        for idx, line in enumerate(text):
            cv2.putText(debug_image, line, (10, 25 + idx * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow(WINDOW_NAME, debug_image)
        if cv2.waitKey(1) == 27:
            break

        sleep_time = max(0.0, 1.0 / state["target_fps"] - (time.time() - last_capture_time))
        time.sleep(sleep_time)
        last_capture_time = time.time()

    cv2.destroyAllWindows()


def start_listeners():
    keyboard_listener = keyboard.Listener(on_press=on_press)
    hotkey_listener = keyboard.GlobalHotKeys({"<ctrl>+<alt>+s": toggle_snap})
    mouse_listener = mouse.Listener(on_move=on_move, on_scroll=on_scroll)
    keyboard_listener.start()
    hotkey_listener.start()
    mouse_listener.start()
    return keyboard_listener, hotkey_listener, mouse_listener


if __name__ == "__main__":
    print("Starting snap tool.")
    print("Press Esc to exit. Press Space to pause/resume snapping.")
    print("Move the cursor near line intersections to snap.")
    keyboard_listener, hotkey_listener, mouse_listener = start_listeners()
    try:
        main_loop()
    finally:
        stop_event.set()
        keyboard_listener.stop()
        hotkey_listener.stop()
        mouse_listener.stop()
        cv2.destroyAllWindows()
        print("Snap tool exited.")
