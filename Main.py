import cv2
import numpy as np

# ===================== CONFIGURATION =====================
GRID_SQUARE_METERS = 1000
GRID_COUNT = 10
IMG_PATH = "fortnite map (1).jpg"
TEXT_MASK_COLOR = (30, 80, 30)

STORM_RADIUS_METERS = 3000
EDGE_LIMIT_METERS = 1880

EXACT_MAX_CENTERS = 250_000
CHUNK_SIZE = 100_000
MC_SAMPLES = 80_000

SIDE_PANEL_WIDTH = 430
PANEL_BG = (35, 35, 35)
PANEL_DIVIDER = (90, 90, 90)
PANEL_TEXT = (255, 255, 255)
PANEL_MUTED = (180, 180, 180)
PANEL_ACCENT = (180, 220, 255)
# =========================================================


# ===================== MAP / MASK UTILS =====================
def remove_text_regions(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 9))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cleaned = img.copy()

    for c in contours:
        area = cv2.contourArea(c)
        if 200 < area < 30000:
            x, y, w, h = cv2.boundingRect(c)
            center = (x + w // 2, y + h // 2)
            axes = (int(w * 0.7), int(h * 0.9))
            cv2.ellipse(cleaned, center, axes, 0, 0, 360, TEXT_MASK_COLOR, -1)

    return cleaned


def load_map_mask(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not load image at {image_path}")

    img = remove_text_regions(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    lower_green = np.array([25, 40, 40])
    upper_green = np.array([95, 255, 255])
    green_mask = cv2.inRange(hsv, lower_green, upper_green)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, kernel)

    lower_white = np.array([0, 0, 200])
    upper_white = np.array([180, 40, 255])
    white_mask = cv2.inRange(hsv, lower_white, upper_white)

    green_dilated = cv2.dilate(green_mask, kernel, iterations=2)
    white_inside_green = cv2.bitwise_and(white_mask, green_dilated)
    white_outside_green = cv2.subtract(white_mask, white_inside_green)

    playable_mask = np.ones_like(white_mask, np.uint8) * 255
    playable_mask[white_outside_green > 0] = 0

    overlay = img.copy()
    overlay[white_outside_green > 0] = (255, 0, 0)
    img = cv2.addWeighted(img, 0.85, overlay, 0.25, 0)

    return img, playable_mask


def precompute_distance(mask):
    mask_bin = (mask > 0).astype(np.uint8)
    dist = cv2.distanceTransform(mask_bin, cv2.DIST_L2, 5)
    border_coords = np.column_stack(np.where(mask_bin == 0))
    return dist, border_coords


def find_closest_border(y, x, border_coords):
    distances = np.sqrt((border_coords[:, 0] - y) ** 2 + (border_coords[:, 1] - x) ** 2)
    nearest_idx = np.argmin(distances)
    return tuple(border_coords[nearest_idx]), distances[nearest_idx]


def compute_meter_per_pixel(h, w):
    meter_per_pixel_x = (GRID_COUNT * GRID_SQUARE_METERS) / w
    meter_per_pixel_y = (GRID_COUNT * GRID_SQUARE_METERS) / h
    return (meter_per_pixel_x + meter_per_pixel_y) / 2


def pixel_to_meters(x, y, w, h):
    meters_x = (x / w) * (GRID_COUNT * GRID_SQUARE_METERS)
    meters_y = (y / h) * (GRID_COUNT * GRID_SQUARE_METERS)
    return meters_x, meters_y


# ===================== UI HELPERS =====================
def make_canvas_with_panel(img):
    h, w = img.shape[:2]
    canvas = np.zeros((h, w + SIDE_PANEL_WIDTH, 3), dtype=np.uint8)
    canvas[:, :w] = img
    canvas[:, w:] = PANEL_BG
    cv2.line(canvas, (w, 0), (w, h), PANEL_DIVIDER, 2)
    return canvas


def draw_button(img, x1, y1, x2, y2, text, active=False):
    bg = (85, 85, 85) if not active else (120, 120, 120)
    cv2.rectangle(img, (x1, y1), (x2, y2), bg, -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 255), 2)
    cv2.putText(img, text, (x1 + 12, y2 - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


def draw_panel_block(canvas, map_w, title, lines, start_y):
    x = map_w + 20
    y = start_y

    cv2.putText(canvas, title, (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, PANEL_ACCENT, 2)
    y += 22

    for line in lines:
        if line == "":
            y += 12
            continue
        cv2.putText(canvas, line, (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.56, PANEL_TEXT, 1)
        y += 22

    return y + 10


def point_in_rect(x, y, rect):
    x1, y1, x2, y2 = rect
    return x1 <= x <= x2 and y1 <= y <= y2


def show_menu():
    menu = np.zeros((430, 950, 3), dtype=np.uint8)
    cv2.putText(menu, "FORTNITE ZONE PROJECT", (40, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)

    cv2.putText(menu, "Press 1: DEMO OF GAME", (40, 160),
                cv2.FONT_HERSHEY_SIMPLEX, 1.05, (200, 255, 200), 3)
    cv2.putText(menu, "Press 2: PROBABILITIES OF GAME", (40, 230),
                cv2.FONT_HERSHEY_SIMPLEX, 1.05, (200, 200, 255), 3)

    cv2.putText(menu, "ESC: Quit", (40, 320),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.putText(menu, "Map stays on the left. Info panel stays on the right.",
                (40, 380), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (180, 180, 180), 2)

    win = "Main Menu"
    cv2.namedWindow(win)

    while True:
        cv2.imshow(win, menu)
        key = cv2.waitKey(30) & 0xFF

        if key == 27 or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            cv2.destroyWindow(win)
            return None
        if key == ord('1'):
            cv2.destroyWindow(win)
            return 1
        if key == ord('2'):
            cv2.destroyWindow(win)
            return 2


# ===================== MODE 1: DEMO =====================
class DemoState:
    def __init__(self, img, mask, dist, border_coords, meter_per_pixel):
        self.img_base = img
        self.mask = mask
        self.dist = dist
        self.border_coords = border_coords
        self.mpp = meter_per_pixel

        self.circles = []
        self.placing_circle_radius_m = STORM_RADIUS_METERS
        self.placing_circle_index = 0
        self.current_preview = None
        self.hover_xy = None
        self.last_message = "Click on the map to preview a circle."
        self.img_display = None

        self.redraw()

    def draw_map(self):
        out = self.img_base.copy()

        for c in self.circles:
            r = int(c['radius_px'])
            cv2.circle(out, c['center'], r, (255, 0, 255), 3)
            overlay = out.copy()
            cv2.circle(overlay, c['center'], r, (255, 0, 255), -1)
            out = cv2.addWeighted(overlay, 0.16, out, 0.84, 0)

        if self.current_preview is not None:
            cv2.circle(out, self.current_preview['center'],
                       int(self.current_preview['radius_px']), (0, 255, 0), 2)

        return out

    def redraw(self):
        map_view = self.draw_map()
        canvas = make_canvas_with_panel(map_view)
        h, w = self.img_base.shape[:2]

        lines_top = [
            f"Current circle #: {self.placing_circle_index + 1}",
            f"Preview radius: {self.placing_circle_radius_m:.0f} m",
            f"Saved circles: {len(self.circles)}",
            ""
        ]

        y = 35
        y = draw_panel_block(canvas, w, "DEMO / INFO", lines_top, y)

        if self.hover_xy is not None:
            hx, hy = self.hover_xy
            mx, my = pixel_to_meters(hx, hy, w, h)
            inside = self.mask[hy, hx] > 0
            hover_lines = [
                f"Hover X: {mx:.1f} m",
                f"Hover Y: {my:.1f} m",
                f"Status: {'INSIDE OUTLINE' if inside else 'OUTSIDE OUTLINE'}"
            ]
            y = draw_panel_block(canvas, w, "HOVER", hover_lines, y)

        if len(self.circles) > 0:
            saved_lines = [f"Circle {i+1}: {c['center']}" for i, c in enumerate(self.circles)]
            y = draw_panel_block(canvas, w, "SAVED CIRCLES", saved_lines, y)

        controls = [
            "Click = preview circle",
            "S = save preview",
            "ESC = back to menu"
        ]
        y = draw_panel_block(canvas, w, "CONTROLS", controls, y)

        msg_lines = [self.last_message]
        draw_panel_block(canvas, w, "STATUS", msg_lines, y)

        self.img_display = canvas


def demo_mouse_callback(event, x, y, flags, state: DemoState):
    map_h, map_w = state.img_base.shape[:2]
    inside_map = 0 <= x < map_w and 0 <= y < map_h

    if event == cv2.EVENT_MOUSEMOVE:
        state.hover_xy = (x, y) if inside_map else None
        state.redraw()
        return

    if event == cv2.EVENT_LBUTTONDOWN:
        if not inside_map:
            return
        if state.mask[y, x] == 0:
            state.last_message = "Clicked outside outline."
            state.current_preview = None
            state.redraw()
            return

        storm_radius_px = int(state.placing_circle_radius_m / state.mpp)

        if state.placing_circle_index == 0:
            (_, _), pixel_dist = find_closest_border(y, x, state.border_coords)
            distance_m = pixel_dist * state.mpp
            if distance_m <= EDGE_LIMIT_METERS:
                state.last_message = "ERROR: Midpoint too close to edge."
                state.current_preview = None
                state.redraw()
                print("\nERROR: Midpoint too close to edge.")
                return
        else:
            parent = state.circles[state.placing_circle_index - 1]
            center_parent = np.array(parent['center'], dtype=np.float32)
            click_pos = np.array([x, y], dtype=np.float32)
            inner_radius_px = float(state.placing_circle_radius_m / state.mpp)
            dist_center = float(np.linalg.norm(click_pos - center_parent))

            if dist_center + inner_radius_px > float(parent['radius_px']):
                state.last_message = "ERROR: Circle must stay inside previous circle."
                state.current_preview = None
                state.redraw()
                print("\nERROR: Circle placement invalid.")
                return

        state.current_preview = {'center': (x, y), 'radius_px': storm_radius_px}
        state.last_message = f"Preview circle at {(x, y)} radius {state.placing_circle_radius_m:.0f}m."
        state.redraw()
        print(f"\nPreview circle at ({x},{y}) with radius {state.placing_circle_radius_m:.0f} m.")


def run_demo_mode(img, mask, dist, border_coords, meter_per_pixel):
    state = DemoState(img, mask, dist, border_coords, meter_per_pixel)

    window_name = "DEMO OF GAME"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, demo_mouse_callback, state)

    print("\n=== DEMO MODE ===")
    print("Click to preview circle placement. Press 's' to save.")
    print("ESC or close window to return.\n")

    while True:
        cv2.imshow(window_name, state.img_display)
        key = cv2.waitKey(20) & 0xFF

        if key == 27 or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            break

        if key == ord('s'):
            if state.current_preview is not None:
                state.circles.append(state.current_preview)
                state.placing_circle_index += 1
                state.placing_circle_radius_m /= 2.0
                state.current_preview = None
                state.last_message = f"Saved circle {state.placing_circle_index}."
                state.redraw()
                print(f"Saved circle {state.placing_circle_index}.")
            else:
                state.last_message = "No preview circle to save."
                state.redraw()

    cv2.destroyWindow(window_name)


# ===================== MODE 2: PROBABILITY =====================
class ProbState:
    MODE_LANDING = "LANDING"
    MODE_CIRCLE = "CIRCLE"

    def __init__(self, img, mask, dist, border_coords, meter_per_pixel):
        self.img_base = img
        self.mask = mask
        self.dist = dist
        self.border_coords = border_coords
        self.mpp = meter_per_pixel

        self.circles = []
        self.preview_circle = None
        self.landing = None
        self.next_radius_m = STORM_RADIUS_METERS
        self.mode = self.MODE_LANDING
        self.hover_xy = None
        self.last_message = "Set a landing point first."

        self.playable_yx = np.column_stack(np.where(self.mask > 0))
        self.playable_count = int(self.playable_yx.shape[0])

        self.valid_centers_next = None
        self.valid_count_next = 0

        self.last_prob = None
        self.last_prob_details = ""

        h, w = img.shape[:2]
        panel_x = w + 20
        self.btn_landing = (panel_x, 20, panel_x + 140, 55)
        self.btn_circle = (panel_x + 150, 20, panel_x + 280, 55)

        self.img_display = None

        self.recompute_valid_centers_for_next()
        self.draw_all()

    def get_next_radius_px(self):
        return float(self.next_radius_m / self.mpp)

    def recompute_valid_centers_for_next(self):
        child_r_px = self.get_next_radius_px()

        if len(self.circles) == 0:
            min_edge_px = float(EDGE_LIMIT_METERS / self.mpp)
            valid = (self.mask > 0) & (self.dist >= min_edge_px)
            self.valid_centers_next = np.column_stack(np.where(valid))
            self.valid_count_next = int(self.valid_centers_next.shape[0])
            return

        parent = self.circles[-1]
        px_parent = float(parent['radius_px'])
        cx, cy = parent['center']

        max_center_dist = px_parent - child_r_px
        if max_center_dist <= 0:
            self.valid_centers_next = np.zeros((0, 2), dtype=np.int32)
            self.valid_count_next = 0
            return

        coords = self.playable_yx
        dy = coords[:, 0].astype(np.float32) - float(cy)
        dx = coords[:, 1].astype(np.float32) - float(cx)
        keep = (dx * dx + dy * dy) <= (max_center_dist * max_center_dist)

        self.valid_centers_next = coords[keep]
        self.valid_count_next = int(self.valid_centers_next.shape[0])

    def validate_circle_center_click(self, x, y):
        if self.mask[y, x] == 0:
            return False, "Clicked point is outside outline."

        child_r_px = self.get_next_radius_px()

        if len(self.circles) == 0:
            (_, _), pixel_dist = find_closest_border(y, x, self.border_coords)
            distance_m = float(pixel_dist * self.mpp)
            if distance_m <= EDGE_LIMIT_METERS:
                return False, "Circle 1 center too close to edge (1880m rule)."
            return True, ""

        parent = self.circles[-1]
        cx, cy = parent['center']
        parent_r = float(parent['radius_px'])

        dist_center = float(np.hypot(x - cx, y - cy))
        if dist_center + child_r_px > parent_r:
            return False, "Circle must stay fully inside previous circle."
        return True, ""

    def probability_landing_in_next_circle(self):
        if self.landing is None:
            return None, "Set a landing point first."

        lx, ly = self.landing
        if self.mask[ly, lx] == 0:
            return 0.0, "Landing point outside outline => prob = 0."

        centers = self.valid_centers_next
        n = self.valid_count_next
        if centers is None or n == 0:
            return None, "No valid centers for next circle."

        r_px = self.get_next_radius_px()
        r2 = r_px * r_px

        if n <= EXACT_MAX_CENTERS:
            inside = 0
            for i in range(0, n, CHUNK_SIZE):
                chunk = centers[i:i + CHUNK_SIZE]
                dy = chunk[:, 0].astype(np.int32) - ly
                dx = chunk[:, 1].astype(np.int32) - lx
                inside += int(np.count_nonzero((dx * dx + dy * dy) <= r2))
            return inside / n, f"Exact: {inside:,}/{n:,} valid centers cover landing."
        else:
            k = min(MC_SAMPLES, n)
            idx = np.random.randint(0, n, size=k)
            sample = centers[idx]
            dy = sample[:, 0].astype(np.int32) - ly
            dx = sample[:, 1].astype(np.int32) - lx
            inside = int(np.count_nonzero((dx * dx + dy * dy) <= r2))
            return inside / k, f"Monte Carlo: {inside:,}/{k:,} samples cover landing."

    def draw_map(self):
        map_view = self.img_base.copy()

        for c in self.circles:
            r = int(c['radius_px'])
            cv2.circle(map_view, c['center'], r, (255, 0, 255), 3)
            overlay = map_view.copy()
            cv2.circle(overlay, c['center'], r, (255, 0, 255), -1)
            map_view = cv2.addWeighted(overlay, 0.12, map_view, 0.88, 0)

        if self.preview_circle is not None:
            cv2.circle(map_view, self.preview_circle['center'],
                       int(self.preview_circle['radius_px']), (0, 255, 0), 2)

        if self.landing is not None:
            cv2.circle(map_view, self.landing, 7, (0, 255, 255), -1)

        return map_view

    def draw_all(self, error_text=None):
        map_view = self.draw_map()
        canvas = make_canvas_with_panel(map_view)
        h, w = self.img_base.shape[:2]

        draw_button(canvas, *self.btn_landing, "LANDING", active=(self.mode == self.MODE_LANDING))
        draw_button(canvas, *self.btn_circle, "CIRCLE", active=(self.mode == self.MODE_CIRCLE))

        next_idx = len(self.circles) + 1
        next_r_m = self.next_radius_m
        next_r_px = self.get_next_radius_px()

        y = 85
        y = draw_panel_block(canvas, w, "MODE / NEXT CIRCLE", [
            f"Mode: {self.mode}",
            f"Next circle #: {next_idx}",
            f"Next radius: {next_r_m:.0f} m ({next_r_px:.1f}px)",
            f"Valid next centers: {self.valid_count_next:,}"
        ], y)

        landing_line = str(self.landing) if self.landing is not None else "(not set)"
        y = draw_panel_block(canvas, w, "LANDING", [
            f"Landing point: {landing_line}"
        ], y)

        if self.last_prob is not None:
            y = draw_panel_block(canvas, w, "PROBABILITY", [
                f"P(landing in next circle): {self.last_prob * 100:.2f}%",
                self.last_prob_details
            ], y)

        if self.hover_xy is not None:
            hx, hy = self.hover_xy
            if 0 <= hx < w and 0 <= hy < h:
                mx, my = pixel_to_meters(hx, hy, w, h)
                inside = self.mask[hy, hx] > 0
                y = draw_panel_block(canvas, w, "HOVER", [
                    f"Hover X: {mx:.1f} m",
                    f"Hover Y: {my:.1f} m",
                    f"Status: {'INSIDE OUTLINE' if inside else 'OUTSIDE OUTLINE'}"
                ], y)

        if len(self.circles) > 0:
            saved_lines = [f"Circle {i+1}: {c['center']}" for i, c in enumerate(self.circles)]
            y = draw_panel_block(canvas, w, "SAVED CIRCLES", saved_lines, y)

        y = draw_panel_block(canvas, w, "CONTROLS", [
            "Click LANDING or press M",
            "Click CIRCLE then press S",
            "U = undo",
            "R = reset",
            "ESC = back to menu"
        ], y)

        status_lines = [self.last_message]
        if error_text:
            status_lines.append(f"ERROR: {error_text}")
        draw_panel_block(canvas, w, "STATUS", status_lines, y)

        self.img_display = canvas


def prob_mouse_callback(event, x, y, flags, state: ProbState):
    map_h, map_w = state.img_base.shape[:2]
    inside_map = 0 <= x < map_w and 0 <= y < map_h

    if event == cv2.EVENT_MOUSEMOVE:
        state.hover_xy = (x, y) if inside_map else None
        state.draw_all()
        return

    if event == cv2.EVENT_LBUTTONDOWN:
        if point_in_rect(x, y, state.btn_landing):
            state.mode = state.MODE_LANDING
            state.preview_circle = None
            state.last_message = "LANDING mode selected."
            state.draw_all()
            return

        if point_in_rect(x, y, state.btn_circle):
            state.mode = state.MODE_CIRCLE
            state.preview_circle = None
            state.last_message = "CIRCLE mode selected."
            state.draw_all()
            return

        if not inside_map:
            return

        if state.mode == state.MODE_LANDING:
            state.landing = (x, y)
            prob, details = state.probability_landing_in_next_circle()
            state.last_prob = prob
            state.last_prob_details = details
            state.last_message = f"Landing set to {state.landing}."
            state.draw_all()

            if prob is not None:
                print(f"\nLanding set to {state.landing} -> P(in next circle) ≈ {prob * 100:.2f}%")
            else:
                print(f"\nLanding set to {state.landing} -> {details}")
            return

        if state.mode == state.MODE_CIRCLE:
            ok, err = state.validate_circle_center_click(x, y)
            if not ok:
                state.preview_circle = None
                state.last_message = "Circle preview failed."
                state.draw_all(error_text=err)
                print(f"\nERROR: {err}")
                return

            r_px = state.get_next_radius_px()
            state.preview_circle = {'center': (x, y), 'radius_px': r_px}
            state.last_message = f"Preview next circle #{len(state.circles) + 1} at {(x, y)}."
            state.draw_all()
            print(f"\nPreview next circle #{len(state.circles)+1} at {(x, y)} radius={state.next_radius_m:.0f}m")


def run_prob_mode(img, mask, dist, border_coords, meter_per_pixel):
    state = ProbState(img, mask, dist, border_coords, meter_per_pixel)

    window_name = "PROBABILITIES OF GAME"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, prob_mouse_callback, state)

    print("\n=== PROBABILITY MODE ===")
    print("LANDING mode: click to set landing point.")
    print("CIRCLE mode: click to preview next circle, press S to save it.")
    print("ESC or close window to return.\n")

    while True:
        cv2.imshow(window_name, state.img_display)
        key = cv2.waitKey(20) & 0xFF

        if key == 27 or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            break

        if key == ord('m'):
            state.mode = state.MODE_CIRCLE if state.mode == state.MODE_LANDING else state.MODE_LANDING
            state.preview_circle = None
            state.last_message = f"Mode switched to {state.mode}."
            state.draw_all()

        if key == ord('r'):
            state.circles = []
            state.preview_circle = None
            state.landing = None
            state.next_radius_m = STORM_RADIUS_METERS
            state.last_prob = None
            state.last_prob_details = ""
            state.last_message = "Reset circles and landing."
            state.recompute_valid_centers_for_next()
            state.draw_all()
            print("\nReset circles + landing.")

        if key == ord('u'):
            if len(state.circles) > 0:
                state.circles.pop()
                state.next_radius_m *= 2.0
                state.preview_circle = None
                state.recompute_valid_centers_for_next()

                if state.landing is not None:
                    prob, details = state.probability_landing_in_next_circle()
                    state.last_prob = prob
                    state.last_prob_details = details

                state.last_message = "Undid last circle."
                state.draw_all()
                print("\nUndo last circle.")
            else:
                state.last_message = "No circles to undo."
                state.draw_all()
                print("\nNo circles to undo.")

        if key == ord('s'):
            if state.preview_circle is not None:
                state.circles.append(state.preview_circle)
                state.preview_circle = None
                state.next_radius_m /= 2.0
                state.recompute_valid_centers_for_next()

                if state.landing is not None:
                    prob, details = state.probability_landing_in_next_circle()
                    state.last_prob = prob
                    state.last_prob_details = details

                state.last_message = f"Saved circle {len(state.circles)}."
                state.draw_all()
                print(f"\nSaved circle {len(state.circles)}. Now predicting circle {len(state.circles)+1}.")
            else:
                state.last_message = "No preview circle to save."
                state.draw_all()
                print("\nNo preview circle to save.")

    cv2.destroyWindow(window_name)


# ===================== MAIN =====================
def main():
    print("Loading map and cleaning text regions...")
    img, mask = load_map_mask(IMG_PATH)

    print("Precomputing border distances...")
    dist, border_coords = precompute_distance(mask)

    h, w = img.shape[:2]
    meter_per_pixel = compute_meter_per_pixel(h, w)

    while True:
        choice = show_menu()
        if choice is None:
            break
        if choice == 1:
            run_demo_mode(img, mask, dist, border_coords, meter_per_pixel)
        elif choice == 2:
            run_prob_mode(img, mask, dist, border_coords, meter_per_pixel)

    cv2.destroyAllWindows()
    print("\nProgram closed.")


if __name__ == "__main__":
    main()