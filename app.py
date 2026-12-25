import threading
import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_file
from io import BytesIO

WIDTH, HEIGHT = 640, 480
TOOLBAR_H = 60
SMOOTHING = 0.5          # 0 = no smoothing, closer to 1 = smoother but laggier
ERASER_SCALE = 5
# name -> BGR colour (black on the canvas means "empty", so it works as the eraser)
TOOLS = {
    "CLEAR": (80, 80, 80),
    "BLUE": (255, 0, 0),
    "GREEN": (0, 255, 0),
    "RED": (0, 0, 255),
    "YELLOW": (0, 255, 255),
    "ERASER": (255, 255, 255),
}
BUTTON_W = WIDTH // len(TOOLS)


class AirCanvas:
    def __init__(self):
        self.lock = threading.Lock()      # protects canvas, history and settings
        self.control = threading.Lock()   # protects start/stop
        self.stop_event = threading.Event()
        self.thread = None
        self.frame = None                 # latest JPEG for the browser
        self.canvas = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        self.history = deque(maxlen=20)   # snapshots for undo
        self.tool = "BLUE"
        self.thickness = 4
        self.prev = None                  # previous pen position
        self.hover = None                 # toolbar button under the fingers

    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def start(self):
        with self.control:
            if self.running():
                return True
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                cap.release()
                return False
            self.stop_event.clear()
            self.thread = threading.Thread(target=self._run, args=(cap,), daemon=True)
            self.thread.start()
            return True

    def stop(self):
        with self.control:
            self.stop_event.set()
            if self.thread:
                self.thread.join(timeout=2)
            self.frame = None

    def clear(self):
        with self.lock:
            self._clear()

    def _clear(self):
        self.history.append(self.canvas.copy())
        self.canvas[:] = 0

    def undo(self):
        with self.lock:
            if self.history:
                self.canvas = self.history.pop()
                self.prev = None

    def png(self):
        with self.lock:
            image = self.canvas.copy()
        image[~image.any(axis=2)] = 255   # white background
        return cv2.imencode(".png", image)[1].tobytes()

    def _run(self, cap):
        try:
            with mp.solutions.hands.Hands(max_num_hands=1,
                                          min_detection_confidence=0.7,
                                          min_tracking_confidence=0.6) as hands:
                while not self.stop_event.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        break
                    frame = cv2.flip(cv2.resize(frame, (WIDTH, HEIGHT)), 1)
                    result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    with self.lock:
                        if result.multi_hand_landmarks:
                            self._handle_hand(frame, result.multi_hand_landmarks[0])
                        else:
                            self.prev = self.hover = None
                        self._overlay(frame)
                    ok, jpg = cv2.imencode(".jpg", frame)
                    if ok:
                        self.frame = jpg.tobytes()
        finally:
            cap.release()
            self.frame = None
            self.prev = self.hover = None

    def _handle_hand(self, frame, hand):
        mp.solutions.drawing_utils.draw_landmarks(
            frame, hand, mp.solutions.hands.HAND_CONNECTIONS)
        lm = hand.landmark
        index_up = lm[8].y < lm[6].y      # tip above middle joint
        middle_up = lm[12].y < lm[10].y
        point = (int(lm[8].x * WIDTH), int(lm[8].y * HEIGHT))

        if index_up and middle_up:        # two fingers: move / select
            self.prev = None
            button = None
            if 0 <= point[0] < WIDTH and point[1] < TOOLBAR_H:
                names = list(TOOLS)
                button = names[min(point[0] // BUTTON_W, len(names) - 1)]
            if button and button != self.hover:   # act once per entry
                if button == "CLEAR":
                    self._clear()
                else:
                    self.tool = button
            self.hover = button
            cv2.circle(frame, point, 10, TOOLS[self.tool], 2)

        elif index_up and point[1] >= TOOLBAR_H:  # one finger: draw
            if self.prev is None:
                self.history.append(self.canvas.copy())
            else:
                point = tuple(int(SMOOTHING * p + (1 - SMOOTHING) * c)
                              for p, c in zip(self.prev, point))
            erasing = self.tool == "ERASER"
            color = (0, 0, 0) if erasing else TOOLS[self.tool]
            size = self.thickness * (ERASER_SCALE if erasing else 1)
            cv2.line(self.canvas, self.prev or point, point, color, size, cv2.LINE_AA)
            self.prev = point
            cv2.circle(frame, point, max(size // 2, 4), TOOLS[self.tool], 2)

        else:                             # fist: pen up
            self.prev = self.hover = None

    def _overlay(self, frame):
        mask = self.canvas.any(axis=2)
        frame[mask] = self.canvas[mask]
        for i, (name, color) in enumerate(TOOLS.items()):
            x = i * BUTTON_W
            cv2.rectangle(frame, (x + 3, 3), (x + BUTTON_W - 3, TOOLBAR_H - 3),
                          color, -1 if name == self.tool else 2)
            text = (0, 0, 0) if name == self.tool else (255, 255, 255)
            cv2.putText(frame, name, (x + 16, 36), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, text, 2, cv2.LINE_AA)


app = Flask(__name__)
air = AirCanvas()


def stream():
    while air.running():
        jpg = air.frame
        if jpg:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
        time.sleep(0.03)


@app.route("/")
def home():
    return render_template("index.html")


@app.post("/start")
def start():
    if not air.start():
        return jsonify(error="Could not open the camera"), 503
    return jsonify(ok=True)


@app.post("/action/<name>")
def action(name):
    actions = {"stop": air.stop, "clear": air.clear, "undo": air.undo}
    if name not in actions:
        return jsonify(error="Unknown action"), 404
    actions[name]()
    return jsonify(ok=True)


@app.post("/thickness")
def thickness():
    value = request.get_json(silent=True) or {}
    try:
        air.thickness = min(max(int(value["value"]), 1), 20)
    except (KeyError, TypeError, ValueError):
        return jsonify(error="Invalid thickness"), 400
    return jsonify(ok=True)


@app.route("/video_feed")
def video_feed():
    return Response(stream(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/save")
def save():
    return send_file(BytesIO(air.png()), mimetype="image/png",
                     as_attachment=True, download_name="air_canvas.png")


if __name__ == "__main__":
    app.run(threaded=True)
