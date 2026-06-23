import cv2
import mediapipe as mp
import serial
import time
import pyautogui
import argparse

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from collections import deque
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"

BAUD_RATE = 9600
ACTION_COOLDOWN = 1.0
DEFAULT_MODE = "BROWSER"

WRIST = 0
THUMB_TIP = 4
INDEX_FINGER_PIP = 6
INDEX_FINGER_TIP = 8
MIDDLE_FINGER_MCP = 9
MIDDLE_FINGER_PIP = 10
MIDDLE_FINGER_TIP = 12
RING_FINGER_PIP = 14
RING_FINGER_TIP = 16
PINKY_FINGER_PIP = 18
PINKY_FINGER_TIP = 20
GESTURE_HISTORY_SIZE = 7
STABLE_GESTURE_COUNT = 5

SWIPE_THRESHOLD = 0.08
SWIPE_ARM_FRAMES = 3
CURSOR_MARGIN = 5
CURSOR_SMOOTHING = 0.40
CURSOR_GAIN = 3.0

def switch_app_mode(app_mode):
    if app_mode == "BROWSER":
        return "CAD"
    return "BROWSER"

def calculate_landmark_dist(first_landmark, second_landmark):
    x_diff = first_landmark.x - second_landmark.x
    y_diff = first_landmark.y - second_landmark.y
    return (x_diff ** 2 + y_diff ** 2) ** 0.5

def get_hand_pos(hand_landmarks):
    palm_base = hand_landmarks[MIDDLE_FINGER_MCP]
    return palm_base.x, palm_base.y

def get_cursor_pos(hand_landmarks, screen_width, screen_height, 
                   last_cursor_pos, last_hand_pos):
    
    hand_x, hand_y = get_hand_pos(hand_landmarks)
    if last_hand_pos is None:
        curr_x, curr_y = pyautogui.position()
        curr_x = max(CURSOR_MARGIN, min(screen_width - CURSOR_MARGIN, curr_x))
        curr_y = max(CURSOR_MARGIN, min(screen_height - CURSOR_MARGIN, curr_y))
        return (curr_x, curr_y), (hand_x, hand_y)

    last_hand_x, last_hand_y = last_hand_pos
    x_move = int((hand_x - last_hand_x) * screen_width * CURSOR_GAIN)
    y_move = int((hand_y - last_hand_y) * screen_height * CURSOR_GAIN)

    if last_cursor_pos is None:
        last_cursor_pos = pyautogui.position()
    last_cursor_x, last_cursor_y = last_cursor_pos

    cursor_x = int(last_cursor_x + x_move * CURSOR_SMOOTHING)
    cursor_y = int(last_cursor_y + y_move * CURSOR_SMOOTHING)
    cursor_x = max(CURSOR_MARGIN, min(screen_width - CURSOR_MARGIN, cursor_x))
    cursor_y = max(CURSOR_MARGIN, min(screen_height - CURSOR_MARGIN, cursor_y))

    return (cursor_x, cursor_y), (hand_x, hand_y)

def stop_dragging(is_dragging):
    if is_dragging:
        pyautogui.mouseUp()
        print("CAD action: stop drag")
    return False

def run_cad_mouse_control(hand_landmarks, gesture_name, screen_width, 
                          screen_height, last_cursor_pos, last_hand_pos, 
                          is_dragging):
    
    if gesture_name != "OPEN PALM" and gesture_name != "PINCH":
        is_dragging = stop_dragging(is_dragging)
        return last_cursor_pos, None, is_dragging
    cursor_pos, hand_pos = get_cursor_pos(
        hand_landmarks,
        screen_width,
        screen_height,
        last_cursor_pos,
        last_hand_pos,
    )

    cursor_x, cursor_y = cursor_pos
    pyautogui.moveTo(cursor_x, cursor_y)

    if gesture_name == "PINCH" and not is_dragging:
        pyautogui.mouseDown()
        is_dragging = True
        print("CAD action: start drag")
    elif gesture_name == "OPEN PALM" and is_dragging:
        is_dragging = stop_dragging(is_dragging)

    return cursor_pos, hand_pos, is_dragging

def is_finger_extended(hand_landmarks, finger_tip_index, finger_pip_index):
    finger_tip = hand_landmarks[finger_tip_index]
    finger_pip = hand_landmarks[finger_pip_index]
    return finger_tip.y < finger_pip.y

def count_extended_fingers(hand_landmarks):
    extended_finger_count = 0
    
    fingers_to_check = [
        (INDEX_FINGER_TIP, INDEX_FINGER_PIP),
        (MIDDLE_FINGER_TIP, MIDDLE_FINGER_PIP),
        (RING_FINGER_TIP, RING_FINGER_PIP),
        (PINKY_FINGER_TIP, PINKY_FINGER_PIP)
    ]
    
    for finger_tip_index, finger_pip_index in fingers_to_check:
        if is_finger_extended(hand_landmarks, finger_tip_index, finger_pip_index):
            extended_finger_count += 1
    
    return extended_finger_count

def calc_normalized_pinch_dist(hand_landmarks):
    thumb_tip = hand_landmarks[THUMB_TIP]
    index_finger_tip = hand_landmarks[INDEX_FINGER_TIP]
    wrist = hand_landmarks[WRIST]
    middle_finger_mcp = hand_landmarks[MIDDLE_FINGER_MCP]
    
    pinch_dist = calculate_landmark_dist(thumb_tip, index_finger_tip)
    palm_reference_dist = calculate_landmark_dist(wrist, middle_finger_mcp)
    
    if palm_reference_dist == 0:
        return 999
    return pinch_dist / palm_reference_dist

def classify_hand_gesture(hand_landmarks):
    extended_finger_count = count_extended_fingers(hand_landmarks)
    normalized_pinch_dist = calc_normalized_pinch_dist(hand_landmarks)
    
    if normalized_pinch_dist < 0.35 and extended_finger_count >= 1:
        return "PINCH"
    
    if extended_finger_count >= 4:
        return "OPEN PALM"
    
    if extended_finger_count == 0:
        return "FIST"
    
    return "PARTIAL HAND"

def get_stable_gesture(gesture_history, curr_stable_gesture):
    for gesture in set(gesture_history):
        if gesture_history.count(gesture) >= STABLE_GESTURE_COUNT:
            return gesture
    return curr_stable_gesture

def draw_hand_landmarks(camera_frame, detected_hand_landmarks):
    frame_height, frame_width, _ = camera_frame.shape

    for hand_landmarks in detected_hand_landmarks:
        for landmark in hand_landmarks:
            landmark_x = int(landmark.x * frame_width)
            landmark_y = int(landmark.y * frame_height)

            cv2.circle(
                camera_frame,
                (landmark_x, landmark_y),
                4,
                (0, 255, 0),
                -1,
            )

def draw_status_text(camera_frame, gesture_name, extended_finger_count, 
                     normalized_pinch_dist, controls_paused, app_mode):
    
    panel_x = 20
    panel_y = 20
    panel_width = 430
    panel_height = 230

    panel_colour = (20, 20, 20)
    white = (240, 240, 240)
    grey = (170, 170, 170)
    green = (0, 220, 0)
    red = (0, 0, 220)
    blue = (220, 160, 40)

    gesture_colour = red if gesture_name == "NO HAND" else green
    control_status = "PAUSED" if controls_paused else "ACTIVE"
    control_colour = red if controls_paused else green

    overlay = camera_frame.copy()

    cv2.rectangle(
        overlay,
        (panel_x, panel_y),
        (panel_x + panel_width, panel_y + panel_height),
        panel_colour,
        -1,
    )

    cv2.addWeighted(
        overlay,
        0.70,
        camera_frame,
        0.30,
        0,
        camera_frame,
    )

    cv2.rectangle(
        camera_frame,
        (panel_x, panel_y),
        (panel_x + panel_width, panel_y + panel_height),
        (80, 80, 80),
        1,
    )

    cv2.putText(
        camera_frame,
        "AI Gesture Controller",
        (panel_x + 18, panel_y + 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        white,
        2,
        cv2.LINE_AA,
    )

    cv2.line(
        camera_frame,
        (panel_x + 18, panel_y + 45),
        (panel_x + panel_width - 18, panel_y + 45),
        (90, 90, 90),
        1,
    )

    cv2.putText(
        camera_frame,
        f"Gesture: {gesture_name}",
        (panel_x + 18, panel_y + 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        gesture_colour,
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        camera_frame,
        f"Mode: {app_mode}",
        (panel_x + 18, panel_y + 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        white,
        1,
        cv2.LINE_AA,
    )

    cv2.putText(
        camera_frame,
        f"Controls: {control_status}",
        (panel_x + 18, panel_y + 142),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        control_colour,
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        camera_frame,
        f"Fingers: {extended_finger_count}   Pinch: {normalized_pinch_dist:.2f}",
        (panel_x + 18, panel_y + 174),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        grey,
        1,
        cv2.LINE_AA,
    )

    cv2.putText(
        camera_frame,
        "m: switch mode    q: quit",
        (panel_x + 18, panel_y + 205),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        blue,
        1,
        cv2.LINE_AA,
    )

def connect_arduino(arduino_port):
    if arduino_port is None:
        print("Arduino disabled. Running without LED feedback.")
        return None
    try:
        arduino = serial.Serial(arduino_port, BAUD_RATE, timeout=1)
        print(f"Arduino connected on {arduino_port}.")
        return arduino
    except serial.SerialException:
        print(f"Could not connect to Arduino on {arduino_port}.")
        print("Running without LED feedback.")
        return None

def get_gesture_code(gesture_name):
    if gesture_name == "OPEN PALM":
        return "O"
    if gesture_name == "FIST":
        return "F"
    if gesture_name == "PINCH":
        return "C"
    if gesture_name == "PARTIAL HAND":
        return "H"
    return "N"

def send_gesture_to_arduino(arduino, gesture_name, last_code):
    if arduino is None:
        return last_code
    
    gesture_code = get_gesture_code(gesture_name)
    if gesture_code != last_code:
        arduino.write(gesture_code.encode())
        return gesture_code
    
    return last_code

def run_computer_action(action_name, app_mode, last_action_time):
    curr_time = time.time()

    if curr_time - last_action_time < ACTION_COOLDOWN:
        return last_action_time

    if app_mode == "BROWSER":
        if action_name == "PINCH":
            pyautogui.click()
            print("Browser action: mouse click")
            return curr_time

        if action_name == "SWIPE LEFT":
            pyautogui.hotkey("ctrl", "shift", "tab")
            print("Browser action: previous tab")
            return curr_time

        if action_name == "SWIPE RIGHT":
            pyautogui.hotkey("ctrl", "tab")
            print("Browser action: next tab")
            return curr_time

    return last_action_time

def update_swipe(first_hand, gesture_name, swipe_ready, arm_count, swipe_start_x):
    if first_hand is None or gesture_name != "OPEN PALM":
        return None, False, 0, None
    wrist_x = first_hand[WRIST].x

    if not swipe_ready:
        arm_count += 1
        if arm_count >= SWIPE_ARM_FRAMES:
            swipe_ready = True
            swipe_start_x = wrist_x

        return None, swipe_ready, arm_count, swipe_start_x

    x_change = wrist_x - swipe_start_x
    if x_change > SWIPE_THRESHOLD:
        return "SWIPE RIGHT", False, 0, None

    if x_change < -SWIPE_THRESHOLD:
        return "SWIPE LEFT", False, 0, None

    return None, swipe_ready, arm_count, swipe_start_x

def parse_args():
    parser = argparse.ArgumentParser(
        description="AI gesture controller with optional Arduino LED feedback."
    )

    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera index to use. Try 0, 1, or 2.",
    )

    parser.add_argument(
        "--arduino-port",
        type=str,
        default=None,
        help="Arduino serial port, like /dev/ttyACM0, /dev/ttyUSB0, or COM3.",
    )

    parser.add_argument(
        "--no-arduino",
        action="store_true",
        help="Run without Arduino LED feedback.",
    )

    return parser.parse_args()

def main():
    window_name = "AI Gesture Controller - Gesture Classification"
    model_path = str(MODEL_PATH)
    args = parse_args()
    camera = cv2.VideoCapture(args.camera)

    if not camera.isOpened():
        print("Error: Could not open camera.")
        print("Try running with --camera 1 or --camera 2.")
        return

    base_options = python.BaseOptions(model_asset_path=model_path)

    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.7,
    )

    hand_tracker = vision.HandLandmarker.create_from_options(options)
    gesture_history = deque(maxlen=GESTURE_HISTORY_SIZE)
    stable_gesture = "NO HAND"
    swipe_ready = False
    arm_count = 0
    swipe_start_x = None
    
    arduino_port = None if args.no_arduino else args.arduino_port
    arduino = connect_arduino(arduino_port)
    last_code = ""
    
    last_action_time = 0
    controls_paused = False
    app_mode = DEFAULT_MODE
    
    screen_width, screen_height = pyautogui.size()
    last_cursor_pos = None
    last_hand_pos = None
    is_dragging = False
    pyautogui.PAUSE = 0

    print("Camera opened successfully.")
    print("Gesture classification started.")
    print("Try: open palm, fist, pinch, and partial hand.")
    print("Click the camera window, then press 'q' to quit.")
    print("You can also close the window with X.")

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    try:
        while True:
            frame_read, frame = camera.read()

            if not frame_read:
                print("Error: Could not read frame.")
                break

            frame = cv2.flip(frame, 1)

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame,
            )

            result = hand_tracker.detect(mp_image)
            gesture = "NO HAND"
            finger_count = 0
            pinch_dist = 0.0
            swipe_action = None
            first_hand = None
            
            if result.hand_landmarks:
                hands = result.hand_landmarks
                first_hand = hands[0]
                gesture = classify_hand_gesture(first_hand)
                finger_count = count_extended_fingers(first_hand)
                pinch_dist = calc_normalized_pinch_dist(first_hand)                
                draw_hand_landmarks(frame, hands)
            
            gesture_history.append(gesture)
            
            stable_gesture = get_stable_gesture(
                gesture_history,
                stable_gesture,
            )
            
            draw_status_text(
                frame,
                stable_gesture,
                finger_count,
                pinch_dist,
                controls_paused,
                app_mode,
            )
            
            last_code = send_gesture_to_arduino(
                arduino,
                stable_gesture,
                last_code,
            )
            
            if stable_gesture == "FIST":
                controls_paused = True
            elif stable_gesture == "OPEN PALM":
                controls_paused = False
                
            if app_mode == "CAD":
                if controls_paused or first_hand is None:
                    is_dragging = stop_dragging(is_dragging)
                    last_hand_pos = None
                else:
                    last_cursor_pos, last_hand_pos, is_dragging = run_cad_mouse_control(
                        first_hand,
                        gesture,
                        screen_width,
                        screen_height,
                        last_cursor_pos,
                        last_hand_pos,
                        is_dragging,
                    )
            else:
                is_dragging = stop_dragging(is_dragging)
                last_hand_pos = None

                if controls_paused:
                    swipe_ready = False
                    arm_count = 0
                    swipe_start_x = False
                else:
                    swipe_action, swipe_ready, arm_count, swipe_start_x = update_swipe(
                        first_hand,
                        stable_gesture,
                        swipe_ready,
                        arm_count,
                        swipe_start_x,
                        )
                    if swipe_action is not None:
                        last_action_time = run_computer_action(
                            swipe_action,
                            app_mode,
                            last_action_time,
                        )
                    else:
                        last_action_time = run_computer_action(
                            stable_gesture,
                            app_mode,
                            last_action_time,
                        )

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(20) & 0xFF
            
            if key == ord('m'):
                is_dragging = stop_dragging(is_dragging)
                last_hand_pos = None
                swipe_ready = False
                arm_count = 0
                swipe_start_x = None
                app_mode = switch_app_mode(app_mode)
                print(f"Mode switched to {app_mode}.")

            if key == ord("q"):
                print("Quitting...")
                break

            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                print("Window closed.")
                break

    except KeyboardInterrupt:
        print("\nStopped with Ctrl+C.")

    finally:
        if arduino is not None:
            arduino.close()
        
        hand_tracker.close()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()