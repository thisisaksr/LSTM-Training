import numpy as np
import tensorflow as tf
import cv2
import mediapipe as mp
from collections import deque
import pyautogui
import logging
import json
import os
from datetime import datetime
import time
from dynamic_model import SelfAttention

# Setup logging
def setup_logging(log_dir, log_level):
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"recognize_gestures_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    logging.basicConfig(
        filename=log_file,
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s - %(levelname)s - %(message)s"
    )
    logging.info(f"Logging initialized at {log_file}")

def load_config(config_path="config.json"):
    try:
        with open(config_path, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        logging.error(f"Config file {config_path} not found.")
        raise
    except json.JSONDecodeError:
        logging.error(f"Invalid JSON format in {config_path}.")
        raise

def initialize_mediapipe(min_detection_confidence=0.5):
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=0.5
    )
    mp_drawing = mp.solutions.drawing_utils
    return hands, mp_drawing

def process_keypoints(frame, hands, image_size):
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)
    keypoints = None
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Create array of shape (21, 3) for landmarks
            keypoints = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])  # Shape: (21, 3)
            # Normalize relative to wrist (landmark 0)
            wrist = keypoints[0]  # Shape: (3,)
            keypoints = keypoints - wrist  # Shape: (21, 3) - (3,) -> (21, 3)
            keypoints = keypoints.flatten()  # Shape: (63,)
    return keypoints, results

# Initialize mouse history and last position
mouse_history = deque(maxlen=10)  # Increased maxlen for smoother movement
last_mouse_position = None  # Store last mouse position when hand goes off-camera

def execute_action(gesture, gestures_config, prev_action, screen_size, keypoints, results):
    global last_mouse_position
    # If gesture is None or not in gestures_config, handle off-camera case
    if gesture is None or gesture not in gestures_config:
        if last_mouse_position and prev_action in gestures_config and gestures_config[prev_action]["action"] == "mouse_move":
            mouse_history.clear()  # Clear history to avoid stale data
            mouse_history.append(last_mouse_position)  # Seed with last position
            logging.debug(f"Hand off-camera, retaining last mouse position: {last_mouse_position}")
        return prev_action

    action_config = gestures_config[gesture]
    action_type = action_config["action"]
    params = action_config.get("params", {})
    logging.debug(f"Executing action for gesture: {gesture}, Action type: {action_type}")
    
    if action_type == "key_press":
        if prev_action != gesture:
            keys = params["key"].split("+")
            safe_x, safe_y = screen_size.width // 2, screen_size.height // 2
            pyautogui.moveTo(safe_x, safe_y)
            try:
                pyautogui.hotkey(*keys)
                logging.info(f"Executed key press: {params['key']} for gesture {gesture}")
            except pyautogui.FailSafeException:
                logging.warning(f"Key press {params['key']} for gesture {gesture} triggered fail-safe; skipping")
            return gesture
    elif action_type == "mouse_move" and results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            index_tip = [hand_landmarks.landmark[8].x, hand_landmarks.landmark[8].y]
            x_norm = max(0.0, min(1.0, 1.0 - index_tip[0]))  # Flip x-coordinate
            y_norm = max(0.0, min(1.0, index_tip[1]))
            logging.debug(f"Raw index tip (normalized): {index_tip}, Clamped x_norm: {x_norm}, y_norm: {y_norm}")
            x = x_norm * screen_size.width
            y = y_norm * screen_size.height
            x = max(0, min(x, screen_size.width))
            y = max(0, min(y, screen_size.height))
            mouse_history.append((x, y))
            avg_x = sum(pos[0] for pos in mouse_history) / len(mouse_history)
            avg_y = sum(pos[1] for pos in mouse_history) / len(mouse_history)
            logging.debug(f"Screen coordinates: x={avg_x:.2f}, y={avg_y:.2f}, Screen size: {screen_size.width}x{screen_size.height}")
            try:
                pyautogui.moveTo(avg_x, avg_y)
                last_mouse_position = (avg_x, avg_y)  # Update last known position
                logging.info(f"Mouse moved to ({avg_x:.2f}, {avg_y:.2f}) for gesture {gesture}")
            except pyautogui.FailSafeException:
                logging.warning(f"Mouse move to ({avg_x:.2f}, {avg_y:.2f}) for gesture {gesture} triggered fail-safe; skipping")
            return gesture
    elif action_type == "mouse_click" and results.multi_hand_landmarks:
        if prev_action != gesture:
            for hand_landmarks in results.multi_hand_landmarks:
                index_tip = [hand_landmarks.landmark[8].x, hand_landmarks.landmark[8].y]
                x_norm = max(0.0, min(1.0, 1.0 - index_tip[0]))  # Flip x-coordinate to match mouse_move
                y_norm = max(0.0, min(1.0, index_tip[1]))
                x = x_norm * screen_size.width
                y = y_norm * screen_size.height
                x = max(0, min(x, screen_size.width))
                y = max(0, min(y, screen_size.height))
                logging.debug(f"Click coordinates: x={x:.2f}, y={y:.2f}, Screen size: {screen_size.width}x{screen_size.height}")
                try:
                    pyautogui.moveTo(x, y)
                    pyautogui.click(button=params.get("button", "left"))
                    last_mouse_position = (x, y)  # Update last known position
                    logging.info(f"Executed mouse click: {params.get('button', 'left')} at ({x:.2f}, {y:.2f}) for gesture {gesture}")
                except pyautogui.FailSafeException:
                    logging.warning(f"Mouse click at ({x:.2f}, {y:.2f}) for gesture {gesture} triggered fail-safe; skipping")
            return gesture
    return prev_action

def main():
    try:
        config = load_config()
        preprocess_config = config["preprocessing"]
        recognition_config = config["recognition"]
        log_config = config["logging"]
        gestures_config = config["recognition"]["gesture_mappings"]
        gestures = list(gestures_config.keys())

        # Setup logging
        setup_logging(log_config["log_dir"], log_config["log_level"])

        # Initialize MediaPipe
        hands, mp_drawing = initialize_mediapipe(preprocess_config["min_detection_confidence"])
        logging.info("MediaPipe initialized")

        # Load model with custom objects
        model = tf.keras.models.load_model(
            config["training"]["model_save_path"],
            custom_objects={"SelfAttention": SelfAttention}
        )
        logging.info(f"Model loaded from {config['training']['model_save_path']}")

        # Initialize webcam
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            logging.error("Failed to open webcam")
            raise RuntimeError("Failed to open webcam")
        logging.info("Webcam initialized")

        # Create resizable OpenCV window
        cv2.namedWindow("Gesture Recognition", cv2.WINDOW_NORMAL)
        # Set initial window size (e.g., 1280x720)
        display_width, display_height = 1280, 720
        cv2.resizeWindow("Gesture Recognition", display_width, display_height)

        sequence = deque(maxlen=preprocess_config["sequence_length"])
        prev_action = None
        screen_size = pyautogui.size()
        start_time = time.time()
        frame_count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                logging.warning("Failed to read frame")
                break

            # Resize frame for processing (as per config)
            frame = cv2.resize(frame, (preprocess_config["image_size"][0], preprocess_config["image_size"][1]))
            keypoints, results = process_keypoints(frame, hands, preprocess_config["image_size"])

            if keypoints is not None:
                sequence.append(keypoints)
                if len(sequence) == preprocess_config["sequence_length"]:
                    input_data = np.array([sequence])
                    prediction = model.predict(input_data, verbose=0)[0]
                    gesture_idx = np.argmax(prediction)
                    confidence = prediction[gesture_idx]

                    if confidence > recognition_config["confidence_threshold"]:
                        gesture = gestures[gesture_idx]
                        prev_action = execute_action(gesture, gestures_config, prev_action, screen_size, keypoints, results)
                        logging.info(f"Detected gesture: {gesture}, Confidence: {confidence:.4f}")
            else:
                # Hand is off-camera, pass prev_action or None to execute_action
                prev_action = execute_action(prev_action, gestures_config, prev_action, screen_size, keypoints, results)

            # Resize frame for display (larger resolution)
            display_frame = cv2.resize(frame, (display_width, display_height), interpolation=cv2.INTER_LINEAR)

            # Display frame with annotations
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(display_frame, hand_landmarks, mp.solutions.hands.HAND_CONNECTIONS)
            cv2.putText(display_frame, f"Gesture: {prev_action if prev_action else 'None'}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # Calculate FPS
            frame_count += 1
            elapsed_time = time.time() - start_time
            fps = frame_count / elapsed_time if elapsed_time > 0 else 0
            cv2.putText(display_frame, f"FPS: {fps:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.imshow("Gesture Recognition", display_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except Exception as e:
        logging.error(f"Recognition failed: {str(e)}")
        raise
    finally:
        # Cleanup
        if 'cap' in locals() and cap.isOpened():
            cap.release()
        cv2.destroyAllWindows()
        if 'hands' in locals():
            hands.close()
        logging.info("Resources released")

if __name__ == "__main__":
    main()