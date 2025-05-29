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

def execute_action(gesture, gestures_config, prev_action, screen_size, keypoints):
    action_config = gestures_config[gesture]
    action_type = action_config["action"]
    params = action_config.get("params", {})
    if action_type == "key_press":
        if prev_action != gesture:
            keys = params["key"].split("+")
            # Reset mouse to screen center to avoid fail-safe
            safe_x, safe_y = screen_size.width // 2, screen_size.height // 2
            pyautogui.moveTo(safe_x, safe_y)
            try:
                pyautogui.hotkey(*keys)
                logging.info(f"Executed key press: {params['key']} for gesture {gesture}")
            except pyautogui.FailSafeException:
                logging.warning(f"Key press {params['key']} for gesture {gesture} triggered fail-safe; skipping")
            return gesture
        
    elif action_type == "mouse_move" and keypoints is not None:
        # Use index finger tip (landmark 8) for mouse position
        index_tip = keypoints[8*3:8*3+2]  # x, y of landmark 8 (normalized)
        # Log raw keypoints for debugging
        logging.debug(f"Index tip (normalized): {index_tip}")
        # Clamp normalized coordinates to [0, 1] to handle detection errors
        x_norm = max(0.0, min(1.0, index_tip[0]))
        y_norm = max(0.0, min(1.0, index_tip[1]))
        # Scale to screen dimensions with padding to avoid corners
        padding = 10  # Avoid exact screen edges
        x = x_norm * (screen_size.width - 2 * padding) + padding
        y = y_norm * (screen_size.height - 2 * padding) + padding
        # Clamp to screen bounds
        x = max(padding, min(x, screen_size.width - padding))
        y = max(padding, min(y, screen_size.height - padding))
        try:
            pyautogui.moveTo(x, y)
            logging.info(f"Mouse moved to ({x:.2f}, {y:.2f}) for gesture {gesture}")
        except pyautogui.FailSafeException:
            logging.warning(f"Mouse move to ({x:.2f}, {y:.2f}) for gesture {gesture} triggered fail-safe; skipping")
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
                        # prev_action = execute_action(gesture, gestures_config, prev_action, screen_size, keypoints)
                        prev_action = gesture
                        logging.info(f"Detected gesture: {gesture}, Confidence: {confidence:.4f}")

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