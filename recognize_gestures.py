import os
import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import pyautogui
from collections import deque
import json
import logging
from datetime import datetime
import time

# Setup logging
def setup_logging(log_dir, log_level):
    """Configure logging with timestamped log file."""
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"recognition_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    logging.basicConfig(
        filename=log_file,
        level=getattr(logging, log_level),
        format="%(asctime)s - %(levelname)s - %(message)s"
    )
    logging.info(f"Logging initialized at {log_file}")

def load_config(config_path="config.json"):
    """Load configuration from JSON file."""
    try:
        with open(config_path, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        logging.error(f"Config file {config_path} not found.")
        raise
    except json.JSONDecodeError:
        logging.error(f"Invalid JSON format in {config_path}.")
        raise

def initialize_mediapipe(min_confidence):
    """Initialize Mediapipe Hands with specified confidence."""
    mp_hands = mp.solutions.hands
    return mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=min_confidence
    )

def process_keypoints(image, hands):
    """Extract and normalize hand keypoints from an image."""
    try:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = hands.process(image_rgb)
        if results.multi_hand_landmarks:
            landmarks = results.multi_hand_landmarks[0].landmark
            keypoints = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])
            wrist = keypoints[0]
            keypoints = keypoints - wrist
            return keypoints.flatten(), landmarks
        return None, None
    except Exception as e:
        logging.error(f"Error processing keypoints: {str(e)}")
        return None, None

def get_mouse_position(landmarks, screen_size):
    """Calculate mouse position from index and middle finger tips."""
    if not landmarks:
        return None
    # Index finger tip (landmark 8) and middle finger tip (landmark 12)
    index_tip = landmarks[8]
    middle_tip = landmarks[12]
    # Compute midpoint
    mouse_x = (index_tip.x + middle_tip.x) / 2 * screen_size[0]
    mouse_y = (index_tip.y + middle_tip.y) / 2 * screen_size[1]
    # Clamp to screen boundaries
    mouse_x = max(0, min(mouse_x, screen_size[0]))
    mouse_y = max(0, min(mouse_y, screen_size[1]))
    return int(mouse_x), int(mouse_y)

def main():
    """Main function for gesture recognition."""
    try:
        config = load_config()
        recognition_config = config["recognition"]
        preprocess_config = config["preprocessing"]
        log_config = config["logging"]
        gestures = config["data_collection"]["gestures"]
        url = recognition_config["url"]
        min_confidence = recognition_config["min_detection_confidence"]
        confidence_threshold = recognition_config["confidence_threshold"]
        sequence_length = preprocess_config["sequence_length"]
        screen_size = recognition_config["screen_size"]

        # Setup logging
        setup_logging(log_config["log_dir"], log_config["log_level"])

        # Initialize Mediapipe and model
        hands = initialize_mediapipe(min_confidence)
        model = tf.keras.models.load_model(config["training"]["model_save_path"])
        logging.info("Model and Mediapipe initialized successfully.")

        # Initialize webcam and pyautogui
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            logging.error(f"Failed to open video stream at {url}")
            raise ValueError(f"Failed to open video stream at {url}")
        pyautogui.FAILSAFE = True
        sequence = deque(maxlen=sequence_length)

        # Frame rate tracking
        start_time = time.time()
        frame_count = 0
        fps = 0

        logging.info("Starting gesture recognition...")
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                logging.warning("Failed to capture frame")
                continue

            # Calculate FPS
            frame_count += 1
            if frame_count % 10 == 0:
                fps = 10 / (time.time() - start_time)
                start_time = time.time()

            keypoints, landmarks = process_keypoints(frame, hands)
            if keypoints is not None:
                sequence.append(keypoints)
                if len(sequence) == sequence_length:
                    pred = model.predict(np.expand_dims(sequence, axis=0), verbose=0)
                    confidence = np.max(pred)
                    if confidence > confidence_threshold:
                        gesture_idx = np.argmax(pred)
                        gesture = gestures[gesture_idx]
                        action = recognition_config["gesture_mappings"][gesture]["action"]
                        params = recognition_config["gesture_mappings"][gesture]["params"]
                        if action == "key_press":
                            key = params["key"]
                            if "+" in key:
                                keys = key.split("+")
                                pyautogui.hotkey(*keys)
                            else:
                                pyautogui.press(key)
                            logging.info(f"Detected {gesture} with confidence {confidence:.2f}, executed {key}")
                        elif action == "mouse_move" and landmarks:
                            mouse_pos = get_mouse_position(landmarks, screen_size)
                            if mouse_pos:
                                pyautogui.moveTo(mouse_pos[0], mouse_pos[1], duration=0.1)
                                logging.info(f"Detected {gesture} with confidence {confidence:.2f}, moved mouse to {mouse_pos}")
                        cv2.putText(frame, f"Gesture: {gesture} ({confidence:.2f})", (10, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow("Gesture Recognition", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                logging.info("User requested to quit.")
                break

    except Exception as e:
        logging.error(f"Gesture recognition failed: {str(e)}")
        raise
    finally:
        cap.release()
        cv2.destroyAllWindows()
        hands.close()
        logging.info("Gesture recognition stopped.")

if __name__ == "__main__":
    main()