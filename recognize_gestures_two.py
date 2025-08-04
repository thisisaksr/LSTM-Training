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

# Configure pyautogui safety settings
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.01  # Small pause to prevent overloading

class GestureRecognizer:
    def __init__(self, config_path="config.json", disable_actions=False):
        """Initialize the gesture recognizer with configuration."""
        self.config = self._load_config(config_path)
        self.gesture_info = self._load_gesture_info()
        self.setup_logging()
        self.hands, self.mp_drawing = self._initialize_mediapipe()
        self.model = self._load_model()
        self.cap = self._initialize_webcam()
        self.sequence = deque(maxlen=self.config["preprocessing"]["sequence_length"])
        self.prediction_history = deque(maxlen=5)  # For smoothing predictions
        self.prev_action = None
        self.screen_size = pyautogui.size()
        self.mouse_history = deque(maxlen=10)
        self.last_mouse_position = None
        self.last_y_position = None  # Track last y-position for scrolling
        self.frame_count = 0
        self.start_time = time.time()
        self.disable_actions = disable_actions

    def _load_config(self, config_path):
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

    def _load_gesture_info(self):
        """Load gesture descriptions from gesture_info.json."""
        try:
            with open("gesture_info.json", "r") as f:
                return json.load(f)
        except FileNotFoundError:
            logging.warning("gesture_info.json not found. Using empty descriptions.")
            return {}
        except json.JSONDecodeError:
            logging.error("Invalid JSON format in gesture_info.json.")
            raise

    def setup_logging(self):
        """Configure logging based on config settings."""
        log_config = self.config["logging"]
        os.makedirs(log_config["log_dir"], exist_ok=True)
        log_file = os.path.join(
            log_config["log_dir"],
            f"recognize_gestures_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        )
        logging.basicConfig(
            filename=log_file,
            level=getattr(logging, log_config["log_level"].upper(), logging.INFO),
            format="%(asctime)s - %(levelname)s - %(message)s"
        )
        logging.info(f"Logging initialized at {log_file}")

    def _initialize_mediapipe(self):
        """Initialize MediaPipe Hands module."""
        mp_hands = mp.solutions.hands
        hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=self.config["preprocessing"]["min_detection_confidence"],
            min_tracking_confidence=0.5
        )
        mp_drawing = mp.solutions.drawing_utils
        logging.info("MediaPipe initialized")
        return hands, mp_drawing

    def _load_model(self):
        """Load the trained gesture recognition model."""
        model_path = self.config["training"]["model_save_path"]
        try:
            model = tf.keras.models.load_model(
                model_path, custom_objects={"SelfAttention": SelfAttention}
            )
            logging.info(f"Model loaded from {model_path}")
            return model
        except Exception as e:
            logging.error(f"Failed to load model from {model_path}: {str(e)}")
            raise

    def _initialize_webcam(self):
        """Initialize webcam for video capture."""
        cap = cv2.VideoCapture(self.config["recognition"]["camera_index"])
        if not cap.isOpened():
            logging.error("Failed to open webcam")
            raise RuntimeError("Failed to open webcam")
        logging.info("Webcam initialized")
        return cap

    def _process_keypoints(self, frame):
        """Process frame to extract normalized hand keypoints."""
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(frame_rgb)
        keypoints = None
        y_position = None
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                keypoints = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])
                wrist = keypoints[0]
                keypoints = keypoints - wrist
                keypoints = keypoints.flatten()
                y_position = hand_landmarks.landmark[8].y  # Index finger tip y-coordinate
        return keypoints, results, y_position

    def _smooth_prediction(self, prediction, gestures):
        """Smooth gesture predictions using a moving average."""
        self.prediction_history.append(prediction)
        if len(self.prediction_history) < self.prediction_history.maxlen:
            return np.argmax(prediction), prediction[np.argmax(prediction)]
        avg_prediction = np.mean(list(self.prediction_history), axis=0)
        gesture_idx = np.argmax(avg_prediction)
        confidence = avg_prediction[gesture_idx]
        return gesture_idx, confidence

    def _execute_action(self, gesture, keypoints, results, y_position):
        """Execute action based on detected gesture."""
        if self.disable_actions:
            return gesture
        gestures_config = self.config["recognition"]["gesture_mappings"]
        if gesture is None or gesture not in gestures_config:
            if self.last_mouse_position and self.prev_action in gestures_config and \
               gestures_config[self.prev_action]["action"] == "mouse_move":
                self.mouse_history.clear()
                self.mouse_history.append(self.last_mouse_position)
                logging.debug(f"Hand off-camera, retaining last mouse position: {self.last_mouse_position}")
            self.last_y_position = None
            return self.prev_action

        action_config = gestures_config[gesture]
        action_type = action_config["action"]
        params = action_config.get("params", {})
        confidence_threshold = action_config.get("confidence_threshold", 0.8)
        scroll_sensitivity = action_config.get("scroll_sensitivity", 2.0)
        scroll_threshold = action_config.get("scroll_threshold", 5)

        if action_type == "key_press" and self.prev_action != gesture:
            try:
                pyautogui.hotkey(*params["key"].split("+"))
                logging.info(f"Executed key press: {params['key']} for gesture {gesture}")
                self.last_y_position = None
                return gesture
            except pyautogui.FailSafeException:
                logging.warning(f"Key press {params['key']} for gesture {gesture} triggered fail-safe")
                self.last_y_position = None
                return self.prev_action

        elif action_type == "scroll" and results.multi_hand_landmarks:
            if y_position is not None:
                if self.last_y_position is not None:
                    delta_y = (self.last_y_position - y_position) * self.screen_size.height
                    scroll_factor = 1 if gesture == "swipe_up" else -1
                    scroll_amount = int(delta_y * scroll_sensitivity * scroll_factor)
                    if abs(scroll_amount) > scroll_threshold:
                        try:
                            pyautogui.scroll(scroll_amount)
                            logging.info(f"Executed scroll: amount={scroll_amount} for gesture {gesture}")
                        except pyautogui.FailSafeException:
                            logging.warning(f"Scroll for gesture {gesture} triggered fail-safe")
                    self.last_y_position = y_position
                    return gesture
                self.last_y_position = y_position
                return gesture
            return self.prev_action

        elif action_type == "mouse_move" and results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                index_tip = [hand_landmarks.landmark[8].x, hand_landmarks.landmark[8].y]
                x_norm = max(0.0, min(1.0, 1.0 - index_tip[0]))  # Flip x for natural movement
                y_norm = max(0.0, min(1.0, index_tip[1]))
                x = x_norm * self.screen_size.width
                y = y_norm * self.screen_size.height
                x = max(0, min(x, self.screen_size.width))
                y = max(0, min(y, self.screen_size.height))
                self.mouse_history.append((x, y))
                avg_x = sum(pos[0] for pos in self.mouse_history) / len(self.mouse_history)
                avg_y = sum(pos[1] for pos in self.mouse_history) / len(self.mouse_history)
                try:
                    pyautogui.moveTo(avg_x, avg_y)
                    self.last_mouse_position = (avg_x, avg_y)
                    logging.info(f"Mouse moved to ({avg_x:.2f}, {avg_y:.2f}) for gesture {gesture}")
                    self.last_y_position = None
                    return gesture
                except pyautogui.FailSafeException:
                    logging.warning(f"Mouse move to ({avg_x:.2f}, {avg_y:.2f}) for gesture {gesture} triggered fail-safe")
                    self.last_y_position = None
                    return self.prev_action

        elif action_type == "mouse_click" and results.multi_hand_landmarks and self.prev_action != gesture:
            for hand_landmarks in results.multi_hand_landmarks:
                index_tip = [hand_landmarks.landmark[8].x, hand_landmarks.landmark[8].y]
                x_norm = max(0.0, min(1.0, 1.0 - index_tip[0]))
                y_norm = max(0.0, min(1.0, index_tip[1]))
                x = x_norm * self.screen_size.width
                y = y_norm * self.screen_size.height
                x = max(0, min(x, self.screen_size.width))
                y = max(0, min(y, self.screen_size.height))
                try:
                    pyautogui.moveTo(x, y)
                    pyautogui.click(button=params.get("button", "left"))
                    self.last_mouse_position = (x, y)
                    logging.info(f"Executed mouse click: {params.get('button', 'left')} at ({x:.2f}, {y:.2f}) for gesture {gesture}")
                    self.last_y_position = None
                    return gesture
                except pyautogui.FailSafeException:
                    logging.warning(f"Mouse click at ({x:.2f}, {y:.2f}) for gesture {gesture} triggered fail-safe")
                    self.last_y_position = None
                    return self.prev_action
        return self.prev_action

    def run(self):
        """Main loop for gesture recognition."""
        try:
            cv2.namedWindow("Gesture Recognition", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Gesture Recognition", 1280, 720)
            gestures = list(self.config["recognition"]["gesture_mappings"].keys())

            last_action_time = time.time()
            while self.cap.isOpened():
                ret, frame = self.cap.read()
                if not ret:
                    logging.warning("Failed to read frame")
                    break

                frame = cv2.resize(frame, tuple(self.config["preprocessing"]["image_size"]))
                keypoints, results, y_position = self._process_keypoints(frame)

                confidence = 0.0
                gesture = None
                if keypoints is not None:
                    self.sequence.append(keypoints)
                    if len(self.sequence) == self.config["preprocessing"]["sequence_length"]:
                        input_data = np.array([self.sequence])
                        prediction = self.model.predict(input_data, verbose=0)[0]
                        gesture_idx, confidence = self._smooth_prediction(prediction, gestures)
                        if confidence > self.config["recognition"]["confidence_threshold"]:
                            gesture = gestures[gesture_idx]
                            self.prev_action = self._execute_action(gesture, keypoints, results, y_position)
                            logging.info(f"Detected gesture: {gesture}, Confidence: {confidence:.4f}")
                else:
                    # Reset prev_action after 5 seconds of no detection
                    if time.time() - last_action_time > 5:
                        self.prev_action = None
                    self.prev_action = self._execute_action(self.prev_action, keypoints, results, y_position)

                if self.prev_action:
                    last_action_time = time.time()

                display_frame = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_LINEAR)
                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        self.mp_drawing.draw_landmarks(
                            display_frame, hand_landmarks, mp.solutions.hands.HAND_CONNECTIONS
                        )
                cv2.putText(
                    display_frame, f"Gesture: {self.prev_action if self.prev_action else 'None'}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
                )
                cv2.putText(
                    display_frame, f"Confidence: {confidence:.2f}",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
                )
                cv2.putText(
                    display_frame, f"Action: {self.gesture_info.get(self.prev_action, 'Unknown')}",
                    (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
                )
                self.frame_count += 1
                elapsed_time = time.time() - self.start_time
                fps = self.frame_count / elapsed_time if elapsed_time > 0 else 0
                cv2.putText(
                    display_frame, f"FPS: {fps:.2f}", (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
                )

                cv2.imshow("Gesture Recognition", display_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

        except Exception as e:
            logging.error(f"Recognition failed: {str(e)}")
            raise
        finally:
            self._cleanup()

    def _cleanup(self):
        """Release resources."""
        if self.cap and self.cap.isOpened():
            self.cap.release()
        cv2.destroyAllWindows()
        if hasattr(self, 'hands'):
            self.hands.close()
        logging.info("Resources released")

def main():
    try:
        recognizer = GestureRecognizer(disable_actions=False)
        recognizer.run()
    except Exception as e:
        logging.error(f"Application failed: {str(e)}")
        raise

if __name__ == "__main__":
    main()