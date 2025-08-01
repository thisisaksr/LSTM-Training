import numpy as np
import tensorflow as tf
import cv2
import mediapipe as mp
from collections import deque
import logging
import json
import os
from datetime import datetime
import time
import pyautogui
from dynamic_model_optimal import SelfAttention

class GestureRecognizer:
    def __init__(self, config_path="config.json", disable_actions=False):
        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0.01
        self.config = self._load_config(config_path)
        self.gesture_info = self._load_gesture_info()
        self.setup_logging()
        self.hands, self.mp_drawing = self._initialize_mediapipe()
        self.model = self._load_model()
        self.sequence = deque(maxlen=10)
        self.prediction_history = deque(maxlen=5)
        self.prev_action = None
        self.frame_count = 0
        self.start_time = time.time()
        self.disable_actions = disable_actions
        self.gestures = list(self.config["recognition"]["gesture_mappings"].keys())
        self.last_position = None
        self.screen_width, self.screen_height = pyautogui.size()

    def _load_config(self, config_path):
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
        try:
            model_path = self.config["training"]["model_save_path"]
            model = tf.keras.models.load_model(
                model_path, custom_objects={"SelfAttention": SelfAttention}
            )
            logging.info(f"Model loaded from {model_path}")
            return model
        except Exception as e:
            logging.error(f"Failed to load model: {str(e)}")
            raise

    def _initialize_webcam(self):
        cap = cv2.VideoCapture(self.config["recognition"]["camera_index"])
        if not cap.isOpened():
            logging.error("Failed to open webcam")
            raise RuntimeError("Failed to open webcam")
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config["data_collection"]["resolution"][0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config["data_collection"]["resolution"][1])
        cap.set(cv2.CAP_PROP_FPS, self.config["data_collection"]["fps"])
        logging.info("Webcam initialized")
        return cap

    def _process_keypoints(self, frame):
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(frame_rgb)
        keypoints = None
        position = None
        
        if results.multi_hand_landmarks:
            landmarks = results.multi_hand_landmarks[0].landmark
            keypoints = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])
            wrist = keypoints[0]
            keypoints = keypoints - wrist
            keypoints = keypoints.flatten()
            position = landmarks[8]  # Index finger tip for mouse movement
            position = (position.x, position.y)
            
        return keypoints, results, position

    def _smooth_prediction(self, predictions):
        if not predictions:
            return None, 0.0
        confidences = np.array(predictions)
        avg_confidences = np.mean(confidences, axis=0)
        best_idx = np.argmax(avg_confidences)
        best_confidence = avg_confidences[best_idx]
        logging.debug(f"Smoothed prediction: gesture={self.gestures[best_idx]}, confidence={best_confidence:.4f}")
        return best_idx, best_confidence

    def _execute_action(self, gesture, confidence, keypoints, results, position):
        if self.disable_actions or gesture is None:
            return self.prev_action
            
        if gesture not in self.config["recognition"]["gesture_mappings"]:
            logging.warning(f"No action mapping for gesture: {gesture}")
            return self.prev_action
            
        action_config = self.config["recognition"]["gesture_mappings"][gesture]
        confidence_threshold = action_config.get("confidence_threshold", 0.8)
        
        if confidence < confidence_threshold:
            logging.debug(f"Confidence {confidence:.4f} below threshold {confidence_threshold} for gesture {gesture}")
            return self.prev_action
            
        if action_config["action"] == "mouse_move" and position is not None:
            x = (1 - position[0]) * self.screen_width  # Flip x-coordinate
            y = position[1] * self.screen_height
            pyautogui.moveTo(x, y, duration=0.0)
            logging.debug(f"Mouse moved to ({x:.2f}, {y:.2f})")
        elif action_config["action"] == "key_press":
            pyautogui.hotkey(*action_config["params"]["key"].split("+"))
            logging.debug(f"Key pressed: {action_config['params']['key']}")
        elif action_config["action"] == "mouse_click":
            pyautogui.click(button=action_config["params"]["button"])
            logging.debug(f"Mouse clicked: {action_config['params']['button']}")
        elif action_config["action"] == "scroll":
            sensitivity = action_config.get("scroll_sensitivity", 2.0)
            amount = action_config.get("scroll_threshold", 5) * sensitivity
            direction = -amount if action_config["params"]["button"] == "up" else amount
            pyautogui.scroll(direction)
            logging.debug(f"Scrolled {action_config['params']['button']} by {direction}")
            
        return gesture

    def run(self):
        try:
            cv2.namedWindow("Gesture Recognition", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Gesture Recognition", 1280, 720)
            cap = self._initialize_webcam()

            last_action_time = time.time()
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    logging.warning("Failed to read frame")
                    break

                frame = cv2.resize(frame, tuple(self.config["preprocessing"]["image_size"]))
                keypoints, results, position = self._process_keypoints(frame)

                current_gesture = None
                confidence = 0.0
                
                if keypoints is not None:
                    self.sequence.append(keypoints)
                    if len(self.sequence) == 10:
                        input_data = np.array([list(self.sequence)])
                        predictions = self.model.predict(input_data, verbose=0)[0]
                        self.prediction_history.append(predictions)
                        gesture_idx, confidence = self._smooth_prediction(list(self.prediction_history))
                        current_gesture = self.gestures[gesture_idx]
                        self.prev_action = self._execute_action(
                            current_gesture, confidence, keypoints, results, position
                        )
                        logging.info(f"Detected gesture: {current_gesture}, Confidence: {confidence:.4f}")

                if keypoints is None and time.time() - last_action_time > 5:
                    self.prev_action = None
                
                if self.prev_action:
                    last_action_time = time.time()

                self.frame_count += 1
                elapsed_time = time.time() - self.start_time
                fps = self.frame_count / elapsed_time if elapsed_time > 0 else 0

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
                cv2.putText(
                    display_frame, f"FPS: {fps:.2f}", (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
                )

                cv2.imshow("Gesture Recognition", display_frame)
                
                if cv2.waitKey(10) & 0xFF == ord('q'):
                    break

        except Exception as e:
            logging.error(f"Recognition failed: {str(e)}")
            raise
        finally:
            if cap and cap.isOpened():
                cap.release()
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