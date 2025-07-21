import cv2
import os
import json
import logging
import numpy as np
from datetime import datetime
from tqdm import tqdm
import mediapipe as mp
import time

def setup_logging(log_dir, log_level):
    """Configure logging with timestamped log file."""
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"collect_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    logging.basicConfig(
        filename=log_file,
        level=getattr(logging, log_level.upper(), logging.INFO),
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    logging.info(f"Logging initialized at {log_file}")
    return log_file

def get_unique_filename(directory, base_name, extension=".mp4"):
    """Generate a unique filename by appending an index."""
    index = 0
    while os.path.exists(os.path.join(directory, f"{base_name}_{index:03d}{extension}")):
        index += 1
    return os.path.join(directory, f"{base_name}_{index:03d}{extension}")

def initialize_mediapipe(min_confidence=0.5):
    """Initialize MediaPipe Hands module."""
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=min_confidence,
        min_tracking_confidence=0.5
    )
    return hands

def load_config_and_gestures(config_path="config.json", gesture_info_path="gesture_info.json"):
    """Load configuration and gesture descriptions."""
    try:
        with open(config_path, "r") as f:
            config = json.load(f)
    except FileNotFoundError:
        logging.error(f"Config file {config_path} not found.")
        raise
    except json.JSONDecodeError:
        logging.error(f"Invalid JSON format in {config_path}.")
        raise

    try:
        with open(gesture_info_path, "r") as f:
            gesture_info = json.load(f)
    except FileNotFoundError:
        logging.warning(f"Gesture info file {gesture_info_path} not found. Using empty descriptions.")
        gesture_info = {}
    except json.JSONDecodeError:
        logging.error(f"Invalid JSON format in {gesture_info_path}.")
        raise

    return config, gesture_info

def main():
    """Main function for video data collection."""
    try:
        # Load config and gesture info
        config, gesture_info = load_config_and_gestures()
        data_config = config['data_collection']
        log_config = config['logging']
        gestures = list(data_config['gestures'].keys())
        num_samples = data_config['num_samples_per_gesture']
        fps = data_config.get('fps', 30)
        resolution = data_config.get('resolution', [640, 480])
        dataset_base_dir = data_config['dataset_dir']
        camera_index = data_config.get('camera_index', 0)
        camera_url = data_config.get('url', '')
        machine_id = data_config.get('machine_id', 'default_machine')

        # Initialize logging
        setup_logging(log_config['log_dir'], log_config['log_level'])
        logging.info(f"Starting video data collection in directory: {dataset_base_dir} on machine: {machine_id}")

        # Initialize MediaPipe
        hands = initialize_mediapipe(config['preprocessing']['min_detection_confidence'])
        logging.info("MediaPipe initialized for hand detection")

        # Create base gesture directories
        for gesture in gestures:
            os.makedirs(os.path.join(dataset_base_dir, gesture), exist_ok=True)

        # Initialize webcam
        cap = cv2.VideoCapture(camera_url if camera_url else camera_index)
        if not cap.isOpened():
            logging.error(f"Failed to open webcam: URL={camera_url}, Index={camera_index}")
            print(f"Error: Could not open webcam (URL={camera_url}, Index={camera_index})")
            raise RuntimeError("Failed to open webcam")
        logging.info(f"Webcam initialized using {'URL: ' + camera_url if camera_url else 'Index: ' + str(camera_index)}")

        # Set and validate camera resolution and fps
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, resolution[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[1])
        cap.set(cv2.CAP_PROP_FPS, fps)
        actual_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        actual_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        if actual_width != resolution[0] or actual_height != resolution[1]:
            logging.warning(f"Failed to set resolution to {resolution}. Got {actual_width}x{actual_height}")
        if abs(actual_fps - fps) > 1:
            logging.warning(f"Failed to set FPS to {fps}. Got {actual_fps}")

        # Create resizable OpenCV window
        cv2.namedWindow("Data Collection", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Data Collection", 1280, 720)

        for gesture in tqdm(gestures, desc="Gestures", unit="gesture"):
            gesture_dir = os.path.join(dataset_base_dir, gesture)
            gesture_description = gesture_info.get(gesture, "No description available")
            is_static = data_config['gestures'][gesture]['gesture_type'] == 'static'
            video_duration = 0.1 if is_static else data_config['gestures'][gesture]['video_duration_seconds']
            confidence_threshold = config['recognition']['gesture_mappings'][gesture]['confidence_threshold']
            print(f"\nCollecting video samples for gesture: {gesture} ({gesture_description}), duration: {video_duration:.2f}s")

            for sample_idx in tqdm(range(num_samples), desc=f"Samples for {gesture}", unit="sample"):
                # Generate unique video filename
                video_path = get_unique_filename(gesture_dir, f"{gesture}_video")
                logging.info(f"Preparing to record video: {video_path}")

                # Preview mode
                print(f"\nPreparing to collect video sample {sample_idx + 1}/{num_samples} for gesture: {gesture}")
                print("Position your hand to practice the gesture. Press 'p' to preview, 's' to start recording, 'q' to skip to next gesture.")
                preview_mode = False
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        logging.warning("Failed to capture frame")
                        print("Warning: Failed to capture frame, trying again...")
                        continue

                    # Resize frame for display
                    display_frame = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_LINEAR)
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = hands.process(frame_rgb)

                    # Validate hand presence for logging, but don't draw landmarks
                    if results.multi_hand_landmarks:
                        cv2.putText(
                            display_frame, "Hand detected", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
                        )
                    else:
                        cv2.putText(
                            display_frame, "No hand detected", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2
                        )

                    # Display gesture info and instructions
                    cv2.putText(
                        display_frame, f"Gesture: {gesture} ({gesture_description})",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
                    )
                    cv2.putText(
                        display_frame, "Press 'p' to preview, 's' to start, 'q' to skip",
                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
                    )

                    cv2.imshow('Data Collection', display_frame)
                    key = cv2.waitKey(10) & 0xFF  # Increased wait time for better key detection
                    if key == ord('p'):
                        preview_mode = True
                        print("Preview mode: Practice your gesture. Press 's' to start recording, 'q' to skip.")
                    elif key == ord('s'):
                        break
                    elif key == ord('q'):
                        logging.info(f"User skipped gesture {gesture}")
                        break

                if key == ord('q'):
                    break  # Move to next gesture

                # Initialize video writer
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out = cv2.VideoWriter(video_path, fourcc, fps, (resolution[0], resolution[1]))
                if not out.isOpened():
                    logging.error(f"Failed to initialize video writer for {video_path}")
                    print(f"Error: Failed to initialize video writer for {video_path}")
                    raise RuntimeError("Video writer initialization failed")

                # Capture video
                start_time = time.time()
                valid_frames = 0
                total_frames = 0
                while (time.time() - start_time) < video_duration:
                    ret, frame = cap.read()
                    if not ret:
                        logging.warning("Failed to capture frame during video recording")
                        print("Warning: Failed to capture frame, continuing...")
                        continue

                    # Check for hand presence for validation, but don't draw landmarks
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = hands.process(frame_rgb)
                    if results.multi_hand_landmarks:
                        valid_frames += 1

                    # Write frame to video
                    out.write(frame)
                    total_frames += 1

                    # Display frame with annotations
                    display_frame = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_LINEAR)
                    cv2.putText(
                        display_frame, f"Gesture: {gesture}, Sample: {sample_idx + 1}, Time: {time.time() - start_time:.1f}/{video_duration:.1f}s",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
                    )
                    cv2.putText(
                        display_frame, f"Valid frames: {valid_frames}/{total_frames}",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
                    )
                    cv2.imshow('Data Collection', display_frame)

                    key = cv2.waitKey(10) & 0xFF
                    if key == ord('q'):
                        print(f"\nStopped recording for {gesture}. Retry sample (r), move to next sample (n), or exit (e)?")
                        response = input("Enter r/n/e: ").strip().lower()
                        out.release()
                        if response == 'r':
                            logging.info(f"User chose to retry sample {sample_idx + 1} for {gesture}")
                            os.remove(video_path)
                            sample_idx -= 1
                            break
                        elif response == 'n':
                            logging.info(f"User chose to move to next sample from {gesture}, sample {sample_idx + 1}")
                            break
                        else:
                            logging.info("Data collection terminated by user")
                            print("Exiting data collection.")
                            raise SystemExit

                # Validate video quality
                out.release()
                min_valid_frames = 1 if is_static else int(total_frames * 0.5)
                if total_frames == 0 or valid_frames < min_valid_frames:
                    print(f"Warning: Low hand detection rate ({valid_frames}/{total_frames}) for sample {sample_idx + 1} of {gesture}.")
                    print("Retry sample (r), keep sample (k), or skip to next gesture (s)?")
                    response = input("Enter r/k/s: ").strip().lower()
                    if response == 'r':
                        logging.warning(f"Retrying sample {sample_idx + 1} for {gesture} due to low hand detection rate")
                        os.remove(video_path)
                        sample_idx -= 1
                        continue
                    elif response == 's':
                        logging.info(f"User skipped to next gesture from {gesture}")
                        os.remove(video_path)
                        break
                    elif response != 'k':
                        logging.warning(f"Invalid input '{response}', keeping sample {sample_idx + 1} for {gesture}")

                print(f"Collected video with {total_frames} frames ({valid_frames} valid) for sample {sample_idx + 1} of {gesture}")
                logging.info(f"Saved video: {video_path} with {valid_frames}/{total_frames} valid frames")

    except SystemExit:
        pass
    except Exception as e:
        logging.error(f"Error during data collection: {str(e)}")
        print(f"Error: {str(e)}")
        raise
    finally:
        if 'cap' in locals() and cap.isOpened():
            cap.release()
        cv2.destroyAllWindows()
        if 'hands' in locals():
            hands.close()
        logging.info("Video data collection completed")

if __name__ == "__main__":
    main()