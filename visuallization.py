import cv2
import mediapipe as mp
import logging
from datetime import datetime

# Setup logging
def setup_logging(log_dir="logs", log_level="INFO"):
    """Configure logging with timestamped log file."""
    import os
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"landmark_vis_numbers_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    logging.basicConfig(
        filename=log_file,
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s - %(levelname)s - %(message)s"
    )
    logging.info("Logging initialized for landmark visualization with numbers")

def initialize_mediapipe(min_detection_confidence=0.5):
    """Initialize MediaPipe Hands and drawing utilities."""
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,  # Real-time processing
        max_num_hands=1,          # Detect one hand
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=0.5
    )
    mp_drawing = mp.solutions.drawing_utils
    return hands, mp_drawing

def draw_landmark_numbers(frame, hand_landmarks, image_width, image_height):
    """Draw landmark numbers on the frame."""
    for idx, landmark in enumerate(hand_landmarks.landmark):
        # Convert normalized coordinates to pixel coordinates
        x = int(landmark.x * image_width)
        y = int(landmark.y * image_height)
        # Draw the landmark number
        cv2.putText(
            frame,
            str(idx),
            (x + 5, y + 5),  # Offset slightly to avoid overlapping the landmark dot
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,              # Font scale
            (255, 255, 0),    # Yellow text
            1                 # Thickness
        )

def main():
    """Main function to capture video and visualize MediaPipe hand landmarks with numbers."""
    try:
        # Setup logging
        setup_logging()

        # Initialize MediaPipe
        hands, mp_drawing = initialize_mediapipe()
        logging.info("MediaPipe Hands initialized")

        # Initialize webcam
        cap = cv2.VideoCapture("http://192.168.1.64:8080/video")  # Use default webcam
        if not cap.isOpened():
            logging.error("Failed to open webcam")
            raise RuntimeError("Failed to open webcam")
        logging.info("Webcam initialized")

        # Create resizable OpenCV window
        cv2.namedWindow("Hand Landmarks with Numbers", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Hand Landmarks with Numbers", 1280, 720)  # Initial window size

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                logging.warning("Failed to read frame")
                break

            # Get frame dimensions
            image_height, image_width = frame.shape[:2]

            # Convert frame to RGB for MediaPipe
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(frame_rgb)

            # Draw landmarks, connections, and numbers
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw landmarks and connections
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp.solutions.hands.HAND_CONNECTIONS,
                        mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=4),  # Green landmark dots
                        mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2)                   # Red connections
                    )
                    # Draw landmark numbers
                    draw_landmark_numbers(frame, hand_landmarks, image_width, image_height)

            # Display frame
            cv2.putText(frame, "Press 'q' to quit", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow("Hand Landmarks with Numbers", frame)

            # Exit on 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except Exception as e:
        logging.error(f"Visualization failed: {str(e)}")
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