import cv2

# Try index 0, 1, 2... until you find the correct one
cap = cv2.VideoCapture(1)  # Replace 1 with 0, 2, etc., if needed

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    cv2.imshow("DroidCam Feed", frame)

    if cv2.waitKey(1) == 27:  # Press Esc to exit
        break

cap.release()
cv2.destroyAllWindows()
