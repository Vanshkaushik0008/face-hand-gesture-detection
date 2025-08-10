import cv2

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Load your webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Convert to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Detect faces
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    
    for (x, y, w, h) in faces:
        # Draw rectangle around face
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        
        # Extract lower half of face (mouth+nose area)
        face_lower = frame[y + h//2 : y + h, x : x + w]
        
        # Convert to HSV for color analysis
        hsv = cv2.cvtColor(face_lower, cv2.COLOR_BGR2HSV)
        
        # Define range for skin color detection in HSV (simple heuristic)
        lower_skin = (0, 20, 70)
        upper_skin = (20, 255, 255)
        skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)
        
        # Calculate skin percentage in lower face
        skin_percent = (cv2.countNonZero(skin_mask) / (face_lower.shape[0] * face_lower.shape[1])) * 100
        
        # Simple rule: if skin percentage is low in lower face, assume mask is worn
        if skin_percent < 30:  
            label = "Mask"
            color = (0, 255, 0)  # Green box
        else:
            label = "No Mask"
            color = (0, 0, 255)  # Red box
        
        # Draw label and box
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    
    # Show frame
    cv2.imshow('Face Mask Detection - OpenCV Only', frame)
    
    # Exit on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()