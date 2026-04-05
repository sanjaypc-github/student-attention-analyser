import cv2
import numpy as np
try:
    import mediapipe as mp
    # Initialize MediaPipe Face Mesh
    mp_face_mesh = mp.solutions.face_mesh
    mp_drawing = mp.solutions.drawing_utils
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    MEDIAPIPE_AVAILABLE = True
except Exception as e:
    print(f"MediaPipe initialization failed: {e}")
    print("Falling back to rule-based detection...")
    MEDIAPIPE_AVAILABLE = False

IMG_SIZE = 224
cap = cv2.VideoCapture(0)

# Load Haar Cascades for fallback
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

def get_head_pose(landmarks, img_w, img_h):
    """Calculate head pose angles from facial landmarks"""
    # Key points for head pose estimation
    nose_tip = landmarks[1]
    chin = landmarks[152]
    left_eye = landmarks[33]
    right_eye = landmarks[263]
    left_mouth = landmarks[61]
    right_mouth = landmarks[291]
    
    # Convert to pixel coordinates
    nose_2d = (int(nose_tip.x * img_w), int(nose_tip.y * img_h))
    chin_2d = (int(chin.x * img_w), int(chin.y * img_h))
    
    # Calculate eye center
    eye_center_x = (left_eye.x + right_eye.x) / 2
    eye_center_y = (left_eye.y + right_eye.y) / 2
    
    # Calculate mouth center
    mouth_center_x = (left_mouth.x + right_mouth.x) / 2
    mouth_center_y = (left_mouth.y + right_mouth.y) / 2
    
    # Vertical alignment (looking down vs straight)
    vertical_ratio = (nose_tip.y - eye_center_y) / (chin.y - eye_center_y) if (chin.y - eye_center_y) != 0 else 0
    
    # Horizontal alignment (looking left/right vs straight)
    horizontal_ratio = abs(nose_tip.x - 0.5) * 2  # Distance from center
    
    return vertical_ratio, horizontal_ratio

def calculate_eye_aspect_ratio(landmarks, eye_indices):
    """Calculate Eye Aspect Ratio to detect if eyes are open"""
    # Get eye landmark points
    points = [landmarks[i] for i in eye_indices]
    
    # Vertical distances
    v1 = np.linalg.norm(np.array([points[1].x, points[1].y]) - np.array([points[5].x, points[5].y]))
    v2 = np.linalg.norm(np.array([points[2].x, points[2].y]) - np.array([points[4].x, points[4].y]))
    
    # Horizontal distance
    h = np.linalg.norm(np.array([points[0].x, points[0].y]) - np.array([points[3].x, points[3].y]))
    
    # Eye aspect ratio
    ear = (v1 + v2) / (2.0 * h) if h != 0 else 0
    return ear

# Eye landmark indices for MediaPipe
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

print("Starting Student Attention Analyzer...")
print("Instructions:")
print("- Look at the camera directly = FOCUSED (Green)")
print("- Look away, down, or distracted = DISTRACTED (Red)")
print("- Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    h, w, _ = frame.shape
    
    if MEDIAPIPE_AVAILABLE:
        # MediaPipe method
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)
        
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                landmarks = face_landmarks.landmark
                
                # Get head pose
                vertical_ratio, horizontal_ratio = get_head_pose(landmarks, w, h)
                
                # Calculate eye aspect ratios
                left_ear = calculate_eye_aspect_ratio(landmarks, LEFT_EYE)
                right_ear = calculate_eye_aspect_ratio(landmarks, RIGHT_EYE)
                avg_ear = (left_ear + right_ear) / 2
                
                # Scoring system for attention
                attention_score = 0
                reasons = []
                
                # Check head pose (60% weight)
                if abs(vertical_ratio - 0.5) < 0.15 and horizontal_ratio < 0.15:
                    attention_score += 60
                    reasons.append("Head: Good")
                else:
                    reasons.append("Head: Off")
                
                # Check eyes open (40% weight)
                if avg_ear > 0.2:
                    attention_score += 40
                    reasons.append("Eyes: Open")
                else:
                    reasons.append("Eyes: Closed")
                
                # Determine focused/distracted
                if attention_score >= 60:
                    label = f"FOCUSED ({attention_score}%)"
                    color = (0, 255, 0)
                else:
                    label = f"DISTRACTED ({attention_score}%)"
                    color = (0, 0, 255)
                
                # Draw face mesh
                mp_drawing.draw_landmarks(
                    image=frame,
                    landmark_list=face_landmarks,
                    connections=mp_face_mesh.FACEMESH_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing.DrawingSpec(color=color, thickness=1)
                )
                
                # Draw bounding box
                x_coords = [int(landmark.x * w) for landmark in landmarks]
                y_coords = [int(landmark.y * h) for landmark in landmarks]
                x_min, x_max = min(x_coords), max(x_coords)
                y_min, y_max = min(y_coords), max(y_coords)
                
                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, 3)
                
                # Display label
                cv2.putText(frame, label, (x_min, y_min - 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
                
                # Display detailed info
                info_text = " | ".join(reasons)
                cv2.putText(frame, info_text, (x_min, y_min - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    else:
        # Fallback: Eye detection method
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(100, 100))
        
        for (x, y, w_face, h_face) in faces:
            roi_gray = gray[y:y+h_face, x:x+w_face]
            roi_color = frame[y:y+h_face, x:x+w_face]
            
            # Detect eyes in face region
            eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
            
            # Scoring based on eye detection
            attention_score = 0
            reasons = []
            
            # Check if 2 eyes are detected (facing forward)
            if len(eyes) >= 2:
                attention_score = 80
                reasons.append("Eyes: Detected (2)")
                label = f"FOCUSED ({attention_score}%)"
                color = (0, 255, 0)
            elif len(eyes) == 1:
                attention_score = 50
                reasons.append("Eyes: Partial (1)")
                label = f"DISTRACTED ({attention_score}%)"
                color = (255, 165, 0)  # Orange
            else:
                attention_score = 20
                reasons.append("Eyes: Not visible")
                label = f"DISTRACTED ({attention_score}%)"
                color = (0, 0, 255)
            
            # Draw rectangles around eyes
            for (ex, ey, ew, eh) in eyes:
                cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (255, 255, 0), 2)
            
            # Draw face rectangle
            cv2.rectangle(frame, (x, y), (x+w_face, y+h_face), color, 3)
            
            # Display label
            cv2.putText(frame, label, (x, y - 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            
            # Display detailed info
            info_text = " | ".join(reasons)
            cv2.putText(frame, info_text, (x, y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    # Display instructions
    cv2.putText(frame, "Press 'q' to quit", (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    cv2.imshow("Student Attention Analyzer - Improved", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
if MEDIAPIPE_AVAILABLE:
    face_mesh.close()
