"""
Collect images for CNN training
Press 'a' for ALERT, 'd' for DROWSY
"""

import cv2
import os
import time

def collect_data():
    alert_dir = 'data/raw/alert'
    drowsy_dir = 'data/raw/drowsy'
    
    os.makedirs(alert_dir, exist_ok=True)
    os.makedirs(drowsy_dir, exist_ok=True)
    
    cap = cv2.VideoCapture(0)
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    
    print("="*50)
    print("DATA COLLECTION FOR CNN TRAINING")
    print("="*50)
    print("Press 'a' - ALERT (eyes open, normal)")
    print("Press 'd' - DROWSY (eyes closed, tired)")
    print("Press 'q' - Quit")
    print("\nCollect at least 100 images per class!\n")
    
    alert_count = len(os.listdir(alert_dir))
    drowsy_count = len(os.listdir(drowsy_dir))
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5)
        
        face_roi = frame
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            face_roi = frame[y:y+h, x:x+w]
        
        info = f"ALERT: {alert_count} | DROWSY: {drowsy_count}"
        cv2.putText(frame, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, "Press 'a' | 'd' | 'q'", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        cv2.imshow('Collect Data', frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('a') and len(faces) > 0:
            filename = f"alert_{alert_count+1}.jpg"
            cv2.imwrite(os.path.join(alert_dir, filename), face_roi)
            alert_count += 1
            print(f"Saved ALERT: {filename} ({alert_count})")
        
        elif key == ord('d') and len(faces) > 0:
            filename = f"drowsy_{drowsy_count+1}.jpg"
            cv2.imwrite(os.path.join(drowsy_dir, filename), face_roi)
            drowsy_count += 1
            print(f"Saved DROWSY: {filename} ({drowsy_count})")
        
        elif key == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print(f"\n✅ Collection complete! Alert: {alert_count}, Drowsy: {drowsy_count}")

if __name__ == "__main__":
    collect_data()