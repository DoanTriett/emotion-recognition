import torch
import cv2
from ultralytics import YOLO

#Load model
model = YOLO('yolov8n-face.pt')

#Open webcam
#return object to read frame from webcam
cap = cv2.VideoCapture(0) #0 is the default ID of webcam (there're many webcams)


while True: #read each frame
    #ret: boolen, True if read a frame successfully
    #frame: numpy array img with shape H*W*3 (BGR)
    ret, frame = cap.read()
    if not ret:
        break
    
    #result: a 
    #.xyxy --> size: [num_images][num_boxes, 6]
    #conf --> confident score
    #cls --> class ID (doesn't matter cause it is always 'face')
    result = model(frame)[0] #return a list of ultralytics.engine.results.Results object, chose the first one (because only 1 frame)
    """print(result.boxes)
    break"""
    
    #draw bounding boxes
    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = box.conf[0]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2) #draw green line bbox with thickness=2
        
        # label at upleft corner of bbox
        cv2.putText(frame, 'face', (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (0, 0, 255), 2)
    
    cv2.imshow('face detection', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'): #press q to quit. wait 1ms to check
        break
    

cv2.release()
cv2.destroyAllWindows()
        
    
        
    
        
    
