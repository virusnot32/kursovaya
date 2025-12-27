import base64

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = YOLO("models/best.pt")

@app.post("/detect")
async def detect_objects(
    file: UploadFile = File(...),
    conf_thres: float = Form(0.25),
    focal_length: float = Form(800.0),
    car_width: float = Form(1.8)
):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    results = model.predict(img, conf=conf_thres)
    
    logs = []
    
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            w_px = x2 - x1
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            conf = float(box.conf[0])
            
            distance_str = ""
            dist_val = None
            
            if label in ['car', 'truck', 'bus']: 
                dist_val = (car_width * focal_length) / w_px
                distance_str = f"{dist_val:.1f}m"
            
            color = (0, 255, 0) 
            if dist_val and dist_val < 10:
                color = (0, 0, 255)

            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            
            text = f"{label} {conf:.2f} {distance_str}"
            t_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0]
            c2 = x1 + t_size[0], y1 - t_size[1] - 3
            cv2.rectangle(img, (x1, y1), c2, color, -1)
            cv2.putText(img, text, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            logs.append({
                "object": label,
                "confidence": round(conf, 2),
                "distance": f"{dist_val:.2f} м" if dist_val else "—",
                "bbox": [int(x1), int(y1), int(x2), int(y2)]
            })

    _, encoded_img = cv2.imencode('.jpg', img)
    base64_str = base64.b64encode(encoded_img).decode('utf-8')

    return {
        "image": f"data:image/jpeg;base64,{base64_str}",
        "logs": logs
    }
