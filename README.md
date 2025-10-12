Real Car Model Object Detection & License Plate Recognition
End-to-end deep learning system for detecting vehicles, classifying their make/model, and recognizing license plates using modern architectures like YOLO, MobileNetV2, and OCR.
1. Project Overview
-This project implements a real-time vehicle analysis system that can:
-Detect vehicles in images or video (cars, SUVs, trucks).
-Classify make & model of vehicles (e.g., Toyota Camry, BMW 3-Series).
-Detect & Read License Plates using OCR with preprocessing and regex-based validation.
-It is suitable for traffic surveillance, smart parking, automated toll systems, and security applications.
2. Key Features
-Vehicle detection using YOLOv5/YOLOv8
-Fine-grained car model classification (MobileNetV2)
-License plate detection & OCR (EasyOCR / CRNN)
-Image, video & webcam support
-Modular pipeline with ready-to-use scripts
[ Input Image / Video ]
          │
          ▼
   [1️ Vehicle Detection – YOLO]
          │ (bounding boxes)
          ▼
[2️ Vehicle Crop → Car Model Classification (MobileNetV2)]
          │
          ▼
[3️ License Plate Detection → OCR Preprocessing → Text Extraction]
          │
          ▼
       [ Output JSON / Annotated Frame ]
   Component           Technology Used            
 ------------------ | -------------------------- 
 Vehicle Detection   YOLOv5-small            
 Car Classification  MobileNetV2 
 Plate OCR           EasyOCR   
 Preprocessing       OpenCV                     
 Framework           PyTorch                    
5. Datasets
Stanford Cars Dataset (196 car classes – make/model)
Custom Vehicle Detection Dataset (COCO/VOC format)
License Plate Dataset (OpenALPR or custom plate images)
 Model                       Weight File            
 ------------------------- | ---------------------- 
 Vehicle Detector          | `yolov5s.pt`           
 Car Classifier            | `mobilenetv2_cars.pth` 
 Plate Detector (optional) | `plate_detector.pth`   


For the car images dataset : https://www.kaggle.com/datasets/eduardo4jesus/stanford-cars-dataset/data
