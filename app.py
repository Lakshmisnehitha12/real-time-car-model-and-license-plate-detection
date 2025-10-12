!pip install ultralytics easyocr --quiet
from PIL import Image, ImageDraw, ImageFont
import torch
from torchvision import transforms, models
from ultralytics import YOLO
from google.colab import files
import scipy.io
import easyocr

# --- Step 1: Upload image ---
uploaded = files.upload()
img_path = list(uploaded.keys())[0]

# --- Step 2: Device ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Step 3: Load YOLOv5 model for car detection ---
yolo_model = YOLO("yolov5s.pt")  # Pretrained YOLOv5 small model

# --- Step 4: Run YOLOv5 ---
results = yolo_model.predict(img_path)
boxes = results[0].boxes.xyxy.cpu().numpy()  # list of [x1, y1, x2, y2]

# --- Step 5: Load MobileNetV2 for car model classification ---
num_classes = 196
model = models.mobilenet_v2(weights=None)
model.classifier[1] = torch.nn.Linear(model.last_channel, num_classes)
checkpoint_path = "stanford_cars/checkpoints/mobilenetv2_best.pth"
model.load_state_dict(torch.load(checkpoint_path, map_location=device))
model.to(device)
model.eval()

# --- Step 6: Load class names ---
mat = scipy.io.loadmat("stanford_cars/car_devkit/devkit/cars_meta.mat")
class_names = [c[0] for c in mat['class_names'][0]]

# --- Step 7: Image transforms ---
test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# --- Step 8: Load image ---
img = Image.open(img_path).convert("RGB")
draw = ImageDraw.Draw(img)

# --- Step 9: Font settings ---
font = ImageFont.load_default()

# --- Step 10: Initialize EasyOCR reader ---
reader = easyocr.Reader(['en'])

# --- Step 11: Process each detected car ---
for box in boxes:
    x1, y1, x2, y2 = map(int, box)

    # Crop car for classification
    car_crop = img.crop((x1, y1, x2, y2))
    input_img = test_transform(car_crop).unsqueeze(0).to(device)

    # Predict car model
    with torch.no_grad():
        output = model(input_img)
        pred_class = output.argmax(1).item()
        class_name = class_names[pred_class]

    # Draw bounding box around car
    draw.rectangle([x1, y1, x2, y2], outline="red", width=4)

    # Draw car model label
    draw.text((x1, y1 - 15), class_name, font=font, fill="yellow", stroke_width=2, stroke_fill="black")

    # --- Detect license plate using EasyOCR ---
    # Crop the car area for OCR (optional: you can enlarge slightly for better detection)
    car_np = torch.tensor(transforms.ToTensor()(car_crop).numpy()*255, dtype=torch.uint8).permute(1,2,0).numpy()

    ocr_results = reader.readtext(car_np)

    # Draw detected plates
    for (bbox, text, conf) in ocr_results:
        # bbox = [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]
        plate_x1 = int(min([p[0] for p in bbox])) + x1
        plate_y1 = int(min([p[1] for p in bbox])) + y1
        plate_x2 = int(max([p[0] for p in bbox])) + x1
        plate_y2 = int(max([p[1] for p in bbox])) + y1

        # Draw green rectangle for plate
        draw.rectangle([plate_x1, plate_y1, plate_x2, plate_y2], outline="green", width=3)
        draw.text((plate_x1, plate_y1 - 10), text, font=font, fill="lime", stroke_width=1, stroke_fill="black")

# --- Step 12: Save output ---
output_path = "predicts_image_with_plate.jpg"
img.save(output_path)
print("Saved output image at:", output_path)