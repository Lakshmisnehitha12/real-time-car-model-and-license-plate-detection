!pip install ultralytics easyocr gradio --quiet

from PIL import Image, ImageDraw, ImageFont
import torch
from torchvision import transforms, models
from ultralytics import YOLO
import scipy.io
import easyocr
import gradio as gr

# --- Device ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- YOLOv5 for car detection ---
yolo_model = YOLO("yolov5s.pt")

# --- MobileNetV2 for car classification ---
num_classes = 196
model = models.mobilenet_v2(weights=None)
model.classifier[1] = torch.nn.Linear(model.last_channel, num_classes)
checkpoint_path = "stanford_cars/checkpoints/mobilenetv2_best.pth"  # <-- Make sure this file exists in Colab
model.load_state_dict(torch.load(checkpoint_path, map_location=device))
model.to(device)
model.eval()

# --- Load class names ---
mat = scipy.io.loadmat("stanford_cars/car_devkit/devkit/cars_meta.mat")
class_names = [c[0] for c in mat['class_names'][0]]

# --- Image transforms ---
test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# --- EasyOCR reader ---
reader = easyocr.Reader(['en'])

# --- Pipeline function ---
def process_image(input_image):
    img = Image.fromarray(input_image).convert("RGB")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    # Run YOLOv5
    results = yolo_model.predict(img, verbose=False)
    boxes = results[0].boxes.xyxy.cpu().numpy()

    for box in boxes:
        x1, y1, x2, y2 = map(int, box)

        # Crop car
        car_crop = img.crop((x1, y1, x2, y2))
        input_img = test_transform(car_crop).unsqueeze(0).to(device)

        # Predict car model
        with torch.no_grad():
            output = model(input_img)
            pred_class = output.argmax(1).item()
            class_name = class_names[pred_class]

        # Draw bounding box + label
        draw.rectangle([x1, y1, x2, y2], outline="red", width=4)
        draw.text((x1, y1 - 15), class_name, font=font, fill="yellow", stroke_width=2, stroke_fill="black")

        # License plate OCR
        car_np = torch.tensor(transforms.ToTensor()(car_crop).numpy()*255, dtype=torch.uint8).permute(1,2,0).numpy()
        ocr_results = reader.readtext(car_np)

        for (bbox, text, conf) in ocr_results:
            plate_x1 = int(min([p[0] for p in bbox])) + x1
            plate_y1 = int(min([p[1] for p in bbox])) + y1
            plate_x2 = int(max([p[0] for p in bbox])) + x1
            plate_y2 = int(max([p[1] for p in bbox])) + y1

            draw.rectangle([plate_x1, plate_y1, plate_x2, plate_y2], outline="green", width=3)
            draw.text((plate_x1, plate_y1 - 10), text, font=font, fill="lime", stroke_width=1, stroke_fill="black")

    return img

# --- Gradio Interface ---
demo = gr.Interface(
    fn=process_image,
    inputs=gr.Image(type="numpy", label="Upload Car Image"),
    outputs=gr.Image(type="pil", label="Predicted Output"),
    title="Car Model & License Plate Detection",
    description="Upload a car image → Detect car(s) → Classify model → Recognize license plate."
)

demo.launch(share=True)

