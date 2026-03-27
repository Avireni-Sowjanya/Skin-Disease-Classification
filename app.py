import warnings
warnings.filterwarnings('ignore')

import os
import torch
import timm
import cv2
import numpy as np
from PIL import Image
from flask import Flask, render_template, request, redirect, url_for
import sqlite3
from torchvision import transforms
from ultralytics import YOLO



IMAGE_SIZE = 299
CLASS_NAMES = ['Arsenic', 'Eczema', 'Melanoma', 'Normal', 'Psoriasis']
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

UPLOAD_DIR = "static/uploads"
RESULT_DIR = "static/results"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

RECOMMENDATIONS = {
    "Arsenic": {
        "advice": [
            "Avoid exposure to contaminated water sources",
            "Consult a dermatologist for confirmatory tests",
            "Use protective clothing when exposed to chemicals",
        ],
        "diet": [
            "High-protein foods (eggs, lentils, fish)",
            "Vitamin A and C rich foods (carrots, oranges)",
            "Plenty of clean, filtered water",
        ]
    },

    "Eczema": {
        "advice": [
            "Keep skin moisturized regularly",
            "Avoid harsh soaps and allergens",
            "Use prescribed topical treatments if needed",
        ],
        "diet": [
            "Omega-3 rich foods (walnuts, flax seeds, fish)",
            "Probiotic foods (curd, yogurt)",
            "Avoid spicy and processed foods",
        ]
    },

    "Melanoma": {
        "advice": [
            "Consult an oncologist or dermatologist immediately",
            "Avoid direct sun exposure",
            "Do not delay biopsy or clinical evaluation",
        ],
        "diet": [
            "Antioxidant-rich foods (berries, green tea)",
            "Leafy vegetables and whole grains",
            "Avoid alcohol and smoking",
        ]
    },

    "Psoriasis": {
        "advice": [
            "Follow a consistent skincare routine",
            "Manage stress levels",
            "Use prescribed medications consistently",
        ],
        "diet": [
            "Anti-inflammatory foods (turmeric, ginger)",
            "Omega-3 fatty acids",
            "Limit sugar, red meat, and dairy",
        ]
    },

    "Normal": {
        "advice": [
            "Maintain healthy skin hygiene",
            "Use sunscreen regularly",
            "Stay hydrated",
        ],
        "diet": [
            "Balanced diet with fruits and vegetables",
            "Adequate water intake",
            "Limit junk food",
        ]
    }
}


app = Flask(__name__)


eval_tf = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
])


# Classification
cls_model = timm.create_model(
    "convnext_tiny",
    pretrained=False,
    num_classes=len(CLASS_NAMES)
)
cls_model.load_state_dict(
    torch.load("Models/convnext_tiny_final.pth", map_location=DEVICE)
)
cls_model.to(DEVICE).eval()

# Detection
yolo_model = YOLO("Models/best.pt")

#GradCAM
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(_, __, output):
            self.activations = output.detach()

        def backward_hook(_, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_backward_hook(backward_hook)

    def generate(self, x, class_idx):
        self.model.zero_grad()
        output = self.model(x)
        output[:, class_idx].backward()

        weights = self.gradients.mean(dim=(2,3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1)
        cam = torch.relu(cam)
        cam = cam[0].cpu().numpy()
        cam = cv2.resize(cam, (224,224))
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam

    def overlay_heatmap(self, img, heatmap):
        img = np.array(img.resize((224,224)))
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)
        return Image.fromarray(overlay)


@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["image"]
    img_path = os.path.join(UPLOAD_DIR, file.filename)
    file.save(img_path)

    #  YOLO DETECTION  #
    yolo_result = yolo_model(img_path)[0]
    det_img = yolo_result.plot()
    det_path = os.path.join(RESULT_DIR, "yolo_result.jpg")
    cv2.imwrite(det_path, det_img)

    #  CLASSIFICATION  #
    img = Image.open(img_path).convert("RGB")
    input_tensor = eval_tf(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = cls_model(input_tensor)
        probs = torch.softmax(logits, dim=1)
        conf, pred = torch.max(probs, 1)

    pred_class = CLASS_NAMES[pred.item()]
    confidence = round(conf.item() * 100, 2)

    #  GRADCAM  #
    cam = GradCAM(
        model=cls_model,
        target_layer=cls_model.stages[-1].blocks[-1]
    )
    heatmap = cam.generate(input_tensor, pred.item())
    cam_img = cam.overlay_heatmap(img, heatmap)
    cam_path = os.path.join(RESULT_DIR, "gradcam.jpg")
    cam_img.save(cam_path)
    rec = RECOMMENDATIONS[pred_class]

    return render_template(
        "result.html",
        original=img_path,
        detection=det_path,
        gradcam=cam_path,
        prediction=pred_class,
        confidence=confidence,
        advice=rec["advice"],
        diet=rec["diet"]
    )


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/home')
def home():
    return render_template('home.html')


@app.route('/graphs')
def graphs():
    return render_template('graphs.html')


@app.route('/logon')
def logon():
    return render_template('signup.html')

@app.route('/login')
def login():
    return render_template('signin.html')


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "GET":
        return render_template("signup.html")
    else:
        username = request.form.get('user','')
        name = request.form.get('name','')
        email = request.form.get('email','')
        number = request.form.get('mobile','')
        password = request.form.get('password','')

        # Server-side validation
        import re
        username_pattern = r'^.{6,}$'
        name_pattern = r'^[A-Za-z ]{3,}$'
        email_pattern = r'^[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}$'
        mobile_pattern = r'^[6-9][0-9]{9}$'
        password_pattern = r'^(?=.*\d)(?=.*[a-z])(?=.*[A-Z]).{8,}$'

        if not re.match(username_pattern, username):
            return render_template("signup.html", message="Username must be at least 6 characters.")
        if not re.match(name_pattern, name):
            return render_template("signup.html", message="Full Name must be at least 3 letters, only letters and spaces allowed.")
        if not re.match(email_pattern, email):
            return render_template("signup.html", message="Enter a valid email address.")
        if not re.match(mobile_pattern, number):
            return render_template("signup.html", message="Mobile must start with 6-9 and be 10 digits.")
        if not re.match(password_pattern, password):
            return render_template("signup.html", message="Password must be at least 8 characters, with an uppercase letter, a number, and a lowercase letter.")

        con = sqlite3.connect('signup.db')
        cur = con.cursor()
        cur.execute("SELECT 1 FROM info WHERE user = ?", (username,))
        if cur.fetchone():
            con.close()
            return render_template("signup.html", message="Username already exists. Please choose another.")
        
        cur.execute("insert into `info` (`user`,`name`, `email`,`mobile`,`password`) VALUES (?, ?, ?, ?, ?)",(username,name,email,number,password))
        con.commit()
        con.close()
        return render_template('signin.html')

@app.route("/signin", methods=["GET", "POST"])
def signin():
    if request.method == "GET":
        return render_template("signin.html")
    else:
        mail1 = request.form.get('user','')
        password1 = request.form.get('password','')
        con = sqlite3.connect('signup.db')
        cur = con.cursor()
        cur.execute("select `user`, `password` from info where `user` = ? AND `password` = ?",(mail1,password1,))
        data = cur.fetchone()

        if data == None:
            return render_template("signin.html", message="Invalid username or password.")    

        elif mail1 == 'admin' and password1 == 'admin':
            return render_template("home.html")

        elif mail1 == str(data[0]) and password1 == str(data[1]):
            return render_template("home.html")
        else:
            return render_template("signin.html", message="Invalid username or password.")


if __name__ == "__main__":
    app.run(debug=True)
