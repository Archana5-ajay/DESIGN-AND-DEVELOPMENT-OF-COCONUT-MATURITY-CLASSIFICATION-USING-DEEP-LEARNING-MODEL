import os
import cv2
import torch
import pickle
import requests
import numpy as np
from datetime import datetime
from PIL import Image
from flask import (Flask, render_template, request, redirect,
            session, jsonify, url_for, flash)
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from torchvision import transforms, models
from torch import nn

# ================================================================
#  CONFIG
# ================================================================
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH   = os.path.join(BASE_DIR, "fusion_model.pth")
ENCODER_PATH = os.path.join(BASE_DIR, "models", "weather_label_encoder.pkl")
SCALER_PATH  = os.path.join(BASE_DIR, "models", "weather_scaler.pkl")
TEMP_PATH    = os.path.join(BASE_DIR, "temp.jpg")  # absolute path — fixes working-dir bug

IMG_SIZE     = 224
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"

API_KEY      = "040d08b2634e0078514b078570f6c8d9"
WEATHER_URL  = "https://api.openweathermap.org/data/2.5/weather"

# ================================================================
#  FLASK + DB
# ================================================================
app = Flask(__name__)
app.secret_key = "super_secret_key"
app.config["SQLALCHEMY_DATABASE_URI"]        = f"sqlite:///{os.path.join(BASE_DIR, 'coconut.db')}"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
db = SQLAlchemy(app)

# ================================================================
#  DB MODELS
# ================================================================
class User(db.Model):
    id       = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100), unique=True)
    password = db.Column(db.String(200))

class Prediction(db.Model):
    id          = db.Column(db.Integer, primary_key=True)
    user_id     = db.Column(db.Integer)
    city        = db.Column(db.String(100))
    temperature = db.Column(db.Float)
    humidity    = db.Column(db.Float)
    rainfall    = db.Column(db.Float)
    sunshine    = db.Column(db.Float)
    wind_speed  = db.Column(db.Float)
    season      = db.Column(db.Integer)
    result      = db.Column(db.String(100))
    created_at  = db.Column(db.DateTime, default=datetime.utcnow)

# ================================================================
#  ML MODEL ARCHITECTURE
# ================================================================
class ImageExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = models.mobilenet_v2(weights=None)
        self.cnn.classifier = nn.Identity()
        self.contour_fc = nn.Sequential(
            nn.Linear(5, 32),
            nn.ReLU(),
            nn.Linear(32, 32)
        )

    def forward(self, img, cont):
        return torch.cat([self.cnn(img), self.contour_fc(cont)], dim=1)


class WeatherExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 32)
        )

    def forward(self, x):
        return self.net(x)


class FusionModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.img     = ImageExtractor()
        self.weather = WeatherExtractor()
        self.fc = nn.Sequential(
            nn.Linear(1312 + 32, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, img, cont, weather):
        x1 = self.img(img, cont)
        x2 = self.weather(weather)
        return self.fc(torch.cat([x1, x2], dim=1))

# ================================================================
#  LOAD ML ASSETS —
# ================================================================
label_encoder = None
scaler        = None
fusion_model  = None
NUM_CLASSES   = 0

def load_ml_assets():
    global label_encoder, scaler, fusion_model, NUM_CLASSES
    try:
        with open(ENCODER_PATH, "rb") as f:
            label_encoder = pickle.load(f)
        with open(SCALER_PATH, "rb") as f:
            scaler = pickle.load(f)
        NUM_CLASSES = len(label_encoder.classes_)
        print(f"✅ Encoder loaded — classes: {list(label_encoder.classes_)}")
    except FileNotFoundError as e:
        print(f"⚠️  Encoder/Scaler not found: {e}")
        return

    try:
        m = FusionModel(NUM_CLASSES).to(DEVICE)
        m.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE), strict=False)
        m.eval()
        fusion_model = m
        print("✅ Fusion model loaded successfully")
    except FileNotFoundError:
        print(f"⚠️  Model weights not found: {MODEL_PATH}")
    except Exception as e:
        print(f"⚠️  Model load error: {e}")

# ================================================================
#  IMAGE TRANSFORM
# ================================================================
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

# ================================================================
#  HELPERS
# ================================================================
def get_season(temp):
    if temp < 20:   return 0   # cool
    elif temp < 30: return 1   # moderate
    else:           return 2   # hot


def fetch_weather(city):
    
    try:
        params = {"q": city, "appid": API_KEY, "units": "metric"}
        res    = requests.get(WEATHER_URL, params=params, timeout=200)
        data   = res.json()
        if res.status_code != 200:
            print(f"Weather API error: {data.get('message', 'unknown')}")
            return None
        return {
            "temperature": data["main"]["temp"],
            "humidity":    data["main"]["humidity"],
            "rainfall":    data.get("rain", {}).get("1h", 0),
            "wind_speed":  data["wind"]["speed"],
            "sunshine":    8,
            "season":      get_season(data["main"]["temp"])
        }
    except Exception as e:
        print(f"Weather fetch error: {e}")
        return None


def extract_contour_features(path):
    img = cv2.imread(path)
    if img is None:
        return np.zeros(5, dtype=np.float32)
    gray        = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges       = cv2.Canny(gray, 100, 200)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros(5, dtype=np.float32)
    cnt   = max(contours, key=cv2.contourArea)
    area  = cv2.contourArea(cnt)
    peri  = cv2.arcLength(cnt, True)
    x, y, w, h = cv2.boundingRect(cnt)
    ratio = w / (h + 1e-5)
    return np.array([area, peri, w, h, ratio], dtype=np.float32)


def run_prediction(image_path, weather):
    """Run full fusion model inference. Returns (result_str, error_str)."""
    if fusion_model is None or label_encoder is None or scaler is None:
        return None, "Model is not loaded. Please check the server setup."
    try:
        img_tensor = transform(
            Image.open(image_path).convert("RGB")
        ).unsqueeze(0).to(DEVICE).float()

        contour_tensor = torch.tensor(
            extract_contour_features(image_path),
            dtype=torch.float32
        ).unsqueeze(0).to(DEVICE)

        base   = [weather["temperature"], weather["humidity"],
                weather["rainfall"],    weather["sunshine"],
                weather["wind_speed"]]
        onehot = [0, 0, 0]
        onehot[weather["season"]] = 1

        weather_arr    = np.array([base + onehot], dtype=np.float32)
        weather_tensor = torch.tensor(
            scaler.transform(weather_arr), dtype=torch.float32
        ).to(DEVICE)

        with torch.no_grad():
            out      = fusion_model(img_tensor, contour_tensor, weather_tensor)
            pred_idx = torch.argmax(out, dim=1).item()
            result   = label_encoder.inverse_transform([pred_idx])[0]

        return result, None
    except Exception as e:
        print(f"Prediction exception: {e}")
        return None, f"Prediction failed: {str(e)}"

# ================================================================
#  WEATHER API ENDPOINT 
# ================================================================
@app.route("/api/weather")
def api_weather():
    city = request.args.get("city", "").strip()
    if not city:
        return jsonify({"error": "City name is required"}), 400
    weather = fetch_weather(city)
    if weather is None:
        return jsonify({"error": "Could not fetch weather. Check city name."}), 400
    return jsonify(weather)

# ================================================================
#  ROUTES
# ================================================================

# --- HOME ---
@app.route("/")
def index():
    return render_template("index.html")


# --- REGISTER ---
@app.route("/register", methods=["GET", "POST"])
def register():
    if "user_id" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if not username or not password:
            flash("Both username and password are required.", "error")
            return render_template("register.html")

        if User.query.filter_by(username=username).first():
            flash("Username already exists. Choose another.", "error")
            return render_template("register.html")

        db.session.add(User(
            username=username,
            password=generate_password_hash(password)
        ))
        db.session.commit()
        flash("Account created successfully! Please log in.", "success")
        return redirect(url_for("login"))

    return render_template("register.html")


# --- LOGIN ---
@app.route("/login", methods=["GET", "POST"])
def login():
    if "user_id" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        user     = User.query.filter_by(username=username).first()

        if user and check_password_hash(user.password, password):
            session.permanent   = True          # session survives back button
            session["user_id"]  = user.id
            session["username"] = user.username
            return redirect(url_for("dashboard"))

        flash("Invalid username or password.", "error")
        return render_template("login.html")

    return render_template("login.html")


# --- LOGOUT ---
@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("index"))


# --- DASHBOARD ---
@app.route("/dashboard", methods=["GET", "POST"])
def dashboard():
    if "user_id" not in session:
        return redirect(url_for("login"))

    error = None

    if request.method == "POST":
        city = request.form.get("city", "").strip()
        file = request.files.get("image")

        if not city:
            error = "Please enter a city name."
        elif not file or file.filename == "":
            error = "Please upload a coconut image."
        else:
            weather = fetch_weather(city)
            if weather is None:
                error = f"Could not fetch weather for '{city}'. Check the city name."
            else:
                file.save(TEMP_PATH)                       # saved to absolute path
                prediction, pred_error = run_prediction(TEMP_PATH, weather)

                if pred_error:
                    error = pred_error
                else:
                    # Save to DB
                    db.session.add(Prediction(
                        user_id     = session["user_id"],
                        city        = city,
                        temperature = weather["temperature"],
                        humidity    = weather["humidity"],
                        rainfall    = weather["rainfall"],
                        sunshine    = weather["sunshine"],
                        wind_speed  = weather["wind_speed"],
                        season      = weather["season"],
                        result      = prediction
                    ))
                    db.session.commit()

                    # PRG pattern — store in session then redirect to GET
                    # Prevents form re-submission when user presses back button
                    session["last_prediction"] = prediction
                    session["last_city"]       = city
                    return redirect(url_for("dashboard"))

        # Only reach here on error — render with error message
        history = (Prediction.query
                .filter_by(user_id=session["user_id"])
                .order_by(Prediction.created_at.desc())
                .all())
        return render_template(
            "dashboard.html",
            prediction = None,
            last_city  = city,
            history    = history,
            error_msg  = error,
            username   = session.get("username", "User")
        )

    # GET — pop last result from session (works after redirect AND back button)
    prediction = session.pop("last_prediction", None)
    last_city  = session.pop("last_city", None)

    history = (Prediction.query
            .filter_by(user_id=session["user_id"])
            .order_by(Prediction.created_at.desc())
            .all())

    return render_template(
        "dashboard.html",
        prediction = prediction,
        last_city  = last_city,
        history    = history,
        error_msg  = None,
        username   = session.get("username", "User")
    )


# --- PRODUCTS ---
@app.route("/products")
def products():
    return render_template("product.html")


# --- FAQ ---
@app.route("/faq")
def faq():
    return render_template("faq.html")


# --- FORGOT PASSWORD ---
@app.route("/forgot", methods=["GET", "POST"])
def forgot():
    if request.method == "POST":
        username     = request.form.get("username", "").strip()
        new_password = request.form.get("new_password", "")
        user         = User.query.filter_by(username=username).first()

        if not user:
            flash("No account found with that username.", "error")
            return render_template("forgot.html")

        if not new_password:
            flash("Please enter a new password.", "error")
            return render_template("forgot.html")

        user.password = generate_password_hash(new_password)
        db.session.commit()
        flash("Password updated! Please log in.", "success")
        return redirect(url_for("login"))

    return render_template("forgot.html")

# ================================================================
#  RUN
# ================================================================
if __name__ == "__main__":
    with app.app_context():
        db.create_all()
        print("✅ CocoAI database ready")
        load_ml_assets()      # load model inside app context, after DB is ready
    app.run(debug=True)