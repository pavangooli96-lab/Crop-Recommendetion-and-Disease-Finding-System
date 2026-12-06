"""
app.py
------
Main Flask web application for the AI Based Crop Recomendation And Plant Disese Finding System.
Handles authentication, session management, ML crop prediction, agricultural
service bookings, and SQLite persistence.
"""

import base64
from datetime import date, datetime
from functools import wraps
import io
import os
import re
import sys
import uuid

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from PIL import Image, UnidentifiedImageError
from werkzeug.security import check_password_hash, generate_password_hash

from database import (
    cancel_booking,
    check_duplicate_user,
    create_booking,
    create_expert,
    create_notification,
    create_user,
    get_all_experts,
    get_booking_by_id,
    get_conversation_messages,
    get_expert_by_id,
    get_expert_conversation_summaries,
    get_unread_notification_count,
    get_user_bookings,
    get_user_by_id,
    get_user_by_identifier,
    get_user_disease_detections,
    get_user_notifications,
    get_user_recommendations,
    init_db,
    mark_all_notifications_read,
    mark_conversation_read,
    mark_notification_read,
    save_disease_detection,
    save_expert_message,
    save_recommendation,
    update_user_password,
)
from disease_model import predict_disease
from model import CROP_KNOWLEDGE, SOIL_TYPES, predict_crop

DISEASE_UPLOAD_DIR = os.path.join(BASE_DIR, "static", "uploads", "diseases")
SAMPLE_LEAF_DIR = os.path.join(BASE_DIR, "static", "images", "samples")
ALLOWED_IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}
os.makedirs(DISEASE_UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
app.secret_key = os.environ.get(
    "FLASK_SECRET_KEY", "agro-ai-crop-recommendation-secret-key-2026"
)

EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
USERNAME_REGEX = re.compile(r"^[A-Za-z0-9_.]{3,30}$")

SERVICE_TYPES = [
    "Soil Testing & Nutrient Analysis",
    "Agronomist Consultation",
    "Seed & Fertilizer Supply",
    "Irrigation & Drip Setup",
    "Pest & Crop Protection Advisory",
    "Precision Farming & Drone Survey",
]

CROP_LIST = sorted(info["display_name"] for info in CROP_KNOWLEDGE.values())

# Ensure database tables exist at application startup
init_db()


@app.context_processor
def inject_notification_context():
    """Make unread notification counts and recent alerts available to all templates."""
    user_id = session.get("user_id")
    if not user_id:
        return {
            "unread_notification_count": 0,
            "recent_notifications": [],
        }
    return {
        "unread_notification_count": get_unread_notification_count(user_id),
        "recent_notifications": get_user_notifications(user_id, limit=8),
    }


def _ensure_welcome_notification(user_id: int, username: str) -> None:
    """Create an initial agriculture expert welcome notification for new sessions if none exist."""
    if get_user_notifications(user_id, limit=1):
        return
    experts = get_all_experts()
    lead_expert = experts[0] if experts else None
    expert_id = lead_expert["id"] if lead_expert else None
    expert_name = lead_expert["name"] if lead_expert else "Agriculture Expert Team"
    create_notification(
        user_id=user_id,
        expert_id=expert_id,
        title=f"Welcome message from {expert_name}",
        message=(
            f"Hello {username}! Our certified agriculture experts are available to review "
            "your soil NPK reports and leaf disease scans. Start a conversation anytime."
        ),
        category="expert",
        link_url=url_for("experts", expert_id=expert_id) if expert_id else url_for("experts"),
    )


def _build_expert_reply(expert, user_message: str, subject: str, user_id: int) -> str:
    """Generate a contextual agriculture expert response using the user's farm history."""
    msg_lower = f"{subject} {user_message}".lower()
    recs = get_user_recommendations(user_id)
    scans = get_user_disease_detections(user_id)
    latest_rec = recs[0] if recs else None
    latest_scan = scans[0] if scans else None

    guidance_parts = [f"Thank you for contacting {expert['name']} ({expert['title']})."]

    if any(w in msg_lower for w in ("disease", "leaf", "spot", "blight", "rust", "mildew", "pest", "yellow", "curl", "rot")):
        if latest_scan:
            guidance_parts.append(
                f"I reviewed your latest leaf scan ({latest_scan['crop_name']}: "
                f"{latest_scan['predicted_disease']}, {latest_scan['confidence']}% confidence, "
                f"{latest_scan['severity']} severity)."
            )
        guidance_parts.append(
            "Isolate heavily affected leaves, avoid overhead watering in the evening, and apply a "
            "recommended targeted fungicide or neem-based bio-spray at early morning."
        )
    elif any(w in msg_lower for w in ("soil", "npk", "nitrogen", "phosphorus", "potassium", "ph", "fertilizer", "crop", "yield", "rain")):
        if latest_rec:
            guidance_parts.append(
                f"Based on your latest soil report for {latest_rec['location']} "
                f"(N:{latest_rec['nitrogen']:.0f} P:{latest_rec['phosphorus']:.0f} K:{latest_rec['potassium']:.0f}, "
                f"pH {latest_rec['ph']:.1f}, {latest_rec['soil_type']}), {latest_rec['recommended_crop']} is well suited."
            )
        guidance_parts.append(
            "Split nitrogen applications across basal and vegetative stages, and incorporate "
            "organic compost to stabilize soil pH and moisture retention."
        )
    elif any(w in msg_lower for w in ("water", "irrigat", "drip", "moisture")):
        guidance_parts.append(
            "Use early-morning drip irrigation cycles to maintain root-zone moisture without "
            "increasing leaf-surface humidity, which helps prevent fungal outbreaks."
        )
    else:
        guidance_parts.append(
            f"With my focus on {expert['specialization']}, I recommend sharing your crop stage, "
            "soil type, or a leaf scan photo here so I can tailor exact dosage and schedule advice."
        )

    guidance_parts.append(
        f"You can also reach me directly at {expert['phone']} or {expert['email']} ({expert['availability']})."
    )
    return " ".join(guidance_parts)


def login_required(view_func):
    """Redirect unauthenticated visitors to the login page."""

    @wraps(view_func)
    def wrapped_view(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in to access this page.", "warning")
            return redirect(url_for("login"))
        return view_func(*args, **kwargs)

    return wrapped_view


def validate_mobile(mobile_raw: str) -> tuple[bool, str]:
    """Validate and normalize a mobile phone number (10 to 15 digits)."""
    cleaned = re.sub(r"[\s\-()]", "", mobile_raw.strip())
    digits = cleaned[1:] if cleaned.startswith("+") else cleaned
    if not digits.isdigit() or not (10 <= len(digits) <= 15):
        return False, mobile_raw
    return True, cleaned


def parse_float_field(
    raw_value: str, label: str, min_val: float, max_val: float
) -> tuple[float | None, str | None]:
    """Parse and range-check a floating-point form field."""
    try:
        val = float(raw_value)
    except (TypeError, ValueError):
        return None, f"{label} must be a valid number."
    if not (min_val <= val <= max_val):
        return None, f"{label} must be between {min_val} and {max_val}."
    return val, None


@app.route("/")
def index():
    """Redirect root URL to dashboard if authenticated, otherwise to login."""
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    """Handle user authentication via email or username."""
    if "user_id" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        identifier = request.form.get("identifier", "").strip()
        password = request.form.get("password", "")

        if not identifier or not password:
            flash("Please enter both your email/username and password.", "danger")
            return render_template("login.html", identifier=identifier)

        user = get_user_by_identifier(identifier)
        if user and check_password_hash(user["password"], password):
            session.clear()
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            session["full_name"] = user["full_name"]
            _ensure_welcome_notification(user["id"], user["username"])
            flash(f"Welcome back, {user['username']}!", "success")
            return redirect(url_for("dashboard"))

        flash("Invalid email/username or password. Please try again.", "danger")
        return render_template("login.html", identifier=identifier)

    return render_template("login.html", identifier="")


@app.route("/forgot-password", methods=["POST"])
def forgot_password():
    """Verify user email + username and update their hashed password."""
    email = request.form.get("reset_email", "").strip()
    username = request.form.get("reset_username", "").strip()
    new_password = request.form.get("new_password", "")
    confirm_new_password = request.form.get("confirm_new_password", "")

    if not email or not username or not new_password or not confirm_new_password:
        flash("All password reset fields are required.", "danger")
        return redirect(url_for("login"))

    if len(new_password) < 6:
        flash("New password must be at least 6 characters long.", "danger")
        return redirect(url_for("login"))

    if new_password != confirm_new_password:
        flash("New passwords do not match.", "danger")
        return redirect(url_for("login"))

    password_hash = generate_password_hash(new_password)
    if update_user_password(email, username, password_hash):
        flash(
            "Your password has been reset successfully. Please log in with your new password.",
            "success",
        )
    else:
        flash(
            "No matching account was found for that email and username combination.",
            "danger",
        )
    return redirect(url_for("login"))


@app.route("/signup", methods=["GET", "POST"])
def signup():
    """Handle new user registration with validation and password hashing."""
    if "user_id" in session:
        return redirect(url_for("dashboard"))

    form_data = {
        "full_name": "",
        "email": "",
        "mobile": "",
        "username": "",
    }

    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip()
        mobile = request.form.get("mobile", "").strip()
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        form_data = {
            "full_name": full_name,
            "email": email,
            "mobile": mobile,
            "username": username,
        }

        errors = []
        if len(full_name) < 2:
            errors.append("Full name must be at least 2 characters long.")
        if not EMAIL_REGEX.match(email):
            errors.append("Please enter a valid email address.")
        valid_mobile, normalized_mobile = validate_mobile(mobile)
        if not valid_mobile:
            errors.append("Please enter a valid 10 to 15 digit mobile number.")
        if not USERNAME_REGEX.match(username):
            errors.append(
                "Username must be 3–30 characters (letters, numbers, underscore, or dot)."
            )
        if len(password) < 6:
            errors.append("Password must be at least 6 characters long.")
        if password != confirm_password:
            errors.append("Passwords do not match.")

        if not errors:
            dup_error = check_duplicate_user(email, username)
            if dup_error:
                errors.append(dup_error)

        if errors:
            for err in errors:
                flash(err, "danger")
            return render_template("signup.html", form_data=form_data)

        password_hash = generate_password_hash(password)
        create_user(full_name, email, normalized_mobile, username, password_hash)
        flash(
            "Registration successful! Your account is ready—please log in.",
            "success",
        )
        return redirect(url_for("login"))

    return render_template("signup.html", form_data=form_data)


@app.route("/logout")
def logout():
    """Clear user session and redirect to the login page."""
    session.clear()
    flash("You have been logged out safely.", "info")
    return redirect(url_for("login"))


@app.route("/dashboard")
@login_required
def dashboard():
    """Display user dashboard, quick actions, saved recommendations, and booking stats."""
    user_id = session["user_id"]
    user = get_user_by_id(user_id)
    if not user:
        session.clear()
        return redirect(url_for("login"))

    recommendations = get_user_recommendations(user_id)
    bookings = get_user_bookings(user_id)
    disease_scans = get_user_disease_detections(user_id)

    confirmed_bookings = sum(1 for b in bookings if b["status"] == "Confirmed")
    latest_crop = recommendations[0]["recommended_crop"] if recommendations else "None yet"
    latest_disease = (
        disease_scans[0]["predicted_disease"] if disease_scans else "No scans yet"
    )

    return render_template(
        "dashboard.html",
        user=user,
        recommendations=recommendations,
        bookings=bookings,
        disease_scans=disease_scans,
        total_recommendations=len(recommendations),
        total_bookings=len(bookings),
        confirmed_bookings=confirmed_bookings,
        total_disease_scans=len(disease_scans),
        latest_crop=latest_crop,
        latest_disease=latest_disease,
    )


@app.route("/recommendation", methods=["GET", "POST"])
@login_required
def recommendation():
    """AI Crop Recommendation form and ML prediction result display."""
    form_values = {
        "nitrogen": "",
        "phosphorus": "",
        "potassium": "",
        "temperature": "",
        "humidity": "",
        "ph": "",
        "rainfall": "",
        "soil_type": "",
        "location": "",
    }
    prediction_result = None

    if request.method == "POST":
        for key in form_values:
            form_values[key] = request.form.get(key, "").strip()

        errors = []
        nitrogen, err = parse_float_field(form_values["nitrogen"], "Nitrogen (N)", 0, 200)
        if err:
            errors.append(err)
        phosphorus, err = parse_float_field(
            form_values["phosphorus"], "Phosphorus (P)", 0, 200
        )
        if err:
            errors.append(err)
        potassium, err = parse_float_field(
            form_values["potassium"], "Potassium (K)", 0, 250
        )
        if err:
            errors.append(err)
        temperature, err = parse_float_field(
            form_values["temperature"], "Temperature", -5, 60
        )
        if err:
            errors.append(err)
        humidity, err = parse_float_field(form_values["humidity"], "Humidity", 0, 100)
        if err:
            errors.append(err)
        ph, err = parse_float_field(form_values["ph"], "Soil pH", 0, 14)
        if err:
            errors.append(err)
        rainfall, err = parse_float_field(
            form_values["rainfall"], "Rainfall", 0, 1000
        )
        if err:
            errors.append(err)

        soil_type = form_values["soil_type"]
        location = form_values["location"]
        if soil_type not in SOIL_TYPES:
            errors.append("Please select a valid soil type.")
        if len(location) < 2:
            errors.append("Please enter your farm location (city, district, or state).")

        if errors:
            for e in errors:
                flash(e, "danger")
            return render_template(
                "recommendation.html",
                soil_types=SOIL_TYPES,
                form_values=form_values,
                result=None,
            )

        try:
            prediction_result = predict_crop(
                nitrogen=nitrogen,
                phosphorus=phosphorus,
                potassium=potassium,
                temperature=temperature,
                humidity=humidity,
                ph=ph,
                rainfall=rainfall,
                soil_type=soil_type,
            )
            save_recommendation(
                user_id=session["user_id"],
                nitrogen=nitrogen,
                phosphorus=phosphorus,
                potassium=potassium,
                temperature=temperature,
                humidity=humidity,
                ph=ph,
                rainfall=rainfall,
                soil_type=soil_type,
                location=location,
                recommended_crop=prediction_result["recommended_crop"],
            )
            experts_list = get_all_experts()
            agronomist = experts_list[0] if experts_list else None
            if agronomist:
                crop_name_rec = prediction_result["recommended_crop"]
                create_notification(
                    user_id=session["user_id"],
                    expert_id=agronomist["id"],
                    title=f"Agronomist Note for {crop_name_rec}",
                    message=(
                        f"{agronomist['name']} can review your {soil_type} NPK profile "
                        f"in {location} for optimal {crop_name_rec} yield."
                    ),
                    category="expert",
                    link_url=url_for(
                        "experts",
                        expert_id=agronomist["id"],
                        topic=f"Crop Recommendation: {crop_name_rec}",
                    ),
                )
            flash(
                f"AI Prediction Complete: {prediction_result['recommended_crop']} "
                "is recommended and saved to your profile.",
                "success",
            )
        except FileNotFoundError as exc:
            flash(str(exc), "danger")
        except Exception as exc:
            flash(f"Prediction failed: {exc}", "danger")

    return render_template(
        "recommendation.html",
        soil_types=SOIL_TYPES,
        form_values=form_values,
        result=prediction_result,
    )


@app.route("/booking", methods=["GET", "POST"])
@login_required
def booking():
    """Agricultural consultation and service booking page."""
    user = get_user_by_id(session["user_id"])
    today_str = date.today().isoformat()

    prefill_crop = request.args.get("crop", "").strip()
    prefill_location = request.args.get("location", "").strip()
    prefill_service = request.args.get("service", "").strip()

    form_data = {
        "customer_name": user["full_name"] if user else "",
        "mobile": user["mobile"] if user else "",
        "email": user["email"] if user else "",
        "selected_crop": prefill_crop,
        "booking_date": today_str,
        "service_type": prefill_service if prefill_service in SERVICE_TYPES else "",
        "location": prefill_location,
        "requirements": "",
    }
    confirmed_booking = None

    if request.method == "POST":
        for key in form_data:
            form_data[key] = request.form.get(key, "").strip()

        errors = []
        if len(form_data["customer_name"]) < 2:
            errors.append("Customer name must be at least 2 characters.")
        valid_mobile, normalized_mobile = validate_mobile(form_data["mobile"])
        if not valid_mobile:
            errors.append("Please enter a valid 10 to 15 digit mobile number.")
        if not EMAIL_REGEX.match(form_data["email"]):
            errors.append("Please enter a valid email address.")
        if not form_data["selected_crop"]:
            errors.append("Please select or enter a crop.")
        if not form_data["booking_date"]:
            errors.append("Please choose a booking date.")
        else:
            try:
                chosen_date = datetime.strptime(
                    form_data["booking_date"], "%Y-%m-%d"
                ).date()
                if chosen_date < date.today():
                    errors.append("Booking date cannot be in the past.")
            except ValueError:
                errors.append("Invalid booking date format.")
        if form_data["service_type"] not in SERVICE_TYPES:
            errors.append("Please select a valid agricultural service type.")
        if len(form_data["location"]) < 2:
            errors.append("Please enter the service location.")

        if errors:
            for e in errors:
                flash(e, "danger")
            return render_template(
                "booking.html",
                form_data=form_data,
                crops=CROP_LIST,
                service_types=SERVICE_TYPES,
                min_date=today_str,
                confirmed_booking=None,
            )

        booking_id = create_booking(
            user_id=session["user_id"],
            customer_name=form_data["customer_name"],
            mobile=normalized_mobile,
            email=form_data["email"],
            selected_crop=form_data["selected_crop"],
            booking_date=form_data["booking_date"],
            service_type=form_data["service_type"],
            location=form_data["location"],
            requirements=form_data["requirements"],
            status="Confirmed",
        )
        confirmed_booking = get_booking_by_id(booking_id, session["user_id"])
        experts_list = get_all_experts()
        assigned_expert = experts_list[0] if experts_list else None
        create_notification(
            user_id=session["user_id"],
            expert_id=assigned_expert["id"] if assigned_expert else None,
            title=f"Booking #BK-{booking_id:04d} Confirmed",
            message=(
                f"Your {form_data['service_type']} request for {form_data['selected_crop']} "
                f"on {form_data['booking_date']} is scheduled. Message an expert anytime for prep tips."
            ),
            category="booking",
            link_url=url_for(
                "experts",
                expert_id=assigned_expert["id"] if assigned_expert else 1,
                topic=f"Service Booking #BK-{booking_id:04d}: {form_data['service_type']}",
            ),
        )
        flash(
            f"Booking #BK-{booking_id:04d} has been confirmed and saved!",
            "success",
        )

    return render_template(
        "booking.html",
        form_data=form_data,
        crops=CROP_LIST,
        service_types=SERVICE_TYPES,
        min_date=today_str,
        confirmed_booking=confirmed_booking,
    )


@app.route("/booking-history")
@login_required
def booking_history():
    """Display all bookings made by the logged-in user."""
    bookings = get_user_bookings(session["user_id"])
    return render_template("booking_history.html", bookings=bookings)


@app.route("/booking/cancel/<int:booking_id>", methods=["POST"])
@login_required
def cancel_user_booking(booking_id: int):
    """Cancel an active booking owned by the logged-in user."""
    if cancel_booking(booking_id, session["user_id"]):
        flash(f"Booking #BK-{booking_id:04d} has been cancelled.", "info")
    else:
        flash("Unable to cancel this booking.", "warning")
    return redirect(url_for("booking_history"))


def _save_validated_leaf_image(pil_img: Image.Image) -> str:
    """Save a validated RGB leaf image to the disease uploads directory and return filename."""
    os.makedirs(DISEASE_UPLOAD_DIR, exist_ok=True)
    filename = f"leaf_{uuid.uuid4().hex[:12]}.png"
    save_path = os.path.join(DISEASE_UPLOAD_DIR, filename)
    pil_img.convert("RGB").save(save_path, format="PNG")
    return filename


@app.route("/disease-detection", methods=["GET", "POST"])
@login_required
def disease_detection():
    """Leaf disease diagnosis page supporting both image upload and live camera capture."""
    user_id = session["user_id"]
    selected_crop = "General / Auto-Detect"
    detection_result = None
    analyzed_image_url = None
    capture_source_used = "upload"

    if request.method == "POST":
        selected_crop = request.form.get("crop_name", "General / Auto-Detect").strip() or "General / Auto-Detect"
        captured_data = request.form.get("captured_image", "").strip()
        sample_name = request.form.get("sample_image", "").strip()
        uploaded_file = request.files.get("leaf_image")

        pil_image = None
        try:
            if captured_data.startswith("data:image/") and ";base64," in captured_data:
                capture_source_used = "camera"
                _, b64_payload = captured_data.split(";base64,", 1)
                raw_bytes = base64.b64decode(b64_payload)
                pil_image = Image.open(io.BytesIO(raw_bytes))
            elif uploaded_file and uploaded_file.filename:
                capture_source_used = "upload"
                ext = (
                    uploaded_file.filename.rsplit(".", 1)[-1].lower()
                    if "." in uploaded_file.filename
                    else ""
                )
                if ext not in ALLOWED_IMAGE_EXTENSIONS:
                    flash(
                        "Unsupported image format. Please upload PNG, JPG, JPEG, WEBP, or BMP.",
                        "danger",
                    )
                    pil_image = None
                else:
                    pil_image = Image.open(uploaded_file.stream)
            elif sample_name:
                safe_name = os.path.basename(sample_name)
                sample_path = os.path.join(SAMPLE_LEAF_DIR, safe_name)
                if os.path.exists(sample_path):
                    capture_source_used = "sample"
                    pil_image = Image.open(sample_path)
                else:
                    flash("Selected sample leaf image was not found.", "danger")
            else:
                flash(
                    "Please upload a leaf image or capture one using the camera before scanning.",
                    "warning",
                )

            if pil_image is not None:
                saved_filename = _save_validated_leaf_image(pil_image)
                saved_path = os.path.join(DISEASE_UPLOAD_DIR, saved_filename)
                detection_result = predict_disease(saved_path, crop_name=selected_crop)
                analyzed_image_url = url_for(
                    "static", filename=f"uploads/diseases/{saved_filename}"
                )

                save_disease_detection(
                    user_id=user_id,
                    crop_name=selected_crop,
                    image_filename=saved_filename,
                    capture_source=capture_source_used,
                    predicted_disease=detection_result["predicted_disease"],
                    confidence=detection_result["confidence"],
                    severity=detection_result["severity"],
                )
                if detection_result["predicted_disease"] != "Healthy":
                    experts_list = get_all_experts()
                    pathologist = experts_list[1] if len(experts_list) > 1 else (experts_list[0] if experts_list else None)
                    if pathologist:
                        create_notification(
                            user_id=user_id,
                            expert_id=pathologist["id"],
                            title=f"Plant Expert Alert: {detection_result['display_name']}",
                            message=(
                                f"{pathologist['name']} recommends reviewing your {selected_crop} leaf scan "
                                f"({detection_result['confidence']}% confidence, {detection_result['severity']} severity)."
                            ),
                            category="expert",
                            link_url=url_for(
                                "experts",
                                expert_id=pathologist["id"],
                                topic=f"Leaf Disease: {detection_result['display_name']} ({selected_crop})",
                            ),
                        )
                flash(
                    f"Leaf scan complete: {detection_result['display_name']} "
                    f"({detection_result['confidence']}% confidence).",
                    "success" if detection_result["predicted_disease"] == "Healthy" else "info",
                )
        except UnidentifiedImageError:
            flash("The selected file is not a valid readable image.", "danger")
        except FileNotFoundError as exc:
            flash(str(exc), "danger")
        except Exception as exc:
            flash(f"Disease analysis failed: {exc}", "danger")

    history = get_user_disease_detections(user_id)
    return render_template(
        "disease_detection.html",
        crops=CROP_LIST,
        selected_crop=selected_crop,
        result=detection_result,
        image_url=analyzed_image_url,
        capture_source=capture_source_used,
        history=history,
    )


@app.route("/experts")
@login_required
def experts():
    """Agriculture experts contact directory, live conversation, and notifications."""
    user_id = session["user_id"]
    expert_summaries = get_expert_conversation_summaries(user_id)
    selected_expert_id = request.args.get("expert_id", type=int)
    prefill_topic = request.args.get("topic", "").strip()

    active_expert = None
    if expert_summaries:
        if selected_expert_id:
            active_expert = next(
                (e for e in expert_summaries if e["id"] == selected_expert_id), None
            )
        if active_expert is None:
            active_expert = expert_summaries[0]

    messages = []
    if active_expert:
        if selected_expert_id:
            mark_conversation_read(user_id, active_expert["id"])
            expert_summaries = get_expert_conversation_summaries(user_id)
        messages = get_conversation_messages(user_id, active_expert["id"])

    notifications = get_user_notifications(user_id, limit=25)
    return render_template(
        "experts.html",
        experts=expert_summaries,
        active_expert=active_expert,
        messages=messages,
        notifications=notifications,
        prefill_topic=prefill_topic,
    )


@app.route("/experts/add", methods=["POST"])
@login_required
def add_expert():
    """Add a new agriculture expert contact to the directory."""
    name = request.form.get("name", "").strip()
    title = request.form.get("title", "").strip()
    specialization = request.form.get("specialization", "").strip()
    languages = request.form.get("languages", "English, Hindi").strip() or "English, Hindi"
    phone = request.form.get("phone", "").strip()
    email = request.form.get("email", "").strip()
    availability = request.form.get("availability", "Online • Mon–Sat, 9 AM – 6 PM").strip()
    bio = request.form.get("bio", "").strip()

    try:
        experience_years = int(request.form.get("experience_years", "5"))
        if experience_years < 0 or experience_years > 60:
            raise ValueError
    except ValueError:
        experience_years = 5

    valid_phone, normalized_phone = validate_mobile(phone)
    errors = []
    if len(name) < 2:
        errors.append("Expert name must be at least 2 characters.")
    if len(title) < 2:
        errors.append("Expert role/title is required.")
    if len(specialization) < 3:
        errors.append("Please specify the expert's specialization.")
    if not valid_phone:
        errors.append("Please enter a valid 10 to 15 digit expert phone number.")
    if not EMAIL_REGEX.match(email):
        errors.append("Please enter a valid expert email address.")

    if errors:
        for err in errors:
            flash(err, "danger")
        return redirect(url_for("experts"))

    if not bio:
        bio = f"Certified {title} specializing in {specialization}."

    new_expert_id = create_expert(
        name=name,
        title=title,
        specialization=specialization,
        experience_years=experience_years,
        languages=languages,
        phone=normalized_phone,
        email=email,
        availability=availability or "Online • Mon–Sat, 9 AM – 6 PM",
        bio=bio,
    )
    create_notification(
        user_id=session["user_id"],
        expert_id=new_expert_id,
        title=f"New Agriculture Expert Added: {name}",
        message=f"{name} ({title}) is now available in your Agriculture Experts directory.",
        category="expert",
        link_url=url_for("experts", expert_id=new_expert_id),
    )
    flash(f"Added agriculture expert {name} to your contacts.", "success")
    return redirect(url_for("experts", expert_id=new_expert_id))


@app.route("/experts/<int:expert_id>/send", methods=["POST"])
@login_required
def send_expert_message(expert_id: int):
    """Send a message to an agriculture expert and generate an expert reply + notification."""
    user_id = session["user_id"]
    expert = get_expert_by_id(expert_id)
    is_ajax = (
        request.headers.get("X-Requested-With") == "XMLHttpRequest"
        or request.is_json
        or "application/json" in request.headers.get("Accept", "")
    )

    if not expert:
        if is_ajax:
            return jsonify({"ok": False, "error": "Agriculture expert not found."}), 404
        flash("Agriculture expert not found.", "danger")
        return redirect(url_for("experts"))

    if request.is_json:
        payload = request.get_json(silent=True) or {}
        subject = str(payload.get("subject", "")).strip()
        message_text = str(payload.get("message", "")).strip()
    else:
        subject = request.form.get("subject", "").strip()
        message_text = request.form.get("message", "").strip()

    if len(message_text) < 2:
        if is_ajax:
            return jsonify({"ok": False, "error": "Please enter a message before sending."}), 400
        flash("Please enter a message before sending.", "warning")
        return redirect(url_for("experts", expert_id=expert_id))

    # Mark any previous messages in this thread read before adding the new turn
    mark_conversation_read(user_id, expert_id)

    user_msg_id = save_expert_message(
        user_id=user_id,
        expert_id=expert_id,
        sender_role="user",
        subject=subject,
        message=message_text,
        is_read=1,
    )

    reply_text = _build_expert_reply(expert, message_text, subject, user_id)
    expert_msg_id = save_expert_message(
        user_id=user_id,
        expert_id=expert_id,
        sender_role="expert",
        subject=subject,
        message=reply_text,
        is_read=0,
    )

    notif_title = f"New reply from {expert['name']}"
    notif_message = reply_text[:135] + ("..." if len(reply_text) > 135 else "")
    notif_id = create_notification(
        user_id=user_id,
        expert_id=expert_id,
        title=notif_title,
        message=notif_message,
        category="expert",
        link_url=url_for("experts", expert_id=expert_id),
    )

    if is_ajax:
        messages = get_conversation_messages(user_id, expert_id)
        user_msg = next((m for m in messages if m["id"] == user_msg_id), None)
        expert_msg = next((m for m in messages if m["id"] == expert_msg_id), None)
        return jsonify(
            {
                "ok": True,
                "user_message": {
                    "id": user_msg_id,
                    "subject": subject,
                    "message": message_text,
                    "created_at": user_msg["created_at"] if user_msg else "Just now",
                },
                "expert_reply": {
                    "id": expert_msg_id,
                    "expert_name": expert["name"],
                    "expert_title": expert["title"],
                    "avatar_initials": expert["avatar_initials"],
                    "message": reply_text,
                    "created_at": expert_msg["created_at"] if expert_msg else "Just now",
                },
                "notification": {
                    "id": notif_id,
                    "title": notif_title,
                    "message": notif_message,
                    "link_url": url_for("experts", expert_id=expert_id),
                },
                "unread_count": get_unread_notification_count(user_id),
            }
        )

    flash(f"Message sent! {expert['name']} has replied and sent you a notification.", "success")
    return redirect(url_for("experts", expert_id=expert_id))


@app.route("/api/notifications")
@login_required
def api_notifications():
    """Return unread notification count and recent notifications as JSON."""
    user_id = session["user_id"]
    rows = get_user_notifications(user_id, limit=10)
    return jsonify(
        {
            "unread_count": get_unread_notification_count(user_id),
            "notifications": [
                {
                    "id": row["id"],
                    "title": row["title"],
                    "message": row["message"],
                    "category": row["category"],
                    "link_url": row["link_url"] or url_for("experts"),
                    "is_read": bool(row["is_read"]),
                    "expert_name": row["expert_name"],
                    "created_at": row["created_at"],
                }
                for row in rows
            ],
        }
    )


@app.route("/notifications/<int:notification_id>/read", methods=["POST", "GET"])
@login_required
def read_notification(notification_id: int):
    """Mark a single notification as read and redirect or return JSON."""
    user_id = session["user_id"]
    mark_notification_read(notification_id, user_id)

    if request.headers.get("X-Requested-With") == "XMLHttpRequest" or request.is_json:
        return jsonify({"ok": True, "unread_count": get_unread_notification_count(user_id)})

    next_url = request.args.get("next") or request.form.get("next") or url_for("experts")
    if not next_url.startswith("/"):
        next_url = url_for("experts")
    return redirect(next_url)


@app.route("/notifications/read-all", methods=["POST"])
@login_required
def read_all_notifications():
    """Mark all notifications and unread expert messages as read."""
    user_id = session["user_id"]
    mark_all_notifications_read(user_id)
    if request.headers.get("X-Requested-With") == "XMLHttpRequest" or request.is_json:
        return jsonify({"ok": True, "unread_count": 0})
    flash("All notifications marked as read.", "info")
    return redirect(request.referrer or url_for("experts"))


if __name__ == "__main__":
    init_db()
    app.run(host="127.0.0.1", port=5000, debug=True)
