from deepface import DeepFace
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import re
import time
import hmac
import hashlib
import secrets
import smtplib
import ssl
from email.message import EmailMessage
import base64
import cv2
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
from flask_mysqldb import MySQL
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import config

app = Flask(__name__)
app.secret_key = config.SECRET_KEY

app.config['MYSQL_HOST'] = config.MYSQL_HOST
app.config['MYSQL_USER'] = config.MYSQL_USER
app.config['MYSQL_PASSWORD'] = config.MYSQL_PASSWORD
app.config['MYSQL_DB'] = config.MYSQL_DB
mysql = MySQL(app)

UPLOAD_FOLDER = os.path.join('static', 'uploads')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# =========================================================
# FORGOT PASSWORD - EMAIL OTP SETTINGS AND HELPERS
# =========================================================
OTP_VALID_SECONDS = 600     # OTP is valid for 10 minutes
OTP_MAX_ATTEMPTS = 5        # wrong tries allowed per OTP
OTP_RESEND_SECONDS = 30     # wait before the OTP can be resent
PASSWORD_PATTERN = r'^(?=.*[!@#$%^&*(),.?":{}|<>]).{6,}$'


def _otp_hash(email, otp):
    """Keyed hash so the plain OTP is never stored in the session."""
    msg = f"{email.lower()}:{otp}".encode()
    return hmac.new(app.secret_key.encode(), msg, hashlib.sha256).hexdigest()


def send_otp_email(to_email, otp):
    """Send the OTP to the user's Gmail using your Gmail App Password."""
    msg = EmailMessage()
    msg['Subject'] = 'HopeBridge password reset OTP'
    msg['From'] = f"HopeBridge <{config.MAIL_USERNAME}>"
    msg['To'] = to_email
    msg.set_content(
        f"Your HopeBridge OTP is: {otp}\n\n"
        f"It is valid for {OTP_VALID_SECONDS // 60} minutes.\n"
        f"If you did not request a password reset, please ignore this email."
    )
    context = ssl.create_default_context()
    with smtplib.SMTP_SSL('smtp.gmail.com', 465, context=context) as server:
        server.login(config.MAIL_USERNAME, config.MAIL_APP_PASSWORD)
        server.send_message(msg)


def start_otp(email):
    """Generate an OTP, email it (only if the account exists) and remember it in the session.
    Returns True if the process worked, False if the email could not be sent."""
    cur = mysql.connection.cursor()
    cur.execute("SELECT id FROM users WHERE email = %s", (email,))
    user = cur.fetchone()
    cur.close()

    otp = f"{secrets.randbelow(1000000):06d}"
    if user:
        try:
            send_otp_email(email, otp)
        except Exception as e:
            print(f"[OTP] Could not send email: {e}")
            return False

    # Same session data whether or not the account exists, so the page never reveals which emails are registered.
    session['reset_otp'] = {
        'email': email,
        'hash': _otp_hash(email, otp),
        'expires': time.time() + OTP_VALID_SECONDS,
        'sent_at': time.time(),
        'attempts': 0,
    }
    return True


# =========================================================
# FACE RECOGNITION (OpenCV + DeepFace) - admin second-factor login
# =========================================================
# Division of labor:
#   - OpenCV:   opens/decodes webcam frames, finds the face region, and runs
#               quality checks (exactly one face, big enough, not blurry)
#               BEFORE anything is saved or sent to DeepFace.
#   - DeepFace: turns a good face crop into a numeric "embedding" (a list of
#               numbers that represents that face) at enrollment, and at
#               login compares a new embedding to the stored ones. This is
#               far more tolerant of background/lighting/angle/distance
#               changes than the old OpenCV-only (LBPH) matcher was.
#
# --- Configuration (change these, nothing else, to retune the system) ---
import json

DEEPFACE_MODEL = "Facenet"             # DeepFace model used to build face embeddings
DEEPFACE_DETECTOR_BACKEND = "opencv"   # fast, no extra downloads - good for a laptop webcam
RECOGNITION_THRESHOLD = 0.30           # cosine distance: LOWER = stricter match.
                                        # Typical same-person distance: 0.05-0.30
                                        # Typical different-person distance: 0.45+
NUM_ENROLL_ANGLES = 15                 # how many angles captured during enrollment
CAPTURE_INTERVAL = 30                  # seconds to wait between angle captures
MAX_FACES_PER_ADMIN = 2                # how many different people can enroll on one admin account
MIN_FACE_SIZE = 100                    # minimum face width/height in pixels (reject tiny/far faces)
BLUR_THRESHOLD = 60.0                  # minimum "sharpness" score (reject blurry frames)
MAX_FACE_ATTEMPTS = 3                  # failed login-verify attempts before forcing re-login

# Friendly instructions shown to the user for each of the 15 angles
ANGLE_LABELS = [
    "Face forward, neutral expression",
    "Face forward, slight smile",
    "Turn slightly left",
    "Turn left",
    "Turn further left",
    "Turn slightly right",
    "Turn right",
    "Turn further right",
    "Tilt chin slightly up",
    "Tilt head up",
    "Tilt chin slightly down",
    "Tilt head down",
    "Move slightly closer to the camera",
    "Move slightly further from the camera",
    "Face forward, relaxed expression",
]

FACE_DIR = os.path.join('face_data')
FACE_SAMPLES_DIR = os.path.join(FACE_DIR, 'samples')          # saved face-crop images (for reference/debugging)
FACE_EMBEDDINGS_DIR = os.path.join(FACE_DIR, 'embeddings')    # committed DeepFace embeddings, per admin
FACE_STAGING_DIR = os.path.join(FACE_DIR, 'staging')          # in-progress enrollment (not yet 15/15)
for _d in (FACE_SAMPLES_DIR, FACE_EMBEDDINGS_DIR, FACE_STAGING_DIR):
    os.makedirs(_d, exist_ok=True)

# The Haar cascade file ships next to app.py (see haarcascade_frontalface_default.xml).
# A relative path is used on purpose: OpenCV on Windows can fail to open files
# whose full path contains non-English folder names.
CASCADE_FILE = 'haarcascade_frontalface_default.xml'
FACE_CASCADE = cv2.CascadeClassifier(CASCADE_FILE)
if FACE_CASCADE.empty():
    FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + CASCADE_FILE)
if FACE_CASCADE.empty():
    print("WARNING: haarcascade_frontalface_default.xml not found - face detection will not work.")

# Try to import DeepFace. If it's missing or its first-run model download fails
# (e.g. no internet on this machine), the app still starts - enroll/verify
# routes will return a clear error instead of crashing the whole server.
DEEPFACE_AVAILABLE = True
DEEPFACE_IMPORT_ERROR = None
try:
    from deepface import DeepFace
except Exception as _e:
    DEEPFACE_AVAILABLE = False
    DEEPFACE_IMPORT_ERROR = str(_e)
    print(f"WARNING: DeepFace could not be imported ({_e}). "
          f"Run: pip install deepface tf-keras")


def decode_base64_image(data_url):
    """Turn a data URL from <canvas>.toDataURL() into an OpenCV BGR image (or None)."""
    try:
        header, encoded = data_url.split(',', 1)
        img_bytes = base64.b64decode(encoded)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def check_frame_quality(frame):
    """OpenCV-side gatekeeper, run BEFORE a frame is saved or sent to DeepFace.
    Returns (ok: bool, message: str, face_box: tuple|None)."""
    if frame is None:
        return False, "No image received from the camera.", None

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    if len(faces) == 0:
        return False, "No face detected. Center your face in the frame and ensure good lighting.", None
    if len(faces) > 1:
        return False, "More than one face is visible. Make sure only the admin is in frame.", None

    x, y, w, h = faces[0]
    if w < MIN_FACE_SIZE or h < MIN_FACE_SIZE:
        return False, "Face is too small / too far from the camera. Please move closer.", None

    face_crop_gray = gray[y:y + h, x:x + w]
    blur_score = cv2.Laplacian(face_crop_gray, cv2.CV_64F).var()
    if blur_score < BLUR_THRESHOLD:
        return False, "Image is too blurry. Hold still and ensure good lighting.", None

    return True, "ok", (x, y, w, h)


def get_face_embedding(frame):
    """Run DeepFace on a frame that has already passed check_frame_quality().
    Returns (embedding: list[float]|None, error_message: str|None)."""
    if not DEEPFACE_AVAILABLE:
        return None, "Face recognition engine (DeepFace) is not installed on this server."
    try:
        result = DeepFace.represent(
            img_path=frame,
            model_name=DEEPFACE_MODEL,
            detector_backend=DEEPFACE_DETECTOR_BACKEND,
            enforce_detection=True,
        )
        if not result:
            return None, "Could not read a face from this image. Please try again."
        return result[0]['embedding'], None
    except ValueError:
        # DeepFace's own detector disagreed with OpenCV's - treat as "no usable face"
        return None, "Could not read a face from this image. Please try again."
    except Exception as e:
        return None, f"Face recognition engine error: {e}"


def _cosine_distance(a, b):
    a = np.array(a, dtype=np.float64)
    b = np.array(b, dtype=np.float64)
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 1.0
    return 1.0 - float(np.dot(a, b) / denom)


def committed_embeddings_path(admin_id):
    return os.path.join(FACE_EMBEDDINGS_DIR, f'{admin_id}.json')


def staging_path(admin_id):
    return os.path.join(FACE_STAGING_DIR, f'{admin_id}.json')


def load_committed_embeddings(admin_id):
    """Returns {slot_number(str): [embedding, embedding, ...]} for this admin account."""
    path = committed_embeddings_path(admin_id)
    if not os.path.exists(path):
        return {}
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return {}



def enrolled_slot_count(admin_id):
    return len(load_committed_embeddings(admin_id))


def verify_admin_face(admin_id, frame):
    """Return (matched: bool, message: str) for a login attempt frame."""
    data = load_committed_embeddings(admin_id)
    if not data:
        return False, "Face ID has not been set up for this account yet."

    ok, msg, _box = check_frame_quality(frame)
    if not ok:
        return False, msg

    embedding, err = get_face_embedding(frame)
    if err:
        return False, err

    best_distance = None
    for _slot, embeddings in data.items():
        for stored in embeddings:
            d = _cosine_distance(embedding, stored)
            if best_distance is None or d < best_distance:
                best_distance = d

    print(f"[Face ID] best match distance = {best_distance:.3f} "
          f"(must be <= {RECOGNITION_THRESHOLD} to pass)")

    if best_distance is not None and best_distance <= RECOGNITION_THRESHOLD:
        return True, "Face verified."
    return False, "Face did not match. Please try again."
@app.context_processor
def inject_unread_count():
    if 'user_id' in session:
        cur = mysql.connection.cursor()
        cur.execute("SELECT COUNT(*) FROM notifications WHERE user_id=%s AND is_read=FALSE", (session['user_id'],))
        count = cur.fetchone()[0]
        cur.close()
        return {'unread_count': count}
    return {'unread_count': 0}


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        role = request.form.get('role')
        full_name = request.form.get('full_name', '').strip()
        email = request.form.get('email', '').strip()
        phone = request.form.get('phone', '').strip()
        address = request.form.get('address', '').strip()
        password = request.form.get('password', '')

        if not all([role, full_name, email, phone, address, password]):
            flash("Please fill in all fields.", "error")
            return render_template('register.html')

        if not re.match(PASSWORD_PATTERN, password):
            flash("Password must be at least 6 characters and include a special character.", "error")
            return render_template('register.html')

        cur = mysql.connection.cursor()
        cur.execute("SELECT id FROM users WHERE email = %s", (email,))
        if cur.fetchone():
            flash("An account with this email already exists.", "error")
            cur.close()
            return render_template('register.html')

        hashed_pw = generate_password_hash(password)
        cur.execute(
            "INSERT INTO users (full_name, email, phone, password, role, address) VALUES (%s,%s,%s,%s,%s,%s)",
            (full_name, email, phone, hashed_pw, role, address)
        )
        mysql.connection.commit()
        cur.close()

        flash("Account created successfully. Please log in.", "success")
        return redirect(url_for('login'))

    return render_template('register.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email', '').strip()
        password = request.form.get('password', '')

        cur = mysql.connection.cursor()
        cur.execute("SELECT id, full_name, password, role, face_enrolled FROM users WHERE email = %s", (email,))
        user = cur.fetchone()
        cur.close()

        if user and check_password_hash(user[2], password):
            if user[3] == 'admin':
                if not user[4]:
                    # First-time admin login: log in, then force Face ID setup
                    session['user_id'] = user[0]
                    session['full_name'] = user[1]
                    session['role'] = user[3]
                    flash("Please set up Face ID to secure your admin account.", "success")
                    return redirect(url_for('admin_face_enroll'))

                # Password OK, but face check (2nd factor) still required
                session['pending_admin_id'] = user[0]
                session['pending_admin_name'] = user[1]
                session['face_attempts'] = 0
                return redirect(url_for('admin_face_verify'))

            session['user_id'] = user[0]
            session['full_name'] = user[1]
            session['role'] = user[3]

            if user[3] == 'donor':
                return redirect(url_for('donor_dashboard'))
            else:
                return redirect(url_for('ngo_dashboard'))
        else:
            flash("Invalid email or password.", "error")
            return render_template('login.html')

    return render_template('login.html')


# =========================================================
# FORGOT PASSWORD (email OTP) - donor, NGO and admin
# Step 1: enter email  ->  Step 2: enter OTP  ->  Step 3: new password
# =========================================================
@app.route('/forgot-password', methods=['GET', 'POST'])
def forgot_password():
    if request.method == 'POST':
        email = request.form.get('email', '').strip()
        if not email:
            flash("Please enter your email.", "error")
            return render_template('forgot_password.html')

        session.pop('reset_verified_email', None)
        if not start_otp(email):
            flash("Could not send the OTP email right now. Please try again later.", "error")
            return render_template('forgot_password.html')

        flash("If this email is registered, an OTP has been sent to it.", "success")
        return redirect(url_for('verify_otp'))

    return render_template('forgot_password.html')


@app.route('/verify-otp', methods=['GET', 'POST'])
def verify_otp():
    record = session.get('reset_otp')
    if not record:
        return redirect(url_for('forgot_password'))

    if request.method == 'POST':
        entered = request.form.get('otp', '').strip()

        if time.time() > record['expires']:
            session.pop('reset_otp', None)
            flash("OTP expired. Please request a new one.", "error")
            return redirect(url_for('forgot_password'))

        if record['attempts'] >= OTP_MAX_ATTEMPTS:
            session.pop('reset_otp', None)
            flash("Too many wrong attempts. Please request a new OTP.", "error")
            return redirect(url_for('forgot_password'))

        if hmac.compare_digest(_otp_hash(record['email'], entered), record['hash']):
            session['reset_verified_email'] = record['email']
            session.pop('reset_otp', None)
            flash("OTP verified. Set your new password.", "success")
            return redirect(url_for('reset_password'))

        record['attempts'] += 1
        session['reset_otp'] = record
        left = OTP_MAX_ATTEMPTS - record['attempts']
        flash(f"Incorrect OTP. {left} attempt(s) left.", "error")
        return render_template('verify_otp.html', email=record['email'])

    return render_template('verify_otp.html', email=record['email'])


@app.route('/resend-otp')
def resend_otp():
    record = session.get('reset_otp')
    if not record:
        return redirect(url_for('forgot_password'))

    wait = OTP_RESEND_SECONDS - (time.time() - record['sent_at'])
    if wait > 0:
        flash(f"Please wait {int(wait) + 1} seconds before requesting another OTP.", "error")
        return redirect(url_for('verify_otp'))

    if start_otp(record['email']):
        flash("A new OTP has been sent if this email is registered.", "success")
    else:
        flash("Could not send the OTP email right now. Please try again later.", "error")
    return redirect(url_for('verify_otp'))


@app.route('/reset-password', methods=['GET', 'POST'])
def reset_password():
    email = session.get('reset_verified_email')
    if not email:
        flash("Please verify your email with an OTP first.", "error")
        return redirect(url_for('forgot_password'))

    if request.method == 'POST':
        new_password = request.form.get('new_password', '')
        confirm_password = request.form.get('confirm_password', '')

        if not new_password or not confirm_password:
            flash("Please fill in all fields.", "error")
            return render_template('reset_password.html', email=email)

        if new_password != confirm_password:
            flash("New password and confirm password do not match.", "error")
            return render_template('reset_password.html', email=email)

        if not re.match(PASSWORD_PATTERN, new_password):
            flash("Password must be at least 6 characters and include a special character.", "error")
            return render_template('reset_password.html', email=email)

        cur = mysql.connection.cursor()
        cur.execute("UPDATE users SET password=%s WHERE email=%s",
                    (generate_password_hash(new_password), email))
        mysql.connection.commit()
        cur.close()

        session.pop('reset_verified_email', None)
        flash("Password updated successfully. Please log in with your new password.", "success")
        return redirect(url_for('login'))

    return render_template('reset_password.html', email=email)


@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))


@app.route('/donor/dashboard')
def donor_dashboard():
    if session.get('role') != 'donor':
        return redirect(url_for('login'))

    cur = mysql.connection.cursor()
    cur.execute("SELECT COUNT(*) FROM equipment WHERE donor_id=%s", (session['user_id'],))
    total = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM equipment WHERE donor_id=%s AND status='Pending'", (session['user_id'],))
    pending = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM equipment WHERE donor_id=%s AND status='Accepted'", (session['user_id'],))
    accepted = cur.fetchone()[0]
    cur.close()

    return render_template('donor_dashboard.html', total=total, pending=pending, accepted=accepted)


@app.route('/donor/donate', methods=['GET', 'POST'])
def donor_donate():
    if session.get('role') != 'donor':
        return redirect(url_for('login'))

    if request.method == 'POST':
        name = request.form.get('name', '').strip()
        category = request.form.get('category', '').strip()
        condition_status = request.form.get('condition', '').strip()
        quantity = request.form.get('quantity', '').strip()
        description = request.form.get('description', '').strip()
        pickup_address = request.form.get('pickup_address', '').strip()
        image = request.files.get('image')

        if not all([name, category, condition_status, quantity, description, pickup_address]) or not image or image.filename == '':
            flash("Please fill in every field and upload an image before submitting.", "error")
            return render_template('donor_donate.html')

        if not allowed_file(image.filename):
            flash("Image must be PNG or JPG.", "error")
            return render_template('donor_donate.html')

        filename = secure_filename(image.filename)
        image.save(os.path.join(app.config['UPLOAD_FOLDER'], filename))

        cur = mysql.connection.cursor()
        cur.execute("""INSERT INTO equipment
            (donor_id, name, category, description, condition_status, quantity, pickup_address, image_path, status)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,'Pending')""",
            (session['user_id'], name, category, description, condition_status, quantity, pickup_address, filename))
        mysql.connection.commit()
        cur.close()

        flash("Donation submitted successfully!", "success")
        return redirect(url_for('donor_mydonations'))

    return render_template('donor_donate.html')
@app.route('/donor/mydonations')
def donor_mydonations():
    if session.get('role') != 'donor':
        return redirect(url_for('login'))

    cur = mysql.connection.cursor()
    cur.execute("""SELECT id, name, category, quantity, status, admin_feedback
                   FROM equipment WHERE donor_id=%s ORDER BY created_at DESC""", (session['user_id'],))
    donations = cur.fetchall()
    cur.close()
    return render_template('donor_mydonations.html', donations=donations)


@app.route('/donor/donation/delete/<int:eq_id>')
def donor_delete_donation(eq_id):
    if session.get('role') != 'donor':
        return redirect(url_for('login'))
    cur = mysql.connection.cursor()
    cur.execute("DELETE FROM equipment WHERE id=%s AND donor_id=%s", (eq_id, session['user_id']))
    mysql.connection.commit()
    cur.close()
    flash("Donation deleted.", "success")
    return redirect(url_for('donor_mydonations'))


@app.route('/donor/donation/edit/<int:eq_id>', methods=['GET', 'POST'])
def donor_edit_donation(eq_id):
    if session.get('role') != 'donor':
        return redirect(url_for('login'))

    cur = mysql.connection.cursor()
    if request.method == 'POST':
        name = request.form.get('name', '').strip()
        category = request.form.get('category', '').strip()
        quantity = request.form.get('quantity', '').strip()
        description = request.form.get('description', '').strip()

        if not all([name, category, quantity, description]):
            flash("Please fill in every field.", "error")
            return redirect(url_for('donor_edit_donation', eq_id=eq_id))

        cur.execute("""UPDATE equipment SET name=%s, category=%s, quantity=%s, description=%s, status='Pending'
                       WHERE id=%s AND donor_id=%s""",
                    (name, category, quantity, description, eq_id, session['user_id']))
        mysql.connection.commit()
        cur.close()
        flash("Donation updated and resubmitted for review.", "success")
        return redirect(url_for('donor_mydonations'))

    cur.execute("SELECT id, name, category, quantity, description FROM equipment WHERE id=%s AND donor_id=%s",
                (eq_id, session['user_id']))
    item = cur.fetchone()
    cur.close()
    return render_template('donor_edit_donation.html', item=item)
# =========================================================
# ADMIN DASHBOARD
# =========================================================
@app.route('/admin/dashboard')
def admin_dashboard():
    if session.get('role') != 'admin':
        return redirect(url_for('login'))

    cur = mysql.connection.cursor()
    cur.execute("SELECT COUNT(*) FROM equipment WHERE status='Pending'")
    pending_donations = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM requests WHERE status='Pending'")
    pending_requests = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM equipment WHERE status='Accepted'")
    total_inventory = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM users WHERE role='donor'")
    total_donors = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM users WHERE role='ngo'")
    total_ngo = cur.fetchone()[0]
    cur.close()

    return render_template('admin_dashboard.html',
        pending_donations=pending_donations, pending_requests=pending_requests,
        total_inventory=total_inventory, total_donors=total_donors, total_ngo=total_ngo)


# =========================================================
# ADMIN - FACE ID ENROLLMENT (15 angles, one capture per request,
# a CAPTURE_INTERVAL-second gap enforced by the page's own countdown)
# =========================================================
@app.route('/admin/face-enroll', methods=['GET'])
def admin_face_enroll():
    if session.get('role') != 'admin':
        return redirect(url_for('login'))

    admin_id = session['user_id']

    if enrolled_slot_count(admin_id) >= MAX_FACES_PER_ADMIN:
        flash(f"This admin account already has {MAX_FACES_PER_ADMIN} faces enrolled. "
              f"Reset an existing face before adding another.", "error")
        return redirect(url_for('admin_dashboard'))

    if not DEEPFACE_AVAILABLE:
        flash("Face recognition engine (DeepFace) is not installed on this server. "
              "Run: pip install deepface tf-keras", "error")
        return redirect(url_for('admin_dashboard'))

    # Starting the enrollment page always begins a fresh attempt at angle 1.
    # A half-finished staging file from a previous abandoned attempt is discarded.
    session['enroll_angle'] = 0
    stage_path = staging_path(admin_id)
    if os.path.exists(stage_path):
        os.remove(stage_path)

    return render_template('admin_face_enroll.html',
                           num_angles=NUM_ENROLL_ANGLES,
                           capture_interval=CAPTURE_INTERVAL,
                           first_angle_label=ANGLE_LABELS[0])


@app.route('/admin/face-enroll/capture', methods=['POST'])
def admin_face_enroll_capture():
    """Handles ONE angle per call. The browser calls this once per angle,
    CAPTURE_INTERVAL seconds apart. Returns what to show the user next."""
    if session.get('role') != 'admin':
        return jsonify(success=False, message="Please log in again."), 401

    admin_id = session['user_id']
    angle_index = session.get('enroll_angle', 0)   # 0-based

    if angle_index >= NUM_ENROLL_ANGLES:
        return jsonify(success=False, message="Enrollment already complete."), 400

    data = request.get_json(silent=True) or {}
    frame = decode_base64_image(data.get('image', ''))

    ok, msg, _box = check_frame_quality(frame)
    if not ok:
        # Quality check failed - this angle does NOT advance. Caller should retry.
        return jsonify(success=False, retry=True, message=msg,
                       angle_index=angle_index + 1, total=NUM_ENROLL_ANGLES,
                       angle_label=ANGLE_LABELS[angle_index])

    embedding, err = get_face_embedding(frame)
    if err:
        return jsonify(success=False, retry=True, message=err,
                       angle_index=angle_index + 1, total=NUM_ENROLL_ANGLES,
                       angle_label=ANGLE_LABELS[angle_index])

    # Good capture - also save the face crop as a reference image (useful for debugging)
    sample_dir = os.path.join(FACE_SAMPLES_DIR, str(admin_id))
    os.makedirs(sample_dir, exist_ok=True)
    x, y, w, h = _box
    gray_crop = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)[y:y + h, x:x + w]
    cv2.imwrite(os.path.join(sample_dir, f'staging_{angle_index}.jpg'), gray_crop)

    # Append this angle's embedding to the staging file for this admin account
    stage_path = staging_path(admin_id)
    staged = []
    if os.path.exists(stage_path):
        try:
            with open(stage_path) as f:
                staged = json.load(f)
        except Exception:
            staged = []
    staged.append(embedding)
    with open(stage_path, 'w') as f:
        json.dump(staged, f)

    angle_index += 1
    session['enroll_angle'] = angle_index

    if angle_index >= NUM_ENROLL_ANGLES:
        # All 15 angles captured - commit this person as a new slot on this admin account
        committed = load_committed_embeddings(admin_id)
        existing_slots = [int(k) for k in committed.keys()]
        new_slot = str(max(existing_slots, default=0) + 1)
        committed[new_slot] = staged
        with open(committed_embeddings_path(admin_id), 'w') as f:
            json.dump(committed, f)
        os.remove(stage_path)
        session.pop('enroll_angle', None)

        cur = mysql.connection.cursor()
        cur.execute("UPDATE users SET face_enrolled=TRUE WHERE id=%s", (admin_id,))
        mysql.connection.commit()
        cur.close()

        return jsonify(success=True, done=True,
                       message=f"Angle {NUM_ENROLL_ANGLES} of {NUM_ENROLL_ANGLES} captured. Face ID set up successfully!",
                       redirect=url_for('admin_dashboard'))

    return jsonify(success=True, done=False,
                   message=f"Angle {angle_index} of {NUM_ENROLL_ANGLES} captured successfully.",
                   angle_index=angle_index + 1, total=NUM_ENROLL_ANGLES,
                   angle_label=ANGLE_LABELS[angle_index],
                   wait_seconds=CAPTURE_INTERVAL)


# =========================================================
# ADMIN - FACE ID VERIFICATION (2nd factor at login)
# =========================================================
@app.route('/admin/face-verify', methods=['GET', 'POST'])
def admin_face_verify():
    admin_id = session.get('pending_admin_id')
    if not admin_id:
        return redirect(url_for('login'))

    if request.method == 'POST':
        data = request.get_json(silent=True) or {}
        frame = decode_base64_image(data.get('image', ''))

        matched, message = verify_admin_face(admin_id, frame)

        if matched:
            cur = mysql.connection.cursor()
            cur.execute("SELECT id, full_name, role FROM users WHERE id=%s", (admin_id,))
            user = cur.fetchone()
            cur.close()

            session.pop('pending_admin_id', None)
            session.pop('pending_admin_name', None)
            session.pop('face_attempts', None)
            session['user_id'] = user[0]
            session['full_name'] = user[1]
            session['role'] = user[2]
            return jsonify(success=True, message=message, redirect=url_for('admin_dashboard'))

        session['face_attempts'] = session.get('face_attempts', 0) + 1
        if session['face_attempts'] >= MAX_FACE_ATTEMPTS:
            session.clear()
            return jsonify(success=False,
                           message="Too many failed attempts. Please log in again.",
                           redirect=url_for('login'))

        return jsonify(success=False, message=message,
                       attempts_left=MAX_FACE_ATTEMPTS - session['face_attempts'])

    return render_template('admin_face_verify.html', admin_name=session.get('pending_admin_name'))


# =========================================================
# ADMIN - VERIFY DONATIONS
# =========================================================
@app.route('/admin/verify')
def admin_verify():
    if session.get('role') != 'admin':
        return redirect(url_for('login'))

    cur = mysql.connection.cursor()
    cur.execute("""SELECT e.id, e.name, e.category, e.condition_status, e.description,
                          e.image_path, e.pickup_address, u.full_name
                   FROM equipment e JOIN users u ON e.donor_id = u.id
                   WHERE e.status='Pending' ORDER BY e.created_at DESC""")
    donations = cur.fetchall()
    cur.close()
    return render_template('admin_verify.html', donations=donations)


@app.route('/admin/verify/accept/<int:eq_id>')
def admin_accept(eq_id):
    if session.get('role') != 'admin':
        return redirect(url_for('login'))
    cur = mysql.connection.cursor()
    cur.execute("SELECT donor_id, name FROM equipment WHERE id=%s", (eq_id,))
    donor_id, eq_name = cur.fetchone()

    cur.execute("UPDATE equipment SET status='Accepted', visible=TRUE WHERE id=%s", (eq_id,))
    cur.execute("INSERT INTO notifications (user_id, message) VALUES (%s, %s)",
                (donor_id, f"Your donation '{eq_name}' has been Accepted and added to inventory."))
    mysql.connection.commit()
    cur.close()
    flash("Donation accepted and added to inventory.", "success")
    return redirect(url_for('admin_verify'))


@app.route('/admin/verify/reject/<int:eq_id>', methods=['POST'])
def admin_reject(eq_id):
    if session.get('role') != 'admin':
        return redirect(url_for('login'))
    reason = request.form.get('reason', '').strip()
    cur = mysql.connection.cursor()
    cur.execute("SELECT donor_id, name FROM equipment WHERE id=%s", (eq_id,))
    donor_id, eq_name = cur.fetchone()

    cur.execute("UPDATE equipment SET status='Rejected', admin_feedback=%s WHERE id=%s", (reason, eq_id))
    cur.execute("INSERT INTO notifications (user_id, message) VALUES (%s, %s)",
                (donor_id, f"Your donation '{eq_name}' was Rejected. Reason: {reason}"))
    mysql.connection.commit()
    cur.close()
    flash("Donation rejected.", "success")
    return redirect(url_for('admin_verify'))


# =========================================================
# ADMIN - MANAGE INVENTORY
# =========================================================
@app.route('/admin/inventory')
def admin_inventory():
    if session.get('role') != 'admin':
        return redirect(url_for('login'))
    cur = mysql.connection.cursor()
    cur.execute("""SELECT id, name, category, quantity, status, visible
                   FROM equipment WHERE status='Accepted' ORDER BY created_at DESC""")
    items = cur.fetchall()
    cur.close()
    return render_template('admin_inventory.html', items=items)


@app.route('/admin/inventory/toggle/<int:eq_id>')
def admin_toggle_visibility(eq_id):
    if session.get('role') != 'admin':
        return redirect(url_for('login'))
    cur = mysql.connection.cursor()
    cur.execute("UPDATE equipment SET visible = NOT visible WHERE id=%s", (eq_id,))
    mysql.connection.commit()
    cur.close()
    return redirect(url_for('admin_inventory'))


# =========================================================
# ADMIN - MANAGE REQUESTS
# =========================================================
@app.route('/admin/requests')
def admin_requests():
    if session.get('role') != 'admin':
        return redirect(url_for('login'))
    cur = mysql.connection.cursor()
    cur.execute("""SELECT r.id, e.name, e.id, r.option_type, u.full_name, u.address, r.delivery_address
                   FROM requests r
                   JOIN equipment e ON r.equipment_id = e.id
                   JOIN users u ON r.requester_id = u.id
                   WHERE r.status='Pending' ORDER BY r.created_at DESC""")
    reqs = cur.fetchall()
    cur.close()
    return render_template('admin_requests.html', reqs=reqs)


@app.route('/admin/requests/approve/<int:req_id>/<int:eq_id>')
def admin_approve_request(req_id, eq_id):
    if session.get('role') != 'admin':
        return redirect(url_for('login'))
    cur = mysql.connection.cursor()
    cur.execute("SELECT requester_id FROM requests WHERE id=%s", (req_id,))
    requester_id = cur.fetchone()[0]
    cur.execute("SELECT name FROM equipment WHERE id=%s", (eq_id,))
    eq_name = cur.fetchone()[0]

    cur.execute("UPDATE requests SET status='Approved' WHERE id=%s", (req_id,))
    cur.execute("UPDATE equipment SET status='Transferred' WHERE id=%s", (eq_id,))
    cur.execute("INSERT INTO notifications (user_id, message) VALUES (%s, %s)",
                (requester_id, f"Your request for '{eq_name}' has been Approved."))
    mysql.connection.commit()
    cur.close()
    flash("Request approved.", "success")
    return redirect(url_for('admin_requests'))


@app.route('/admin/requests/reject/<int:req_id>/<int:eq_id>')
def admin_reject_request(req_id, eq_id):
    if session.get('role') != 'admin':
        return redirect(url_for('login'))
    cur = mysql.connection.cursor()
    cur.execute("SELECT requester_id FROM requests WHERE id=%s", (req_id,))
    requester_id = cur.fetchone()[0]
    cur.execute("SELECT name FROM equipment WHERE id=%s", (eq_id,))
    eq_name = cur.fetchone()[0]

    cur.execute("UPDATE requests SET status='Rejected' WHERE id=%s", (req_id,))
    cur.execute("UPDATE equipment SET visible=TRUE WHERE id=%s", (eq_id,))
    cur.execute("INSERT INTO notifications (user_id, message) VALUES (%s, %s)",
                (requester_id, f"Your request for '{eq_name}' was Rejected."))
    mysql.connection.commit()
    cur.close()
    flash("Request rejected.", "success")
    return redirect(url_for('admin_requests'))
# =========================================================
# NGO DASHBOARD
# =========================================================
@app.route('/ngo/dashboard')
def ngo_dashboard():
    if session.get('role') != 'ngo':
        return redirect(url_for('login'))
    cur = mysql.connection.cursor()
    cur.execute("SELECT COUNT(*) FROM equipment WHERE visible=TRUE AND status='Accepted'")
    available = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM requests WHERE requester_id=%s AND status='Pending'", (session['user_id'],))
    my_pending = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM requests WHERE requester_id=%s AND status='Approved'", (session['user_id'],))
    my_approved = cur.fetchone()[0]
    cur.close()
    return render_template('ngo_dashboard.html', available=available, my_pending=my_pending, my_approved=my_approved)


# =========================================================
# NGO - BROWSE EQUIPMENT
# =========================================================
@app.route('/ngo/browse')
def ngo_browse():
    if session.get('role') != 'ngo':
        return redirect(url_for('login'))

    search_query = request.args.get('q', '').strip()

    cur = mysql.connection.cursor()
    if search_query:
        like_pattern = f"%{search_query}%"
        cur.execute("""SELECT id, name, category, condition_status, image_path
                       FROM equipment WHERE visible=TRUE AND status='Accepted'
                       AND (name LIKE %s OR category LIKE %s)
                       ORDER BY created_at DESC""", (like_pattern, like_pattern))
    else:
        cur.execute("""SELECT id, name, category, condition_status, image_path
                       FROM equipment WHERE visible=TRUE AND status='Accepted'
                       ORDER BY created_at DESC""")
    items = cur.fetchall()
    cur.close()
    return render_template('ngo_browse.html', items=items, search_query=search_query)


# =========================================================
# NGO - EQUIPMENT DETAILS & REQUEST
# =========================================================
@app.route('/ngo/equipment/<int:eq_id>', methods=['GET', 'POST'])
def ngo_equipment_detail(eq_id):
    if session.get('role') != 'ngo':
        return redirect(url_for('login'))

    cur = mysql.connection.cursor()
    if request.method == 'POST':
        option_type = request.form.get('option_type')
        delivery_address = request.form.get('delivery_address', '').strip()

        if not option_type:
            flash("Please select a delivery option.", "error")
            return redirect(url_for('ngo_equipment_detail', eq_id=eq_id))

        if option_type == 'Home Delivery' and not delivery_address:
            flash("Please provide a delivery address.", "error")
            return redirect(url_for('ngo_equipment_detail', eq_id=eq_id))

        cur.execute("""INSERT INTO requests (equipment_id, requester_id, option_type, delivery_address, status)
                       VALUES (%s,%s,%s,%s,'Pending')""",
                    (eq_id, session['user_id'], option_type, delivery_address if option_type == 'Home Delivery' else None))
        cur.execute("UPDATE equipment SET visible=FALSE WHERE id=%s", (eq_id,))
        mysql.connection.commit()
        cur.close()
        flash("Request submitted successfully!", "success")
        return redirect(url_for('ngo_myrequests'))

    cur.execute("""SELECT id, name, category, condition_status, description, quantity, image_path
                   FROM equipment WHERE id=%s""", (eq_id,))
    item = cur.fetchone()
    cur.close()
    return render_template('ngo_equipment_detail.html', item=item)


# =========================================================
# NGO - MY REQUESTS
# =========================================================
@app.route('/ngo/myrequests')
def ngo_myrequests():
    if session.get('role') != 'ngo':
        return redirect(url_for('login'))
    cur = mysql.connection.cursor()
    cur.execute("""SELECT e.name, r.option_type, r.status
                   FROM requests r JOIN equipment e ON r.equipment_id = e.id
                   WHERE r.requester_id=%s ORDER BY r.created_at DESC""", (session['user_id'],))
    reqs = cur.fetchall()
    cur.close()
    return render_template('ngo_myrequests.html', reqs=reqs)


# =========================================================
# NOTIFICATIONS (shared by donor and ngo)
# =========================================================
@app.route('/notifications')
def view_notifications():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    cur = mysql.connection.cursor()
    cur.execute("SELECT id, message, is_read, created_at FROM notifications WHERE user_id=%s ORDER BY created_at DESC", (session['user_id'],))
    notifs = cur.fetchall()
    cur.execute("UPDATE notifications SET is_read=TRUE WHERE user_id=%s", (session['user_id'],))
    mysql.connection.commit()
    cur.close()

    dashboard_route = 'donor_dashboard' if session['role'] == 'donor' else 'ngo_dashboard'
    return render_template('notifications.html', notifs=notifs, dashboard_route=dashboard_route)


if __name__ == '__main__':
    app.run(debug=True)