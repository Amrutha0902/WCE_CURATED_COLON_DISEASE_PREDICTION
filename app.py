import os
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# Use TensorFlow as the Keras backend
os.environ["KERAS_BACKEND"] = "tensorflow"

from flask import Flask, request, render_template, redirect, url_for, session, send_file
from flask_limiter import Limiter
from flask_wtf.csrf import CSRFProtect
from flask_limiter.util import get_remote_address
from keras.preprocessing.image import load_img, img_to_array
from keras.models import load_model
import numpy as np
import mysql.connector
from mysql.connector import Error
from datetime import datetime, timedelta
import pandas as pd
from functools import wraps
from session_registry import SessionRegistry
import hashlib
import hmac
from flask_limiter.errors import RateLimitExceeded
import io
import json
import uuid
from threading import BoundedSemaphore
from pathlib import Path
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from PIL import Image, UnidentifiedImageError
from PIL import Image as PillowImage

app = Flask(__name__)
if os.getenv('WCE_PRODUCTION', 'false').lower() == 'true':
    if not os.getenv('RATELIMIT_STORAGE_URI', '').startswith(('redis://', 'rediss://')):
        raise RuntimeError('Production requires a Redis RATELIMIT_STORAGE_URI')
    if os.getenv('WCE_ALLOW_SELF_SIGNUP', 'false').lower() == 'true':
        raise RuntimeError('Production forbids unverified doctor self-signup')
    if os.getenv('COOKIE_SECURE', 'true').lower() != 'true':
        raise RuntimeError('Production requires secure session cookies')
CSRFProtect(app)
limiter = Limiter(
    get_remote_address,
    app=app,
    storage_uri=os.environ.get('RATELIMIT_STORAGE_URI', 'memory://'),
    default_limits=[],
    in_memory_fallback_enabled=False,
    swallow_errors=False,
)
app.secret_key = os.environ.get('FLASK_SECRET_KEY')
if not app.secret_key:
    raise RuntimeError('FLASK_SECRET_KEY must be set to a strong random value')
app.config.update(MAX_CONTENT_LENGTH=8 * 1024 * 1024, SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE='Lax', SESSION_COOKIE_SECURE=os.getenv('COOKIE_SECURE', 'true').lower() == 'true', PERMANENT_SESSION_LIFETIME=timedelta(hours=8))

session_registry = SessionRegistry(
    storage_uri=os.environ.get(
        'RATELIMIT_STORAGE_URI', 'memory://'
    ),
    ttl_seconds=int(
        app.config['PERMANENT_SESSION_LIFETIME'].total_seconds()
    ),
)

app.config['SESSION_REFRESH_EACH_REQUEST'] = False

MAX_IMAGE_PIXELS = 20_000_000
MAX_IMAGE_EDGE = 8192
# Production concurrency and hard time limits are enforced by the serving runtime.
# Do not treat the Gunicorn request timeout as a kill switch for threads.
PillowImage.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

@app.after_request
def add_security_headers(response):
    response.headers.setdefault('X-Content-Type-Options', 'nosniff')
    response.headers.setdefault('Referrer-Policy', 'no-referrer')
    response.headers.setdefault('X-Frame-Options', 'DENY')
    response.headers.setdefault('Cache-Control', 'no-store')
    if app.config['SESSION_COOKIE_SECURE'] and request.is_secure:
        response.headers.setdefault('Strict-Transport-Security', 'max-age=31536000')
    return response

# MySQL Database Configuration
DB_CONFIG = {
    'host': os.environ.get('DB_HOST', 'localhost'),
    'user': os.environ.get('DB_USER', 'colon_app'),
    'password': os.environ.get('DB_PASSWORD', ''),
    'database': os.environ.get('DB_NAME', 'colon_disease_db')

}

DB_CONFIG.update({
    "connection_timeout": 5,
    "read_timeout": 15,
    "write_timeout": 15,
    "autocommit": False,
})

# Select a trusted, locally provisioned model.
MODEL_VARIANTS = {
    "legacy": ("Vgg.h5", "nearest"),
    "v1": ("WCE_VGG16_v1.keras", "bicubic"),
}

MODEL_VERSION = os.getenv("WCE_MODEL_VERSION", "legacy")

if MODEL_VERSION not in MODEL_VARIANTS:
    raise RuntimeError("Unsupported WCE_MODEL_VERSION")

MODEL_FILENAME, MODEL_INTERPOLATION = MODEL_VARIANTS[MODEL_VERSION]

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "model_1"
    / MODEL_FILENAME
)

if MODEL_VERSION == "v1":
    expected_hash = (
        "77a6670b305586817d78a2bd01aceefe6"
        "b41874d1d3e84e64796d0987ab76935"
    )

    if not MODEL_PATH.is_file():
        raise RuntimeError("Configured inference model is missing")

    with MODEL_PATH.open("rb") as model_file:
        actual_hash = hashlib.file_digest(
            model_file, "sha256"
        ).hexdigest()

    if not hmac.compare_digest(actual_hash, expected_hash):
        raise RuntimeError("Inference model integrity check failed")

model = load_model(
    str(MODEL_PATH),
    compile=False,
    safe_mode=True
)

print(f"Model Loaded: {MODEL_VERSION}")

# Database Connection Function
def get_db_connection():
    """Return a healthy MySQL connection or safely release it."""
    connection = None
    healthy = False

    try:
        connection = mysql.connector.connect(**DB_CONFIG)

        if connection.is_connected():
            healthy = True
            return connection

        app.logger.warning(
            "Database connection failed health check"
        )

    except Error as exc:
        app.logger.error(
            "Database connection failed: %s",
            type(exc).__name__,
        )

    finally:
        if connection is not None and not healthy:
            try:
                connection.close()
            except Exception as exc:
                app.logger.warning(
                    "Unhealthy database connection cleanup failed: %s",
                    type(exc).__name__,
                )

    return None

def rollback_database_transaction(connection):
    """Attempt rollback without masking the original failure."""
    try:
        connection.rollback()
        return True
    except Exception as exc:
        app.logger.error(
            "Database rollback failed: %s",
            type(exc).__name__,
        )
        return False


def close_database_resources(cursor=None, connection=None):
    """Attempt each resource closure independently."""
    for resource_name, resource in (
        ("cursor", cursor),
        ("connection", connection),
    ):
        if resource is None:
            continue

        try:
            resource.close()
        except Exception as exc:
            app.logger.warning(
                "Database %s cleanup failed: %s",
                resource_name,
                type(exc).__name__,
            )


def query_to_dataframe(connection, query, params=()):
    """Execute parameterized SQL and return a Pandas DataFrame."""
    cursor = connection.cursor()
    try:
        cursor.execute(query, params)
        rows = cursor.fetchall()
        columns = [column[0] for column in cursor.description]
        return pd.DataFrame.from_records(
            rows, columns=columns, coerce_float=True
        )
    finally:
        close_database_resources(cursor=cursor)


# Save Prediction to Database
def save_prediction_to_db(filename, predicted_class, confidence, image_path, username=None):
    """Persist prediction metadata transactionally."""
    connection = get_db_connection()

    if connection is None:
        return False

    cursor = None
    commit_started = False

    try:
        cursor = connection.cursor()

        query = """
            INSERT INTO predictions
            (filename, predicted_class, confidence, image_path, username)
            VALUES (%s, %s, %s, %s, %s)
        """

        cursor.execute(
            query,
            (filename, predicted_class, float(confidence), image_path, username),
        )

        commit_started = True
        connection.commit()

    except Exception as exc:
        app.logger.error(
            "Prediction transaction failed: %s",
            type(exc).__name__,
        )

        if commit_started:
            app.logger.warning(
                "Prediction commit outcome may be uncertain"
            )

        rollback_database_transaction(connection)
        return False

    finally:
        close_database_resources(cursor, connection)

    app.logger.info(
        "Prediction stored for authenticated user"
    )

    return True

# Authentication Decorator
def account_session_fingerprint(username):
    """Bind a login session to the current doctor password hash (reset revokes sessions)."""
    connection = get_db_connection()
    if connection is None:
        return None
    cursor = None
    try:
        cursor = connection.cursor()
        cursor.execute('SELECT password FROM users WHERE username = %s AND role = %s', (username, 'doctor'))
        row = cursor.fetchone()
        if not row or not row[0]:
            return None
        return hmac.new(app.secret_key.encode('utf-8'), row[0].encode('utf-8'), hashlib.sha256).hexdigest()
    except (Error, ValueError, TypeError):
        app.logger.warning('Account session validation failed')
        return None
    finally:
        close_database_resources(cursor, connection)


def establish_authenticated_session(username, fingerprint):
    """Register a new authenticated session after credential verification."""
    previous_id = session.get('session_id')

    if previous_id is not None:
        session_registry.revoke(previous_id)

    session_id = session_registry.create(
        username, fingerprint
    )

    session.clear()
    session.permanent = True
    session['logged_in'] = True
    session['username'] = username
    session['account_fingerprint'] = fingerprint
    session['session_id'] = session_id


def validate_authenticated_session():
    """Validate authentication state and reject malformed or revoked sessions."""
    logged_in = session.get('logged_in')
    username = session.get('username')
    fingerprint = session.get('account_fingerprint')

    if (
        logged_in is not True
        or not isinstance(username, str)
        or not username.strip()
        or len(username) > 50
    ):
        for key in (
            'logged_in', 'username',
            'account_fingerprint', 'session_id',
        ):
            session.pop(key, None)
        return False

    if (
        not isinstance(fingerprint, str)
        or not fingerprint
        or not fingerprint.isascii()
        or len(fingerprint) > 128
    ):
        session.clear()
        return False

    try:
        expected = account_session_fingerprint(username)

        valid = (
            isinstance(expected, str)
            and bool(expected)
            and expected.isascii()
            and hmac.compare_digest(fingerprint, expected)
            and session_registry.is_active(
                session.get('session_id'),
                username,
                fingerprint,
            )
        )
    except Exception as exc:
        app.logger.warning(
            'Session validation failed: %s',
            type(exc).__name__,
        )
        valid = False

    if not valid:
        session.clear()
        return False

    return True


def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        had_identity = (
            session.get('logged_in') is True
            and bool(session.get('username'))
        )

        if not validate_authenticated_session():
            status = 401 if had_identity else 200
            return render_template(
                'auth_required.html',
                redirect_page=f.__name__,
            ), status

        return f(*args, **kwargs)
    return decorated_function

# Verify Doctor Credentials
# Synthetic hash used only to reduce authentication timing differences.
_DUMMY_LOGIN_PASSWORD_HASH = generate_password_hash(uuid.uuid4().hex)


def consume_dummy_password_hash(password):
    """Perform password-hash work without granting authentication."""
    check_password_hash(
        _DUMMY_LOGIN_PASSWORD_HASH,
        password if isinstance(password, str) else "",
    )


def verify_doctor_credentials(username, password):
    """Verify only password-hashed doctor accounts; legacy plaintext accounts must reset."""
    if not username or not password:
        return False
    connection = get_db_connection()
    if connection is None:
        return False
    cursor = None
    try:
        cursor = connection.cursor()
        cursor.execute(
            "SELECT password FROM users WHERE username = %s AND role = %s",
            (username, 'doctor'),
        )
        user = cursor.fetchone()
        if not user:
            consume_dummy_password_hash(password)
            return False
        stored_hash = user[0]
        if not isinstance(stored_hash, str) or not (
            stored_hash.startswith('scrypt:') or stored_hash.startswith('pbkdf2:')
        ):
            consume_dummy_password_hash(password)
            return False
        return check_password_hash(stored_hash, password)
    except (Error, ValueError) as exc:
        app.logger.warning("Doctor authentication failed: %s", type(exc).__name__)
        return False
    finally:
        close_database_resources(cursor, connection)

# Check if user exists
def user_exists(username):
    """Check if username already exists."""
    connection = get_db_connection()

    if connection is None:
        return False

    cursor = None

    try:
        cursor = connection.cursor()
        cursor.execute(
            "SELECT * FROM users WHERE username = %s",
            (username,),
        )
        return cursor.fetchone() is not None

    except Error as exc:
        app.logger.error(
            "Database query failed: %s",
            type(exc).__name__,
        )
        return False

    finally:
        close_database_resources(cursor, connection)

# Register new user
def register_user(username, password, email=None, role='doctor'):
    """Register a password-hashed doctor account transactionally."""
    connection = get_db_connection()

    if connection is None:
        return False

    cursor = None
    commit_started = False

    try:
        cursor = connection.cursor()

        cursor.execute(
            "INSERT INTO users (username, password, role) VALUES (%s, %s, %s)",
            (username, generate_password_hash(password), 'doctor'),
        )

        commit_started = True
        connection.commit()

    except Exception as exc:
        app.logger.error(
            "Registration transaction failed: %s",
            type(exc).__name__,
        )

        if commit_started:
            app.logger.warning(
                "Registration commit outcome may be uncertain"
            )

        rollback_database_transaction(connection)
        return False

    finally:
        close_database_resources(cursor, connection)

    return True

@app.get('/healthz')
def healthz():
    return {'status': 'ok', 'service': 'wce-demo'}, 200

@app.route('/')
def index():
    is_logged_in = validate_authenticated_session()
    return render_template('index.html', is_logged_in=is_logged_in)

@app.route('/signup-page')
def signup_page():
    """Display Signup Page only in explicitly enabled demo environments."""
    if os.getenv('WCE_ALLOW_SELF_SIGNUP', 'false').lower() != 'true':
        return 'Public doctor registration is disabled', 403
    return render_template('signup.html')

@app.route('/signup', methods=['POST'])
def signup():
    """Demo-only user signup; real doctor accounts require verified provisioning."""
    if os.getenv('WCE_ALLOW_SELF_SIGNUP', 'false').lower() != 'true':
        return 'Public doctor registration is disabled', 403
    username = request.form.get('signup_username')
    password = request.form.get('signup_password')
    confirm_password = request.form.get('signup_confirm_password')
    email = request.form.get('signup_email')  # optional; ignored if column absent
    
    # Validation
    if not username or not password or not confirm_password:
        return render_template('signup.html',
                             error_signup="Username and password are required",
                             is_logged_in=False)
    
    if password != confirm_password:
        return render_template('signup.html',
                             error_signup="Passwords do not match",
                             is_logged_in=False)
    
    if len(password) < 12:
        return render_template('signup.html',
                             error_signup="Password must be at least 12 characters",
                             is_logged_in=False)
    
    if len(username) > 50 or not username.replace('_', '').isalnum():
        return render_template('signup.html', error_signup='Use a valid username (letters, numbers, underscores; max 50)', is_logged_in=False)

    if user_exists(username):
        return render_template('signup.html',
                             error_signup="Username already exists",
                             is_logged_in=False)
    
    # Register user
    if register_user(username, password, email):
        return render_template('signup.html',
                             success_signup="Account created successfully! You can now login.",
                             is_logged_in=False)
    else:
        return render_template('signup.html',
                             error_signup="Registration failed. Please try again.",
                             is_logged_in=False)

@app.route('/login-page')
def login_page():
    """Display Login Page"""
    return render_template('login.html')


def resolve_login_account(username):
    """Resolve an account using the database's username collation."""
    if not isinstance(username, str) or not username.strip():
        return None

    if len(username) > 50:
        return None

    connection = get_db_connection()

    if connection is None:
        raise RuntimeError("Account identity storage unavailable")

    cursor = None
    try:
        cursor = connection.cursor()
        cursor.execute(
            "SELECT username FROM users WHERE username = %s",
            (username,),
        )
        row = cursor.fetchone()

        if row is None:
            return None

        if not isinstance(row[0], str) or not row[0]:
            raise RuntimeError("Invalid account identity")

        return row[0]
    finally:
        close_database_resources(cursor, connection)


def login_account_rate_key(identity):
    """Generate a pseudonymous key for the resolved account identity."""
    digest = hmac.new(
        app.secret_key.encode("utf-8"),
        ("wce-login-account-v1:" + identity).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()

    return "account:" + digest


@app.route('/login-home', methods=['POST'])
@limiter.limit('5 per minute')
def login_home():
    """Doctor Login Route from Home Page"""
    username = request.form.get('login_username')
    password = request.form.get('login_password')
    error = None
    error_template = (
        "login.html"
        if request.form.get("login_source") == "standalone"
        else "index.html"
    )
    
    try:
        canonical_username = resolve_login_account(username)

        identity = canonical_username or (
            username if isinstance(username, str)
            and len(username) <= 50 else ""
        )

        with limiter.limit(
            "5 per minute",
            key_func=lambda: login_account_rate_key(identity),
            scope="login-account-v1",
        ):
            if canonical_username is None:
                consume_dummy_password_hash(password)
                authenticated = False
            else:
                authenticated = verify_doctor_credentials(
                    canonical_username, password
                )

    except RateLimitExceeded:
        raise
    except Exception as exc:
        app.logger.warning(
            "Login protection unavailable: %s",
            type(exc).__name__,
        )
        return render_template(
            error_template,
            error_login="Authentication temporarily unavailable",
            is_logged_in=False,
        ), 503

    if authenticated:
        username = canonical_username
        fingerprint = account_session_fingerprint(username)
        if not fingerprint:
            return render_template(error_template, error_login='Authentication temporarily unavailable', is_logged_in=False), 503
        try:
            establish_authenticated_session(
                username, fingerprint
            )
        except Exception as exc:
            app.logger.warning(
                'Session creation failed: %s',
                type(exc).__name__,
            )
            return render_template(
                error_template,
                error_login='Authentication temporarily unavailable',
                is_logged_in=False,
            ), 503
        return render_template('index.html', 
                             success_login="Login successful!",
                             is_logged_in=True)
    else:
        error = "Invalid username or password"
        return render_template(error_template,
                             error_login=error,
                             is_logged_in=False)

@app.route('/login', methods=['GET', 'POST'])
def login():
    """Legacy Login Route (redirects to home)"""
    return redirect(url_for('index'))

@app.route('/logout', methods=['POST'])
def logout():
    """Revoke the current authenticated session."""
    try:
        session_registry.revoke(
            session.get('session_id')
        )
    except Exception as exc:
        app.logger.warning(
            'Session revocation failed: %s',
            type(exc).__name__,
        )
        return (
            'Logout temporarily unavailable. Please retry.',
            503,
        )

    session.clear()
    return redirect(url_for('index'))

@app.route('/about')
def about():
    return render_template(
        'about.html',
        is_logged_in=validate_authenticated_session(),
    )

@app.route('/predict')
def predict():
    if not validate_authenticated_session():
        return redirect(url_for('login_page'))

    return render_template('details.html', is_logged_in=True)

@app.route('/contact')
def contact():
    return render_template(
        'contact.html',
        is_logged_in=validate_authenticated_session(),
    )

@app.route('/analysis')
@login_required
def analysis():
    """Data Analysis Dashboard - Query predictions and generate visualization"""
    username = session.get('username')
    if not username:
        return redirect(url_for('login_page'))

    # Date range filter
    range_option = request.args.get('range', 'till_date')
    now = datetime.now()
    start_date = None
    if range_option == 'today':
        start_date = datetime.combine(now.date(), datetime.min.time())
    elif range_option == 'week':
        start_date = now - timedelta(days=7)
    elif range_option == 'month':
        start_date = now - timedelta(days=30)
    elif range_option == 'six_months':
        start_date = now - timedelta(days=182)
    elif range_option == 'year':
        start_date = now - timedelta(days=365)
    # till_date -> no start_date filter
    try:
        connection = get_db_connection()
        
        if connection:
            try:
                # Query predictions data
                base_query = "SELECT predicted_class, confidence, prediction_timestamp FROM predictions WHERE username = %s"
                params = [username]
                if start_date:
                    base_query += " AND prediction_timestamp >= %s"
                    params.append(start_date)
                query = base_query + " ORDER BY prediction_timestamp DESC"
                try:
                    df = query_to_dataframe(connection, query, tuple(params))
                finally:
                    close_database_resources(connection=connection)
                
                if df.empty:
                    return render_template('analysis.html', 
                                         error="No prediction data for your account yet. Make some predictions first!",
                                         is_logged_in=True,
                                         selected_range=range_option)
                
                # Data Analysis: Class Distribution
                # Define all possible disease classes
                all_classes = ['Normal', 'Ulcerative Colitis', 'Polyps', 'Esophagitis']
                
                class_counts = df['predicted_class'].value_counts()
                total_predictions = len(df)
                avg_confidence = df.groupby('predicted_class')['confidence'].mean()
                
                # Ensure all classes are included (even with 0 count)
                chart_labels = all_classes
                chart_counts = [int(class_counts.get(cls, 0)) for cls in all_classes]
                chart_confidences = [float(avg_confidence[cls]) if cls in avg_confidence else None for cls in all_classes]
                
                # Prepare data for Chart.js (client-side rendering)
                chart_data = {
                    'labels': chart_labels,
                    'counts': chart_counts,
                    'avg_confidence': chart_confidences
                }
                
                # Identify all classes sharing the highest count
                max_count = class_counts.max()
                top_classes = sorted(
                    class_counts[class_counts == max_count].index.tolist()
                )

                # Prepare statistics
                stats = {
                    'total_predictions': total_predictions,
                    'top_classes': top_classes,
                    'class_distribution': class_counts.to_dict(),
                    'avg_confidence': {k: f"{v:.4f}" for k, v in avg_confidence.to_dict().items()},
                    'chart_data': json.dumps(chart_data)  # Send data as JSON for Chart.js
                }
                
                return render_template('analysis.html', stats=stats, is_logged_in=True, selected_range=range_option)
                
            except Exception as e:
                app.logger.exception('Analysis query or rendering failed')
                return render_template('analysis.html', 
                                     error='Analysis temporarily unavailable. Please try again later.',
                                     is_logged_in=True,
                                     selected_range=range_option)
        else:
            return render_template('analysis.html', 
                                 error="Database connection failed. Check MySQL configuration.",
                                 is_logged_in=True,
                                 selected_range=range_option)
    except Exception as e:
        app.logger.exception('Analysis request failed')
        return 'Analysis temporarily unavailable', 500

@app.route('/download-report')
@login_required
def download_report():
    """Download all predictions as CSV report"""
    username = session.get('username')
    if not username:
        return redirect(url_for('login_page'))
    connection = get_db_connection()
    
    if connection:
        try:
            # Query all predictions data
            query = """
                SELECT id, predicted_class, confidence, prediction_timestamp
                FROM predictions
                WHERE username = %s
                ORDER BY prediction_timestamp DESC
            """
            try:
                df = query_to_dataframe(connection, query, (username,))
            finally:
                close_database_resources(connection=connection)
            
            if df.empty:
                return "No prediction data available to download for this user.", 404
            
            # Create CSV in memory
            csv_buffer = io.StringIO()
            df.to_csv(csv_buffer, index=False)
            csv_buffer.seek(0)
            
            # Convert to bytes
            csv_bytes = io.BytesIO()
            csv_bytes.write(csv_buffer.getvalue().encode('utf-8'))
            csv_bytes.seek(0)
            
            # Generate filename with timestamp
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f'colon_disease_predictions_{timestamp}.csv'
            
            return send_file(
                csv_bytes,
                mimetype='text/csv',
                as_attachment=True,
                download_name=filename
            )
            
        except Exception:
            app.logger.exception('Report generation failed')
            return 'Report temporarily unavailable', 500
    else:
        return "Database connection failed", 500

# Limit simultaneous model execution within this process.
_INFERENCE_SEMAPHORE = BoundedSemaphore(1)


def validate_model_output(predictions):
    """Validate the four-class softmax output before using it."""
    try:
        if not isinstance(predictions, np.ndarray):
            return False

        if predictions.shape != (1, 4):
            return False

        if predictions.dtype.kind not in {"f", "i", "u"}:
            return False

        if not np.all(np.isfinite(predictions)):
            return False

        if np.any(predictions < 0.0):
            return False

        if np.any(predictions > 1.0):
            return False

        total = np.sum(predictions, dtype=np.float64)

        return bool(
            np.isclose(
                total,
                1.0,
                rtol=0.0,
                atol=1e-5,
            )
        )

    except (TypeError, ValueError, OverflowError):
        return False


@app.route('/result', methods=['POST', 'GET'])
@login_required
def result():
    if request.method != 'POST':
        return redirect(url_for('predict'))

    try:
        with limiter.limit(
            "5 per minute",
            key_func=lambda: login_account_rate_key(
                session["username"]
            ),
            scope="inference-account-v1",
        ):
            pass
    except RateLimitExceeded:
        raise
    except Exception as exc:
        app.logger.warning(
            "Inference rate protection unavailable: %s",
            type(exc).__name__,
        )
        return "Prediction temporarily unavailable", 503

    f = request.files.get('image')

    if not f or not f.filename:
        return 'Image upload is required', 400

    original_name = secure_filename(f.filename)
    suffix = Path(original_name).suffix.lower()

    if suffix not in {'.jpg', '.jpeg', '.png'}:
        return 'Only JPG and PNG images are supported', 400

    username = session.get('username')

    if not username:
        return redirect(url_for('login_page'))

    upload_folder = os.path.join(
        os.path.dirname(__file__), 'uploads'
    )

    filename = f"{uuid.uuid4().hex}{suffix}"
    filepath = os.path.join(upload_folder, filename)

    failure = None
    cleanup_failed = False
    predictions = None

    try:
        try:
            os.makedirs(upload_folder, exist_ok=True)
            f.save(filepath)
        except Exception as exc:
            app.logger.warning(
                "Upload storage unavailable: %s",
                type(exc).__name__,
            )
            failure = (
                "Prediction temporarily unavailable", 503
            )

        if failure is None:
            try:
                with Image.open(filepath) as uploaded_image:
                    if uploaded_image.format not in {'JPEG', 'PNG'}:
                        raise ValueError(
                            'Unsupported image encoding'
                        )

                    if (
                        uploaded_image.width > MAX_IMAGE_EDGE
                        or uploaded_image.height > MAX_IMAGE_EDGE
                        or uploaded_image.width
                        * uploaded_image.height > MAX_IMAGE_PIXELS
                    ):
                        raise ValueError(
                            'Image dimensions exceed safe limit'
                        )

                    uploaded_image.verify()

            except (
                OSError,
                UnidentifiedImageError,
                ValueError,
                Image.DecompressionBombError,
                Image.DecompressionBombWarning,
            ):
                failure = ('Invalid image file', 400)

        if failure is None:
            try:
                img = load_img(
                    filepath,
                    target_size=(224, 224),
                    color_mode="rgb",
                    interpolation=MODEL_INTERPOLATION
                )

                try:
                    x = img_to_array(img)
                finally:
                    if img is not None:
                        img.close()

                x = np.expand_dims(x, axis=0)
                x = x / 255.0

                if not _INFERENCE_SEMAPHORE.acquire(
                    blocking=False
                ):
                    failure = (
                        "Prediction service busy. Please try again.",
                        503,
                        {"Retry-After": "1"},
                    )
                else:
                    try:
                        predictions = model.predict(x)
                    finally:
                        _INFERENCE_SEMAPHORE.release()

                if (
                    failure is None
                    and not validate_model_output(predictions)
                ):
                    failure = (
                        'Invalid prediction output', 503
                    )

            except Exception as exc:
                app.logger.warning(
                    "Prediction processing failed: %s",
                    type(exc).__name__,
                )
                failure = (
                    'Prediction temporarily unavailable', 503
                )

    except Exception as exc:
        app.logger.warning(
            "Unexpected upload processing failure: %s",
            type(exc).__name__,
        )
        failure = (
            'Prediction temporarily unavailable', 503
        )

    finally:
        try:
            os.remove(filepath)
        except FileNotFoundError:
            pass
        except OSError as exc:
            cleanup_failed = True
            app.logger.error(
                "Temporary upload cleanup failed: %s",
                type(exc).__name__,
            )

    if cleanup_failed:
        return 'Prediction temporarily unavailable', 503

    if failure is not None:
        if (
            len(failure) == 3
            and failure[0] == "Prediction service busy. Please try again."
            and failure[1] == 503
        ):
            return render_template(
                "prediction_error.html",
                message=failure[0],
            ), failure[1], failure[2]

        return failure

    try:
        class_index = np.argmax(predictions, axis=1)[0]

        class_names = [
            'Normal',
            'Ulcerative Colitis',
            'Polyps',
            'Esophagitis',
        ]

        predicted_class = class_names[class_index]
        confidence = float(predictions[0][class_index])

        if not save_prediction_to_db(
            filename='',  # Never retain the patient-provided original filename.
            predicted_class=predicted_class,
            confidence=confidence,
            image_path='',
            username=username
        ):
            return 'Prediction could not be saved', 503

    except Exception as exc:
        app.logger.warning(
            "Prediction persistence failed: %s",
            type(exc).__name__,
        )
        return 'Prediction could not be saved', 503

    result_text = (
        f"Prediction: {predicted_class} "
        f"with confidence {confidence:.2f}"
    )

    return render_template(
        'result.html',
        result=result_text,
        predicted_class=predicted_class,
        confidence=confidence,
        is_logged_in=True,
    )

if __name__ == '__main__':
    # Print all registered routes for debugging
    print("\n=== REGISTERED ROUTES ===")
    for rule in app.url_map.iter_rules():
        print(f"{rule.endpoint}: {rule.rule} [{', '.join(rule.methods)}]")
    print("========================\n")
    
    port = int(os.environ.get('PORT', 5000))
    app.run(host='127.0.0.1', port=port, debug=False, use_reloader=False)  # Development only