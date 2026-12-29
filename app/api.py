import os
import logging
import time
import re
from pathlib import Path

import firebase_admin
from firebase_admin import credentials, messaging, firestore, auth

from fastapi import (
    FastAPI,
    Depends,
    HTTPException,
    UploadFile,
    File
)
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware

from pydantic import BaseModel, Field

import joblib
import pandas as pd

from dotenv import load_dotenv
from google import genai

from scipy.sparse import hstack, csr_matrix
from urllib.parse import urlparse, urlsplit, urlunsplit

from .feature_extraction_v5 import extract_features
from .file_scan import scan_uploaded_file, MAX_FILE_BYTES


# ==========================================
# ENVIRONMENT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env", override=True)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

gemini_client = (
    genai.Client(api_key=GEMINI_API_KEY)
    if GEMINI_API_KEY
    else None
)


# ==========================================
# LOGGING
# ==========================================

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger("guardianeye")


# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="GuardianEye AI API",
    description="AI-powered phishing and scam detection API",
    version="1.0.0"
)


# ==========================================
# FIREBASE ADMIN SDK
# ==========================================

if not firebase_admin._apps:

    credential_path = os.getenv(
        "GOOGLE_APPLICATION_CREDENTIALS"
    )

    if not credential_path:
        raise RuntimeError(
            "Firebase credentials path is not configured."
        )

    if not os.path.isfile(credential_path):
        raise RuntimeError(
            "Firebase credentials file was not found."
        )

    cred = credentials.Certificate(credential_path)

    firebase_admin.initialize_app(cred)


db = firestore.client()


# ==========================================
# ADMIN AUTHENTICATION
# ==========================================

security = HTTPBearer(auto_error=False)


def verify_admin(
    credentials: HTTPAuthorizationCredentials = Depends(security)
):

    if credentials is None:
        raise HTTPException(
            status_code=401,
            detail="Missing Bearer authentication token."
        )

    if credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=401,
            detail="Authorization scheme must be Bearer."
        )

    try:

        decoded_token = auth.verify_id_token(
            credentials.credentials,
            check_revoked=False
        )

        uid = decoded_token.get("uid")

        if not uid:
            raise HTTPException(
                status_code=401,
                detail="Firebase token does not contain a UID."
            )

    except HTTPException:
        raise

    except Exception as exc:

        logger.warning(
            "Firebase token verification failed: %s",
            type(exc).__name__
        )

        raise HTTPException(
            status_code=401,
            detail="Invalid or expired Firebase ID token. Please sign in again."
        ) from None

    try:

        user_doc = (
            db.collection("users")
            .document(uid)
            .get()
        )

        if not user_doc.exists:
            raise HTTPException(
                status_code=403,
                detail="User profile not found in Firestore."
            )

        user_data = user_doc.to_dict() or {}

        if user_data.get("role") != "admin":
            raise HTTPException(
                status_code=403,
                detail="Admin access required."
            )

        return uid

    except HTTPException:
        raise

    except Exception as exc:

        logger.error(
            "Admin profile verification failed: %s",
            type(exc).__name__
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to verify admin profile in Firestore."
        ) from None


# ==========================================
# CORS
# ==========================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ==========================================
# LOAD MACHINE LEARNING MODELS
# ==========================================

MODEL_DIR = BASE_DIR / "model"


def load_model(filename):

    path = MODEL_DIR / filename

    if not path.is_file():
        raise RuntimeError(
            f"Required model file was not found: {filename}"
        )

    logger.info("Loading model: %s", filename)

    return joblib.load(path)


# URL MODEL - HYBRID V9
url_model = load_model(
    "phishing_hybrid_model_v9.pkl"
)

hostname_vectorizer = load_model(
    "hostname_vectorizer_v9.pkl"
)

path_vectorizer = load_model(
    "path_vectorizer_v9.pkl"
)

numeric_scaler = load_model(
    "numeric_scaler_v9.pkl"
)


# MESSAGE MODEL - NEW BALANCED MODEL
message_vectorizer = load_model(
    "message_tfidf_vectorizer_bilingual.pkl"
)

message_model = load_model(
    "message_spam_model_bilingual.pkl"
)


logger.info("GuardianEye ML models loaded successfully.")


# ==========================================
# REQUEST MODELS
# ==========================================

class URLRequest(BaseModel):

    url: str = Field(
        min_length=1,
        max_length=2048
    )


class MessageRequest(BaseModel):

    message: str = Field(
        min_length=1,
        max_length=10000
    )


class NotificationRequest(BaseModel):

    title: str = Field(
        min_length=1,
        max_length=80
    )

    body: str = Field(
        min_length=1,
        max_length=500
    )


class SecurityAlertRequest(BaseModel):

    title: str = Field(
        min_length=1,
        max_length=80
    )

    body: str = Field(
        min_length=1,
        max_length=500
    )

    type: str = Field(
        min_length=1,
        max_length=50
    )

    detected_content: str = Field(
        default="",
        max_length=2048
    )

    severity: str = Field(
        default="medium",
        max_length=20
    )


class ChatRequest(BaseModel):

    message: str = Field(
        min_length=1,
        max_length=4000
    )


# ==========================================
# HOME
# ==========================================

@app.get("/")
def home():

    return {
        "message": "GuardianEye AI API is running"
    }


# ==========================================
# GUARDIANEYE GENERATIVE AI CHATBOT
# ==========================================

@app.post("/chat", tags=["AI Chat"])
def chat_with_guardianeye(request: ChatRequest):

    """
    Answer cybersecurity questions using Gemini.
    The response follows the language used by the user.
    """

    if gemini_client is None:

        raise HTTPException(
            status_code=503,
            detail="Gemini API key is not configured on the backend."
        )

    user_message = request.message.strip()

    if not user_message:

        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty."
        )

    system_instruction = """
    You are GuardianEye AI, a cybersecurity assistant.

    Help users understand:
    - Phishing websites and suspicious URLs
    - Scam and suspicious messages
    - Fake job offers and fake scholarships
    - Social media scams and online fraud
    - Account security, passwords and OTP protection
    - What to do after clicking a suspicious link

    Respond in the same language used by the user.
    Support English and Bahasa Melayu.
    Explain things clearly and simply.

    Format answers using Markdown when useful:
    - Use bold for important terms.
    - Use short headings and bullet points for steps or warning signs.
    - Do not print Markdown markers unnecessarily.
    - Give a complete answer with a clear ending.
    - Prefer concise answers, usually 3 to 6 short paragraphs.
    - For simple definitions, explain the meaning and give one practical example.

    Never claim a website or message is definitely safe
    without sufficient evidence.

    Advise users not to click suspicious links or share
    OTPs, passwords or banking details.

    If a user has shared banking details or lost money,
    recommend contacting their bank and the relevant
    authorities promptly.

    Do not help users create phishing pages, steal credentials,
    bypass security, or conduct cyberattacks.
    """

    retryable_status_codes = {
        429, 500, 502, 503, 504
    }

    max_attempts = 3

    for attempt in range(1, max_attempts + 1):

        try:

            # Measure Gemini response time
            start_time = time.perf_counter()

            response = gemini_client.models.generate_content(
                model="gemini-3.5-flash",
                contents=user_message,
                config={
                    "system_instruction": system_instruction,
                    "max_output_tokens": 1200,
                    "temperature": 0.5
                }
            )

            gemini_duration = (
                time.perf_counter() - start_time
            )

            logger.info(
                "Gemini response time: %.2f seconds",
                gemini_duration
            )

            answer = response.text

            if not answer or not answer.strip():

                logger.warning(
                    "Gemini returned an empty chat response."
                )

                raise HTTPException(
                    status_code=502,
                    detail="The AI returned an empty response. Please try again."
                )

            return {
                "reply": answer.strip()
            }

        except HTTPException:
            raise

        except Exception as exc:

            raw_status = (
                getattr(exc, "status_code", None)
                or getattr(exc, "code", None)
            )

            try:

                status_code = int(raw_status)

            except (TypeError, ValueError):

                status_code = None

            if status_code is None:

                error_text = str(exc)

                for candidate in retryable_status_codes:

                    if re.search(
                        rf"\b{candidate}\b",
                        error_text
                    ):

                        status_code = candidate
                        break

            is_retryable = (
                status_code in retryable_status_codes
            )

            if is_retryable and attempt < max_attempts:

                delay_seconds = 2 ** attempt

                logger.warning(
                    "Gemini temporarily unavailable "
                    "(status=%s). Retrying attempt %s/%s "
                    "in %s seconds.",
                    status_code,
                    attempt + 1,
                    max_attempts,
                    delay_seconds
                )

                time.sleep(delay_seconds)

                continue

            logger.exception(
                "GuardianEye Gemini request failed "
                "on attempt %s/%s (status=%s): %s",
                attempt,
                max_attempts,
                status_code,
                type(exc).__name__
            )

            if is_retryable:

                raise HTTPException(
                    status_code=503,
                    detail=(
                        "GuardianEye AI is temporarily busy. "
                        "Please wait a moment and try again."
                    )
                ) from None

            raise HTTPException(
                status_code=502,
                detail=(
                    "GuardianEye AI could not process your request. "
                    "Please try again later."
                )
            ) from None


# ==========================================
# PREDICT URL
# ==========================================

@app.post("/predict")
def predict_url(request: URLRequest):

    url = request.url.strip().lower()

    parsed = urlsplit(url)

    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise HTTPException(
            status_code=400,
            detail="Please enter a valid URL starting with http:// or https://"
        )

    if parsed.path == "":
        url = urlunsplit((
            parsed.scheme,
            parsed.netloc,
            "/",
            parsed.query,
            parsed.fragment
        ))

    try:
        parsed_url = urlparse(url)

        hostname = (parsed_url.hostname or "").lower()
        path = (parsed_url.path or "/").lower()

        hostname_features = hostname_vectorizer.transform([hostname])
        path_features = path_vectorizer.transform([path])

        numeric_features = pd.DataFrame([
            extract_features(url)
        ])

        numeric_features = numeric_features.drop(
            columns=["label", "has_www"],
            errors="ignore"
        )

        numeric_scaled = numeric_scaler.transform(numeric_features)

        combined_features = hstack([
            hostname_features,
            path_features,
            csr_matrix(numeric_scaled)
        ])

        prediction = url_model.predict(combined_features)[0]
        probabilities = url_model.predict_proba(combined_features)[0]

        classes = list(url_model.classes_)

        phishing_probability = float(
            probabilities[classes.index(1)]
        )

        safe_probability = float(
            probabilities[classes.index(0)]
        )

        result = (
            "Potential Phishing"
            if prediction == 1
            else "Safe"
        )

        safety_score = round(safe_probability * 100)

        return {
            "url": url,
            "prediction": result,
            "phishing_probability": round(phishing_probability, 2),
            "safe_probability": round(safe_probability, 2),
            "safety_score": safety_score
        }

    except HTTPException:
        raise

    except Exception:
        logger.exception("V9 URL prediction failed")

        raise HTTPException(
            status_code=500,
            detail="URL detection failed. Please try again."
        ) from None


# ==========================================
# PREDICT MESSAGE
# ==========================================

@app.post("/predict-message")
def predict_message(request: MessageRequest):

    message = request.message.strip()

    message_vector = message_vectorizer.transform(
        [message]
    )

    prediction = message_model.predict(
        message_vector
    )[0]

    probability = message_model.predict_proba(
        message_vector
    )[0]

    spam_probability = float(probability[1])

    safe_probability = float(probability[0])

    if spam_probability >= 0.75:

        result = "Potential Scam Message"

    elif spam_probability >= 0.50:

        result = "Suspicious Message"

    else:

        result = "Safe Message"

    safety_score = round(
        safe_probability * 100
    )

    return {
        "message": message,
        "prediction": result,
        "spam_probability": round(
            spam_probability, 2
        ),
        "safe_probability": round(
            safe_probability, 2
        ),
        "safety_score": safety_score
    }


# ==========================================
# ADMIN SEND NOTIFICATION TO ALL USERS
# ==========================================

@app.post("/admin/send-notification")
def send_notification(
    request: NotificationRequest,
    admin_uid: str = Depends(verify_admin)
):

    try:

        users = list(
            db.collection("users").stream()
        )

        token_to_users = {}

        for user in users:

            user_data = user.to_dict() or {}

            token = user_data.get("fcm_token")

            if isinstance(token, str) and token.strip():

                token = token.strip()

                token_to_users.setdefault(
                    token, []
                ).append(user.id)

        tokens = list(token_to_users.keys())

        if not tokens:

            raise HTTPException(
                status_code=404,
                detail="No registered device tokens found."
            )

        success_count = 0
        failure_count = 0

        invalid_tokens = []
        successful_user_ids = set()

        # FCM multicast supports up to 500 tokens
        for start in range(0, len(tokens), 500):

            batch_tokens = tokens[
                start:start + 500
            ]

            message = messaging.MulticastMessage(
                notification=messaging.Notification(
                    title=request.title,
                    body=request.body
                ),
                tokens=batch_tokens
            )

            response = (
                messaging.send_each_for_multicast(message)
            )

            success_count += response.success_count
            failure_count += response.failure_count

            for index, send_response in enumerate(
                response.responses
            ):

                token = batch_tokens[index]

                if send_response.success:

                    successful_user_ids.update(
                        token_to_users.get(token, [])
                    )

                else:

                    error = send_response.exception

                    if isinstance(
                        error,
                        messaging.UnregisteredError
                    ):

                        invalid_tokens.append(token)

        # Save notification documents
        notification_docs_saved = 0

        user_ids = list(successful_user_ids)

        logger.info(
            "Successful user IDs: %s",
            user_ids
        )

        logger.info(
            "Users to save notifications for: %s",
            len(user_ids)
        )

        for start in range(0, len(user_ids), 500):

            user_batch = user_ids[
                start:start + 500
            ]

            firestore_batch = db.batch()

            for user_id in user_batch:

                notification_ref = (
                    db.collection("notifications").document()
                )

                firestore_batch.set(
                    notification_ref,
                    {
                        "user_id": user_id,
                        "title": request.title,
                        "body": request.body,
                        "read": False,
                        "timestamp": firestore.SERVER_TIMESTAMP
                    }
                )

            firestore_batch.commit()

            notification_docs_saved += len(user_batch)

        logger.info(
            "Firestore notification records saved: %s",
            notification_docs_saved
        )

        # Remove invalid FCM tokens
        for token in invalid_tokens:

            try:

                matching_users = (
                    db.collection("users")
                    .where("fcm_token", "==", token)
                    .stream()
                )

                for user in matching_users:

                    user.reference.update(
                        {
                            "fcm_token": firestore.DELETE_FIELD
                        }
                    )

            except Exception:

                logger.warning(
                    "Could not clean up an unregistered FCM token."
                )

        logger.info(
            "Notification result: sent=%s failed=%s saved_records=%s",
            success_count,
            failure_count,
            notification_docs_saved
        )

        return {
            "success": success_count > 0,
            "message": "Notification sending completed.",
            "total_devices": len(tokens),
            "successful": success_count,
            "failed": failure_count,
            "notification_records_saved": notification_docs_saved
        }

    except HTTPException:
        raise

    except Exception:

        logger.exception(
            "Notification sending failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Failed to send notifications. Check backend logs."
        ) from None


# ==========================================
# SEND SECURITY ALERT TO ONE USER
# ==========================================

@app.post("/send-security-alert", tags=["Security Notifications"])
def send_security_alert(
    request: SecurityAlertRequest,
    credentials: HTTPAuthorizationCredentials = Depends(security)
):

    if credentials is None:
        raise HTTPException(
            status_code=401,
            detail="Missing Bearer authentication token."
        )

    if credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=401,
            detail="Authorization scheme must be Bearer."
        )

    try:
        decoded_token = auth.verify_id_token(
            credentials.credentials,
            check_revoked=False
        )

        uid = decoded_token.get("uid")

        if not uid:
            raise HTTPException(
                status_code=401,
                detail="Invalid Firebase user token."
            )

    except HTTPException:
        raise

    except Exception:
        logger.warning("Security alert authentication failed.")
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired Firebase ID token."
        ) from None

    user_ref = db.collection("users").document(uid)

    try:
        user_doc = user_ref.get()

        if not user_doc.exists:
            raise HTTPException(
                status_code=404,
                detail="User profile not found."
            )

        user_data = user_doc.to_dict() or {}
        token = user_data.get("fcm_token")

        if not isinstance(token, str) or not token.strip():
            raise HTTPException(
                status_code=404,
                detail="FCM device token not found."
            )

        notification_ref = db.collection("notifications").document()

        notification_ref.set({
            "user_id": uid,
            "title": request.title,
            "body": request.body,
            "type": request.type,
            "detected_content": request.detected_content,
            "severity": request.severity,
            "is_read": False,
            "created_at": firestore.SERVER_TIMESTAMP
        })

        message = messaging.Message(
            token=token.strip(),
            notification=messaging.Notification(
                title=request.title,
                body=request.body
            ),
            data={
                "type": request.type,
                "severity": request.severity,
                "detected_content": request.detected_content,
                "notification_id": notification_ref.id
            },
            android=messaging.AndroidConfig(
                priority="high",
                notification=messaging.AndroidNotification(
                    channel_id="guardianeye_alerts",
                    sound="default"
                )
            )
        )

        message_id = messaging.send(message)

        return {
            "success": True,
            "message": "Security alert sent successfully.",
            "notification_id": notification_ref.id,
            "message_id": message_id
        }

    except HTTPException:
        raise

    except messaging.UnregisteredError:
        try:
            user_ref.update({
                "fcm_token": firestore.DELETE_FIELD
            })
        except Exception:
            logger.warning("Could not remove invalid FCM token.")

        logger.warning("Unregistered FCM token for user %s.", uid)

        raise HTTPException(
            status_code=410,
            detail="FCM device token is no longer registered."
        ) from None

    except Exception:
        logger.exception("Security alert delivery failed.")

        raise HTTPException(
            status_code=500,
            detail="Failed to send security alert."
        ) from None


# ==========================================
# FILE SECURITY SCANNING
# ==========================================

@app.post("/scan-file", tags=["File Security"])
async def scan_file(file: UploadFile = File(...)):

    """
    Analyze supported documents and images
    using OCR and heuristic rules.
    """

    filename = Path(
        file.filename or ""
    ).name

    if not filename:

        raise HTTPException(
            status_code=400,
            detail="A filename is required."
        )

    data = await file.read(
        MAX_FILE_BYTES + 1
    )

    if not data:

        raise HTTPException(
            status_code=400,
            detail="The selected file is empty."
        )

    if len(data) > MAX_FILE_BYTES:

        raise HTTPException(
            status_code=413,
            detail="File exceeds the 10 MB limit."
        )

    try:

        return scan_uploaded_file(
            filename,
            data,
            message_model=message_model,
            message_vectorizer=message_vectorizer
        )

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from None

    except Exception:

        logger.exception(
            "File analysis failed"
        )

        raise HTTPException(
            status_code=500,
            detail="File analysis failed. Check backend logs."
        ) from None
