"""
database.py
-----------
SQLite database connection, initialization, and CRUD helpers for
crop_recommendation.db (users, recommendations, bookings, disease_detections,
experts, expert_messages, notifications).
"""

import os
import sqlite3
from typing import Optional

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "crop_recommendation.db")


def get_db_connection() -> sqlite3.Connection:
    """Create and return a SQLite connection with row dictionary access."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db() -> None:
    """Create the users, recommendations, and bookings tables if they do not exist."""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                mobile TEXT NOT NULL,
                username TEXT NOT NULL UNIQUE,
                password TEXT NOT NULL
            );
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS recommendations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                nitrogen REAL NOT NULL,
                phosphorus REAL NOT NULL,
                potassium REAL NOT NULL,
                temperature REAL NOT NULL,
                humidity REAL NOT NULL,
                ph REAL NOT NULL,
                rainfall REAL NOT NULL,
                soil_type TEXT NOT NULL,
                location TEXT NOT NULL,
                recommended_crop TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            );
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS bookings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                customer_name TEXT NOT NULL,
                mobile TEXT NOT NULL,
                email TEXT NOT NULL,
                selected_crop TEXT NOT NULL,
                booking_date TEXT NOT NULL,
                service_type TEXT NOT NULL,
                location TEXT NOT NULL,
                requirements TEXT,
                status TEXT NOT NULL DEFAULT 'Confirmed',
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            );
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS disease_detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                crop_name TEXT NOT NULL,
                image_filename TEXT NOT NULL,
                capture_source TEXT NOT NULL,
                predicted_disease TEXT NOT NULL,
                confidence REAL,
                severity TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            );
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS experts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                title TEXT NOT NULL,
                specialization TEXT NOT NULL,
                experience_years INTEGER NOT NULL DEFAULT 5,
                languages TEXT NOT NULL DEFAULT 'English, Hindi',
                phone TEXT NOT NULL,
                email TEXT NOT NULL,
                availability TEXT NOT NULL DEFAULT 'Online • Mon–Sat, 9 AM – 6 PM',
                bio TEXT NOT NULL,
                avatar_initials TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS expert_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                expert_id INTEGER NOT NULL,
                sender_role TEXT NOT NULL,
                subject TEXT DEFAULT '',
                message TEXT NOT NULL,
                is_read INTEGER NOT NULL DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE,
                FOREIGN KEY (expert_id) REFERENCES experts (id) ON DELETE CASCADE
            );
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS notifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                expert_id INTEGER,
                title TEXT NOT NULL,
                message TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'expert',
                link_url TEXT,
                is_read INTEGER NOT NULL DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE,
                FOREIGN KEY (expert_id) REFERENCES experts (id) ON DELETE SET NULL
            );
            """
        )

        _seed_default_experts(cursor)

        conn.commit()
    finally:
        conn.close()


DEFAULT_EXPERTS = [
    (
        "Dr. Kavitha Rao",
        "Senior Soil & Crop Agronomist",
        "Soil N-P-K Balance, Rice, Wheat, Cotton & Pulse Yield",
        14,
        "English, Hindi, Telugu",
        "+91 98450 21470",
        "kavitha.rao@agriexpert.in",
        "Online • Mon–Sat, 9:00 AM – 6:30 PM",
        "Ph.D. in Agronomy with 14 years advising farmers on soil nutrient management, pH correction, and season-wise crop selection.",
        "KR",
    ),
    (
        "Prof. Rajesh Verma",
        "Plant Pathologist & Disease Specialist",
        "Leaf Blight, Rust, Powdery Mildew & Viral Control",
        12,
        "English, Hindi, Marathi",
        "+91 98201 55390",
        "rajesh.verma@agriexpert.in",
        "Online • Mon–Sun, 8:30 AM – 8:00 PM",
        "Plant pathology researcher specializing in early leaf disease diagnosis, safe fungicide schedules, and resistance management.",
        "RV",
    ),
    (
        "Dr. Ananya Deshmukh",
        "Horticulture & Drip Irrigation Expert",
        "Banana, Mango, Pomegranate, Coffee & Water Scheduling",
        10,
        "English, Marathi, Kannada",
        "+91 97654 33810",
        "ananya.deshmukh@agriexpert.in",
        "Available • Mon–Sat, 10:00 AM – 6:00 PM",
        "Helps orchards and commercial farms optimize fertigation, micro-irrigation, and canopy health for high-value crops.",
        "AD",
    ),
    (
        "Er. Suresh Nair",
        "Integrated Pest & Organic Farming Advisor",
        "Bio-Pesticides, Soil Microbiome & Sustainable Farming",
        9,
        "English, Malayalam, Tamil",
        "+91 94471 80245",
        "suresh.nair@agriexpert.in",
        "Online • Mon–Sat, 9:00 AM – 5:30 PM",
        "Guides transition to low-residue crop protection, neem/trichoderma formulations, and weather-resilient field practices.",
        "SN",
    ),
]


def _seed_default_experts(cursor: sqlite3.Cursor) -> None:
    """Populate default agriculture experts if the experts table is empty."""
    cursor.execute("SELECT COUNT(*) FROM experts")
    if cursor.fetchone()[0] == 0:
        cursor.executemany(
            """
            INSERT INTO experts (
                name, title, specialization, experience_years, languages,
                phone, email, availability, bio, avatar_initials
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            DEFAULT_EXPERTS,
        )


# --- User Operations ---

def create_user(
    full_name: str, email: str, mobile: str, username: str, password_hash: str
) -> int:
    """Insert a new user and return their user ID."""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO users (full_name, email, mobile, username, password)
            VALUES (?, ?, ?, ?, ?)
            """,
            (full_name, email.lower(), mobile, username, password_hash),
        )
        conn.commit()
        return cursor.lastrowid
    finally:
        conn.close()


def get_user_by_identifier(identifier: str) -> Optional[sqlite3.Row]:
    """Find a user by either email (case-insensitive) or username."""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT * FROM users
            WHERE LOWER(email) = LOWER(?) OR LOWER(username) = LOWER(?)
            LIMIT 1
            """,
            (identifier.strip(), identifier.strip()),
        )
        return cursor.fetchone()
    finally:
        conn.close()


def get_user_by_id(user_id: int) -> Optional[sqlite3.Row]:
    """Retrieve a user record by ID."""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE id = ?", (user_id,))
        return cursor.fetchone()
    finally:
        conn.close()


def check_duplicate_user(email: str, username: str) -> Optional[str]:
    """Return an error message if email or username is already registered."""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id FROM users WHERE LOWER(email) = LOWER(?)", (email.strip(),)
        )
        if cursor.fetchone():
            return "An account with this email address already exists."

        cursor.execute(
            "SELECT id FROM users WHERE LOWER(username) = LOWER(?)", (username.strip(),)
        )
        if cursor.fetchone():
            return "This username is already taken. Please choose another."

        return None
    finally:
        conn.close()


def update_user_password(email: str, username: str, new_password_hash: str) -> bool:
    """Reset password when both email and username match a registered user."""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            UPDATE users
            SET password = ?
            WHERE LOWER(email) = LOWER(?) AND LOWER(username) = LOWER(?)
            """,
            (new_password_hash, email.strip(), username.strip()),
        )
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()


# --- Recommendation Operations ---

def save_recommendation(
    user_id: int,
    nitrogen: float,
    phosphorus: float,
    potassium: float,
    temperature: float,
    humidity: float,
    ph: float,
    rainfall: float,
    soil_type: str,
    location: str,
    recommended_crop: str,
) -> int:
    """Save a crop prediction record into SQLite."""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO recommendations (
                user_id, nitrogen, phosphorus, potassium,
                temperature, humidity, ph, rainfall,
                soil_type, location, recommended_crop
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                nitrogen,
                phosphorus,
                potassium,
                temperature,
                humidity,
                ph,
                rainfall,
                soil_type,
                location,
                recommended_crop,
            ),
        )
        conn.commit()
        return cursor.lastrowid
    finally:
        conn.close()


def get_user_recommendations(user_id: int) -> list:
    """Fetch all recommendations created by a given user, newest first."""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT * FROM recommendations
            WHERE user_id = ?
            ORDER BY created_at DESC, id DESC
            """,
            (user_id,),
        )
        return cursor.fetchall()
    finally:
        conn.close()


# --- Booking Operations ---

def create_booking(
    user_id: int,
    customer_name: str,
    mobile: str,
    email: str,
    selected_crop: str,
    booking_date: str,
    service_type: str,
    location: str,
    requirements: str,
    status: str = "Confirmed",
) -> int:
    """Insert a new agricultural service booking and return the booking ID."""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO bookings (
                user_id, customer_name, mobile, email,
                selected_crop, booking_date, service_type,
                location, requirements, status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                customer_name,
                mobile,
                email,
                selected_crop,
                booking_date,
                service_type,
                location,
                requirements,
                status,
            ),
        )
        conn.commit()
        return cursor.lastrowid
    finally:
        conn.close()


def get_user_bookings(user_id: int) -> list:
    """Fetch all bookings made by the logged-in user, newest first."""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT * FROM bookings
            WHERE user_id = ?
            ORDER BY id DESC
            """,
            (user_id,),
        )
        return cursor.fetchall()
    finally:
        conn.close()


def get_booking_by_id(booking_id: int, user_id: int) -> Optional[sqlite3.Row]:
    """Fetch a single booking belonging to the logged-in user."""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM bookings WHERE id = ? AND user_id = ?",
            (booking_id, user_id),
        )
        return cursor.fetchone()
    finally:
        conn.close()


def cancel_booking(booking_id: int, user_id: int) -> bool:
    """Allow a user to cancel one of their own bookings."""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            UPDATE bookings
            SET status = 'Cancelled'
            WHERE id = ? AND user_id = ? AND status != 'Cancelled'
            """,
            (booking_id, user_id),
        )
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()


# --- Disease Detection Operations ---

def save_disease_detection(
    user_id: int,
    crop_name: str,
    image_filename: str,
    capture_source: str,
    predicted_disease: str,
    confidence: float,
    severity: str,
) -> int:
    """Persist a leaf disease detection scan in SQLite."""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO disease_detections (
                user_id, crop_name, image_filename, capture_source,
                predicted_disease, confidence, severity
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                crop_name,
                image_filename,
                capture_source,
                predicted_disease,
                confidence,
                severity,
            ),
        )
        conn.commit()
        return cursor.lastrowid
    finally:
        conn.close()


def get_user_disease_detections(user_id: int) -> list:
    """Fetch all leaf disease scans for the logged-in user, newest first."""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT * FROM disease_detections
            WHERE user_id = ?
            ORDER BY created_at DESC, id DESC
            """,
            (user_id,),
        )
        return cursor.fetchall()
    finally:
        conn.close()


# --- Agriculture Expert Contact, Conversation & Notification Operations ---

def get_all_experts() -> list:
    """Return all registered agriculture experts ordered by ID."""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM experts ORDER BY id ASC")
        return cursor.fetchall()
    finally:
        conn.close()


def get_expert_by_id(expert_id: int) -> Optional[sqlite3.Row]:
    """Return a single agriculture expert by ID."""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM experts WHERE id = ?", (expert_id,))
        return cursor.fetchone()
    finally:
        conn.close()


def create_expert(
    name: str,
    title: str,
    specialization: str,
    experience_years: int,
    languages: str,
    phone: str,
    email: str,
    availability: str,
    bio: str,
) -> int:
    """Add a new agriculture expert contact to the directory."""
    parts = [p[0].upper() for p in name.replace("Dr.", "").replace("Prof.", "").replace("Er.", "").split() if p]
    initials = "".join(parts[:2]) or "AE"
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO experts (
                name, title, specialization, experience_years, languages,
                phone, email, availability, bio, avatar_initials
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                name,
                title,
                specialization,
                experience_years,
                languages,
                phone,
                email,
                availability,
                bio,
                initials,
            ),
        )
        conn.commit()
        return cursor.lastrowid
    finally:
        conn.close()


def save_expert_message(
    user_id: int,
    expert_id: int,
    sender_role: str,
    message: str,
    subject: str = "",
    is_read: int = 0,
) -> int:
    """Persist a conversation message between a user and an agriculture expert."""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO expert_messages (
                user_id, expert_id, sender_role, subject, message, is_read
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (user_id, expert_id, sender_role, subject, message, is_read),
        )
        conn.commit()
        return cursor.lastrowid
    finally:
        conn.close()


def get_conversation_messages(user_id: int, expert_id: int) -> list:
    """Fetch all messages in chronological order for a user-expert thread."""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT * FROM expert_messages
            WHERE user_id = ? AND expert_id = ?
            ORDER BY id ASC
            """,
            (user_id, expert_id),
        )
        return cursor.fetchall()
    finally:
        conn.close()


def mark_conversation_read(user_id: int, expert_id: int) -> None:
    """Mark all incoming expert messages in a conversation as read."""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            UPDATE expert_messages
            SET is_read = 1
            WHERE user_id = ? AND expert_id = ? AND sender_role = 'expert' AND is_read = 0
            """,
            (user_id, expert_id),
        )
        cursor.execute(
            """
            UPDATE notifications
            SET is_read = 1
            WHERE user_id = ? AND expert_id = ? AND is_read = 0
            """,
            (user_id, expert_id),
        )
        conn.commit()
    finally:
        conn.close()


def get_expert_conversation_summaries(user_id: int) -> list:
    """Return experts annotated with latest message preview and unread reply count."""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT
                e.*,
                (
                    SELECT m.message
                    FROM expert_messages m
                    WHERE m.user_id = ? AND m.expert_id = e.id
                    ORDER BY m.id DESC
                    LIMIT 1
                ) AS last_message,
                (
                    SELECT m.created_at
                    FROM expert_messages m
                    WHERE m.user_id = ? AND m.expert_id = e.id
                    ORDER BY m.id DESC
                    LIMIT 1
                ) AS last_message_at,
                (
                    SELECT COUNT(*)
                    FROM expert_messages m
                    WHERE m.user_id = ? AND m.expert_id = e.id
                      AND m.sender_role = 'expert' AND m.is_read = 0
                ) AS unread_count
            FROM experts e
            ORDER BY e.id ASC
            """,
            (user_id, user_id, user_id),
        )
        return cursor.fetchall()
    finally:
        conn.close()


def create_notification(
    user_id: int,
    title: str,
    message: str,
    category: str = "expert",
    expert_id: Optional[int] = None,
    link_url: Optional[str] = None,
) -> int:
    """Insert an in-app notification for the user."""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO notifications (
                user_id, expert_id, title, message, category, link_url, is_read
            )
            VALUES (?, ?, ?, ?, ?, ?, 0)
            """,
            (user_id, expert_id, title, message, category, link_url),
        )
        conn.commit()
        return cursor.lastrowid
    finally:
        conn.close()


def get_user_notifications(user_id: int, limit: int = 20) -> list:
    """Fetch recent notifications for a user, unread and newest first."""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT n.*, e.name AS expert_name, e.title AS expert_title, e.avatar_initials
            FROM notifications n
            LEFT JOIN experts e ON n.expert_id = e.id
            WHERE n.user_id = ?
            ORDER BY n.is_read ASC, n.id DESC
            LIMIT ?
            """,
            (user_id, limit),
        )
        return cursor.fetchall()
    finally:
        conn.close()


def get_unread_notification_count(user_id: int) -> int:
    """Count unread notifications for a user."""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT COUNT(*) FROM notifications WHERE user_id = ? AND is_read = 0",
            (user_id,),
        )
        return int(cursor.fetchone()[0])
    finally:
        conn.close()


def mark_notification_read(notification_id: int, user_id: int) -> bool:
    """Mark a single user notification as read."""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            UPDATE notifications
            SET is_read = 1
            WHERE id = ? AND user_id = ?
            """,
            (notification_id, user_id),
        )
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()


def mark_all_notifications_read(user_id: int) -> int:
    """Mark all notifications and unread expert messages as read for a user."""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE notifications SET is_read = 1 WHERE user_id = ? AND is_read = 0",
            (user_id,),
        )
        updated = cursor.rowcount
        cursor.execute(
            """
            UPDATE expert_messages
            SET is_read = 1
            WHERE user_id = ? AND sender_role = 'expert' AND is_read = 0
            """,
            (user_id,),
        )
        conn.commit()
        return updated
    finally:
        conn.close()
