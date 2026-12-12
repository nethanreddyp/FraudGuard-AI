
import bcrypt
from database import get_connection


def register_user(fullname, email, phone, password):
    conn = get_connection()
    cursor = conn.cursor()

    hashed_password = bcrypt.hashpw(
        password.encode("utf-8"),
        bcrypt.gensalt()
    ).decode("utf-8")

    try:
        cursor.execute("""
            INSERT INTO users (fullname, email, phone, password)
            VALUES (?, ?, ?, ?)
        """, (fullname, email.lower().strip(), phone, hashed_password))

        conn.commit()
        return True, "Account created successfully!"

    except Exception as e:
        if "UNIQUE constraint failed" in str(e):
            return False, "Email already registered!"
        return False, "Registration failed: " + str(e)

    finally:
        conn.close()


def login_user(email, password):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        "SELECT * FROM users WHERE email = ?",
        (email.lower().strip(),)
    )

    user = cursor.fetchone()
    conn.close()

    if user:
        stored_password = user["password"].encode("utf-8")

        if bcrypt.checkpw(password.encode("utf-8"), stored_password):
            return dict(user)

    return None


def get_user_profile(user_id):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        "SELECT id, fullname, email, phone, created_at FROM users WHERE id = ?",
        (user_id,)
    )

    user = cursor.fetchone()
    conn.close()

    return dict(user) if user else None
