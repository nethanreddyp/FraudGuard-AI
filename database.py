
import sqlite3

DB_NAME = "fraudguard.db"


# =====================================================
# 1. DATABASE CONNECTION
# =====================================================

def get_connection():

    conn = sqlite3.connect(DB_NAME)

    conn.row_factory = sqlite3.Row

    conn.execute("PRAGMA foreign_keys = ON")

    return conn


# =====================================================
# 2. CREATE AND UPDATE DATABASE TABLES
# =====================================================

def create_tables():

    conn = get_connection()
    cursor = conn.cursor()

    try:

        # User accounts table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fullname TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                phone TEXT,
                password TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Detection history table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS detection_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                total_transactions INTEGER NOT NULL,
                suspicious_transactions INTEGER NOT NULL,
                detection_rate REAL NOT NULL DEFAULT 0.0,
                detection_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id)
                    REFERENCES users(id)
                    ON DELETE CASCADE
            )
        """)

        # AUTOMATIC DATABASE MIGRATION

        cursor.execute(
            "PRAGMA table_info(detection_history)"
        )

        existing_columns = [
            column["name"]
            for column in cursor.fetchall()
        ]

        if "detection_rate" not in existing_columns:

            cursor.execute("""
                ALTER TABLE detection_history
                ADD COLUMN detection_rate REAL DEFAULT 0.0
            """)

            print("Added missing column: detection_rate")

        conn.commit()

        print("FraudGuard database initialized successfully!")
        print("User accounts table: READY")
        print("Detection history table: READY")
        print("Database migration: SUCCESS")

    except Exception:

        conn.rollback()
        raise

    finally:

        conn.close()


# =====================================================
# 3. SAVE DETECTION HISTORY
# =====================================================

def save_detection_run(
    user_id,
    total_transactions,
    suspicious_transactions
):

    if total_transactions < 0 or suspicious_transactions < 0:
        raise ValueError("Transaction counts cannot be negative.")

    if suspicious_transactions > total_transactions:
        raise ValueError(
            "Suspicious transactions cannot exceed total transactions."
        )

    detection_rate = (
        suspicious_transactions / total_transactions * 100
        if total_transactions > 0 else 0.0
    )

    conn = get_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO detection_history (
                user_id,
                total_transactions,
                suspicious_transactions,
                detection_rate
            )
            VALUES (?, ?, ?, ?)
        """, (
            user_id,
            total_transactions,
            suspicious_transactions,
            detection_rate
        ))

        conn.commit()

        print("Detection history saved successfully!")

        return cursor.lastrowid

    except Exception:

        conn.rollback()
        raise

    finally:

        conn.close()


# =====================================================
# 4. GET USER DETECTION HISTORY
# =====================================================

def get_detection_history(user_id):

    conn = get_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT
                id,
                user_id,
                total_transactions,
                suspicious_transactions,
                detection_rate,
                detection_date
            FROM detection_history
            WHERE user_id = ?
            ORDER BY detection_date DESC, id DESC
        """, (user_id,))

        records = cursor.fetchall()

        return [dict(record) for record in records]

    finally:

        conn.close()


# =====================================================
# 5. GET DETECTION SUMMARY
# =====================================================

def get_detection_summary(user_id):

    conn = get_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT
                COUNT(*) AS total_runs,
                COALESCE(SUM(total_transactions), 0)
                    AS total_transactions,
                COALESCE(SUM(suspicious_transactions), 0)
                    AS suspicious_transactions
            FROM detection_history
            WHERE user_id = ?
        """, (user_id,))

        return dict(cursor.fetchone())

    finally:

        conn.close()


# =====================================================
# 6. DATABASE VERIFICATION
# =====================================================

if __name__ == "__main__":

    create_tables()

    print("\nDATABASE VERIFICATION")

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute(
        "PRAGMA table_info(detection_history)"
    )

    for column in cursor.fetchall():

        print(
            f"{column['name']} - {column['type']}"
        )

    conn.close()

    print("\nFraudGuard AI database is ready!")
