"""Database layer for LeafScan AI + Kisan Shop.

All tables live here. `init_db()` is safe to run on every start: it creates
missing tables, adds missing columns to old databases, and seeds products.
"""
import json
import os
import re
import sqlite3

from werkzeug.security import generate_password_hash

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.environ.get("DATABASE_PATH", os.path.join(BASE_DIR, "database.db"))


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def norm_key(s):
    """'Apple___Apple_scab' -> 'appleapplescab' (used to match disease names)."""
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def _add_column(c, table, col, ddl):
    cols = [r[1] for r in c.execute(f"PRAGMA table_info({table})")]
    if col not in cols:
        c.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")


# Which products to recommend for which detected disease (PlantVillage class names).
# Numbers are product ids from products_seed.json.
PREVENTIVE = [15, 11, 7, 12]  # vermicompost, potash, neem oil, trichoderma
DISEASE_PRODUCTS = {
    "Apple___Apple_scab": [1, 21, 18],
    "Apple___Black_rot": [9, 1, 23],
    "Apple___Cedar_apple_rust": [16, 1, 23],
    "Cherry_(including_sour)___Powdery_mildew": [33, 9, 21],
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": [1, 16, 23],
    "Corn_(maize)___Common_rust_": [16, 1, 23],
    "Corn_(maize)___Northern_Leaf_Blight": [1, 16],
    "Grape___Black_rot": [1, 21, 23],
    "Grape___Esca_(Black_Measles)": [9, 12],
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": [18, 1],
    "Orange___Haunglongbing_(Citrus_greening)": [2, 25, 35],
    "Peach___Bacterial_spot": [18, 31],
    "Pepper,_bell___Bacterial_spot": [18, 31],
    "Potato___Early_blight": [1, 23],
    "Potato___Late_blight": [17, 1],
    "Squash___Powdery_mildew": [33, 9],
    "Strawberry___Leaf_scorch": [1, 9, 18],
    "Tomato___Bacterial_spot": [18, 31],
    "Tomato___Early_blight": [1, 23],
    "Tomato___Late_blight": [17, 1],
    "Tomato___Leaf_Mold": [1, 23],
    "Tomato___Septoria_leaf_spot": [1, 18],
    "Tomato___Spider_mites Two-spotted_spider_mite": [7, 28],
    "Tomato___Target_Spot": [1, 23],
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": [2, 25, 32],
    "Tomato___Tomato_mosaic_virus": [7, 35],
}


def init_db():
    conn = get_db()
    c = conn.cursor()

    # ── Core tables (original project) ──
    c.execute("""CREATE TABLE IF NOT EXISTS users (
        id       INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password TEXT NOT NULL,
        created  TEXT DEFAULT (datetime('now'))
    )""")
    _add_column(c, "users", "is_admin", "INTEGER DEFAULT 0")

    c.execute("""CREATE TABLE IF NOT EXISTS predictions (
        id           INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id      INTEGER,
        filename     TEXT,
        disease_name TEXT,
        confidence   REAL,
        created      TEXT DEFAULT (datetime('now'))
    )""")

    c.execute("""CREATE TABLE IF NOT EXISTS feedbacks (
        id      INTEGER PRIMARY KEY AUTOINCREMENT,
        name    TEXT,
        text    TEXT,
        rating  INTEGER,
        created TEXT DEFAULT (datetime('now'))
    )""")
    _add_column(c, "feedbacks", "category", "TEXT DEFAULT 'General'")
    _add_column(c, "feedbacks", "has_audio", "INTEGER DEFAULT 0")
    _add_column(c, "feedbacks", "audio_path", "TEXT")

    # ── Shop tables ──
    c.execute("""CREATE TABLE IF NOT EXISTS products (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        name        TEXT NOT NULL,
        hindi       TEXT DEFAULT '',
        icon        TEXT DEFAULT '🌿',
        image       TEXT,
        category    TEXT NOT NULL,
        price       REAL NOT NULL CHECK (price > 0),
        mrp         REAL NOT NULL,
        unit        TEXT DEFAULT '',
        description TEXT DEFAULT '',
        rating      REAL DEFAULT 4.0,
        reviews     INTEGER DEFAULT 0,
        badge       TEXT,
        stock       INTEGER NOT NULL DEFAULT 0 CHECK (stock >= 0),
        active      INTEGER NOT NULL DEFAULT 1,
        created     TEXT DEFAULT (datetime('now'))
    )""")

    c.execute("""CREATE TABLE IF NOT EXISTS disease_products (
        disease_key  TEXT NOT NULL,
        disease_name TEXT NOT NULL,
        product_id   INTEGER NOT NULL REFERENCES products(id) ON DELETE CASCADE,
        PRIMARY KEY (disease_key, product_id)
    )""")

    c.execute("""CREATE TABLE IF NOT EXISTS orders (
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        order_id   TEXT UNIQUE,
        name       TEXT,
        phone      TEXT,
        address    TEXT,
        pincode    TEXT,
        payment    TEXT,
        items_json TEXT,
        total      REAL,
        status     TEXT DEFAULT 'Confirmed',
        created    TEXT DEFAULT (datetime('now'))
    )""")
    _add_column(c, "orders", "user_id", "INTEGER")
    _add_column(c, "orders", "subtotal", "REAL DEFAULT 0")
    _add_column(c, "orders", "delivery_fee", "REAL DEFAULT 0")
    _add_column(c, "orders", "payment_status", "TEXT DEFAULT 'COD'")
    _add_column(c, "orders", "razorpay_order_id", "TEXT")
    _add_column(c, "orders", "razorpay_payment_id", "TEXT")

    c.execute("""CREATE TABLE IF NOT EXISTS order_items (
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        order_id   TEXT NOT NULL,
        product_id INTEGER,
        name       TEXT NOT NULL,
        price      REAL NOT NULL,
        qty        INTEGER NOT NULL
    )""")
    c.execute("CREATE INDEX IF NOT EXISTS idx_order_items_order ON order_items(order_id)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_orders_user ON orders(user_id)")

    c.execute("""CREATE TABLE IF NOT EXISTS wishlist (
        user_id    INTEGER NOT NULL,
        product_id INTEGER NOT NULL REFERENCES products(id) ON DELETE CASCADE,
        PRIMARY KEY (user_id, product_id)
    )""")

    conn.commit()
    _seed_products(conn)
    _seed_admin(conn)
    conn.close()


def _seed_products(conn):
    """Fill products + disease links the first time only (empty table)."""
    if conn.execute("SELECT COUNT(*) FROM products").fetchone()[0] > 0:
        return
    seed_path = os.path.join(BASE_DIR, "products_seed.json")
    if not os.path.exists(seed_path):
        return
    with open(seed_path, encoding="utf-8") as f:
        products = json.load(f)
    for p in products:
        conn.execute(
            """INSERT INTO products
               (id, name, hindi, icon, category, price, mrp, unit, description,
                rating, reviews, badge, stock)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (p["id"], p["name"], p.get("hindi", ""), p.get("icon", "🌿"), p["category"],
             p["price"], p["mrp"], p.get("unit", ""), p.get("description", ""),
             p.get("rating", 4.0), p.get("reviews", 0), p.get("badge"), p.get("stock", 100)),
        )
    for disease, ids in DISEASE_PRODUCTS.items():
        for pid in ids:
            conn.execute(
                "INSERT OR IGNORE INTO disease_products (disease_key, disease_name, product_id) VALUES (?,?,?)",
                (norm_key(disease), disease, pid),
            )
    conn.commit()


def _seed_admin(conn):
    """Create the admin account from ADMIN_USERNAME / ADMIN_PASSWORD env vars.

    No admin account is created unless both environment variables are set.
    """
    username = os.environ.get("ADMIN_USERNAME")
    password = os.environ.get("ADMIN_PASSWORD")
    if username and password:
        row = conn.execute("SELECT id FROM users WHERE username=?", (username,)).fetchone()
        hashed = generate_password_hash(password)
        if row:
            conn.execute("UPDATE users SET password=?, is_admin=1 WHERE id=?", (hashed, row["id"]))
        else:
            conn.execute("INSERT INTO users (username, password, is_admin) VALUES (?,?,1)", (username, hashed))
        conn.commit()
        return
    print("Admin account not initialized: set ADMIN_USERNAME and ADMIN_PASSWORD.")
