"""Kisan Shop: products API, secure checkout, payments, My Orders, wishlist, admin."""
import base64
import datetime
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import urllib.error
import urllib.request
from functools import wraps

from flask import (Blueprint, current_app, jsonify, redirect, render_template,
                   request, session, url_for)
from werkzeug.utils import secure_filename

from db import PREVENTIVE, get_db, norm_key

shop_bp = Blueprint("shop", __name__)

CATEGORIES = {"fungicide", "insecticide", "fertilizer", "herbicide", "bio", "seed"}
ORDER_STATUSES = ["Confirmed", "Packed", "Shipped", "Delivered", "Cancelled"]
FREE_DELIVERY_ABOVE = 499
DELIVERY_FEE = 49
MAX_QTY_PER_ITEM = 50
IMAGE_EXT = {"png", "jpg", "jpeg", "webp"}


# ───────────────────────── helpers ─────────────────────────
def login_required_json(fn):
    @wraps(fn)
    def wrapper(*a, **kw):
        if "user_id" not in session:
            return jsonify({"error": "Please log in to continue.", "login_required": True}), 401
        return fn(*a, **kw)
    return wrapper


def admin_required(fn):
    @wraps(fn)
    def wrapper(*a, **kw):
        if "user_id" not in session:
            return redirect(url_for("login", next=request.path))
        if not session.get("is_admin"):
            if request.path.startswith("/admin/api/"):
                return jsonify({"error": "Admin access required"}), 403
            return render_template("error.html", message="Admin access required."), 403
        return fn(*a, **kw)
    return wrapper


def product_dict(r):
    mrp, price = float(r["mrp"]), float(r["price"])
    d = {
        "id": r["id"], "name": r["name"], "hindi": r["hindi"] or "", "icon": r["icon"] or "🌿",
        "image_url": f"/static/product_images/{r['image']}" if r["image"] else None,
        "category": r["category"], "price": price, "mrp": mrp,
        "discount": round((mrp - price) / mrp * 100) if mrp > price else 0,
        "desc": r["description"] or "", "unit": r["unit"] or "",
        "rating": r["rating"], "reviews": r["reviews"], "badge": r["badge"],
        "stock": r["stock"], "active": r["active"],
    }
    if "disease" in r.keys():
        d["disease"] = r["disease"] or ""
    return d


PRODUCT_SELECT = """SELECT p.*,
    (SELECT GROUP_CONCAT(dp.disease_name, ', ') FROM disease_products dp WHERE dp.product_id = p.id) AS disease
    FROM products p"""


def get_recommendations(disease_name):
    """Products for a detected disease. Healthy plants get preventive-care products."""
    if not disease_name:
        return []
    conn = get_db()
    try:
        if "healthy" in disease_name.lower():
            ids = PREVENTIVE
            qs = ",".join("?" * len(ids))
            rows = conn.execute(f"{PRODUCT_SELECT} WHERE p.active=1 AND p.id IN ({qs})", ids).fetchall()
        else:
            key = norm_key(disease_name)
            rows = conn.execute(
                f"""{PRODUCT_SELECT} WHERE p.active=1 AND p.id IN
                    (SELECT product_id FROM disease_products WHERE disease_key = ?)""", (key,)
            ).fetchall()
            if not rows:  # fuzzy fallback: one name contains the other
                keys = [r[0] for r in conn.execute("SELECT DISTINCT disease_key FROM disease_products")]
                match = [k for k in keys if k and (k in key or key in k)]
                if match:
                    qs = ",".join("?" * len(match))
                    rows = conn.execute(
                        f"""{PRODUCT_SELECT} WHERE p.active=1 AND p.id IN
                            (SELECT product_id FROM disease_products WHERE disease_key IN ({qs}))""", match
                    ).fetchall()
        return [product_dict(r) for r in rows]
    finally:
        conn.close()


def razorpay_keys():
    return os.environ.get("RAZORPAY_KEY_ID", ""), os.environ.get("RAZORPAY_KEY_SECRET", "")


def create_razorpay_order(amount_rupees, receipt):
    key_id, key_secret = razorpay_keys()
    body = json.dumps({"amount": int(round(amount_rupees * 100)), "currency": "INR", "receipt": receipt}).encode()
    req = urllib.request.Request("https://api.razorpay.com/v1/orders", data=body, method="POST")
    token = base64.b64encode(f"{key_id}:{key_secret}".encode()).decode()
    req.add_header("Authorization", f"Basic {token}")
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read())["id"]


def restore_stock(conn, order_id):
    for it in conn.execute("SELECT product_id, qty FROM order_items WHERE order_id=?", (order_id,)):
        if it["product_id"] is not None:
            conn.execute("UPDATE products SET stock = stock + ? WHERE id=?", (it["qty"], it["product_id"]))


def new_order_id():
    return "LS" + datetime.datetime.now().strftime("%y%m%d") + secrets.token_hex(3).upper()


# ───────────────────────── public product APIs ─────────────────────────
@shop_bp.route("/shop")
def shop():
    return render_template("shop.html")


@shop_bp.route("/api/products")
def api_products():
    conn = get_db()
    rows = conn.execute(f"{PRODUCT_SELECT} WHERE p.active=1 ORDER BY p.id").fetchall()
    conn.close()
    return jsonify({"products": [product_dict(r) for r in rows],
                    "free_delivery_above": FREE_DELIVERY_ABOVE, "delivery_fee": DELIVERY_FEE})


@shop_bp.route("/api/recommend")
def api_recommend():
    disease = request.args.get("disease", "")
    return jsonify({"disease": disease, "products": get_recommendations(disease)})


# ───────────────────────── checkout ─────────────────────────
@shop_bp.route("/api/order", methods=["POST"])
@login_required_json
def api_order():
    data = request.get_json(silent=True) or {}
    name = (data.get("name") or "").strip()
    phone = re.sub(r"[\s\-+]", "", data.get("phone") or "")
    phone = phone[2:] if phone.startswith("91") and len(phone) == 12 else phone
    address = (data.get("address") or "").strip()
    pincode = (data.get("pincode") or "").strip()
    payment = data.get("payment", "cod")

    if not name or not address:
        return jsonify({"error": "नाम और पता ज़रूरी है।"}), 400
    if not re.fullmatch(r"[6-9]\d{9}", phone):
        return jsonify({"error": "सही 10 अंकों का Mobile number डालें।"}), 400
    if not re.fullmatch(r"\d{6}", pincode):
        return jsonify({"error": "सही 6 अंकों का Pincode डालें।"}), 400
    if payment not in ("cod", "upi", "card"):
        return jsonify({"error": "Invalid payment method."}), 400

    # merge duplicate lines, validate quantities
    wanted = {}
    for it in data.get("items") or []:
        try:
            pid, qty = int(it.get("id")), int(it.get("qty"))
        except (TypeError, ValueError):
            return jsonify({"error": "Invalid cart item."}), 400
        if qty < 1 or qty > MAX_QTY_PER_ITEM:
            return jsonify({"error": f"Quantity 1 से {MAX_QTY_PER_ITEM} के बीच होनी चाहिए।"}), 400
        wanted[pid] = wanted.get(pid, 0) + qty
    if not wanted:
        return jsonify({"error": "Cart खाली है।"}), 400

    conn = get_db()
    try:
        conn.execute("BEGIN IMMEDIATE")  # lock so two buyers can't take the same last stock
        lines, subtotal = [], 0.0
        for pid, qty in wanted.items():
            p = conn.execute("SELECT * FROM products WHERE id=? AND active=1", (pid,)).fetchone()
            if not p:
                conn.rollback()
                conn.close()
                return jsonify({"error": "कोई product अब उपलब्ध नहीं है। Cart refresh करें।"}), 400
            if p["stock"] < qty:
                conn.rollback()
                left = f"सिर्फ {p['stock']} बचे हैं" if p["stock"] > 0 else "stock खत्म है"
                return jsonify({"error": f"{p['name']}: {left}।", "stock_issue": True}), 409
            lines.append((p, qty))
            subtotal += p["price"] * qty

        delivery = 0 if subtotal >= FREE_DELIVERY_ABOVE else DELIVERY_FEE
        total = subtotal + delivery
        order_id = new_order_id()
        online = payment in ("upi", "card")
        status = "Pending Payment" if online else "Confirmed"
        pay_status = "Pending" if online else "COD"

        conn.execute(
            """INSERT INTO orders (order_id, user_id, name, phone, address, pincode, payment, items_json,
                                   subtotal, delivery_fee, total, status, payment_status)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (order_id, session["user_id"], name, phone, address, pincode, payment,
             json.dumps([{"id": p["id"], "name": p["name"], "qty": q, "price": p["price"]} for p, q in lines]),
             subtotal, delivery, total, status, pay_status),
        )
        for p, qty in lines:
            conn.execute("INSERT INTO order_items (order_id, product_id, name, price, qty) VALUES (?,?,?,?,?)",
                         (order_id, p["id"], p["name"], p["price"], qty))
            conn.execute("UPDATE products SET stock = stock - ? WHERE id=?", (qty, p["id"]))
        conn.commit()
    except sqlite3.Error as e:
        conn.rollback()
        current_app.logger.exception("order failed")
        return jsonify({"error": "Order save नहीं हो पाया। दोबारा कोशिश करें।"}), 500

    resp = {"success": True, "order_id": order_id, "subtotal": subtotal, "delivery": delivery,
            "total": total, "payment": payment, "status": status}

    if online:
        key_id, key_secret = razorpay_keys()
        if key_id and key_secret:
            try:
                rzp_id = create_razorpay_order(total, order_id)
            except (urllib.error.URLError, KeyError, ValueError):
                conn.execute("UPDATE orders SET status='Cancelled', payment_status='Failed' WHERE order_id=?", (order_id,))
                restore_stock(conn, order_id)
                conn.commit()
                conn.close()
                return jsonify({"error": "Payment शुरू नहीं हो पाया। COD चुनें या बाद में कोशिश करें।"}), 502
            conn.execute("UPDATE orders SET razorpay_order_id=? WHERE order_id=?", (rzp_id, order_id))
            conn.commit()
            resp.update({"requires_payment": True, "demo": False, "razorpay_key": key_id,
                         "razorpay_order_id": rzp_id, "amount_paise": int(round(total * 100))})
        else:
            resp.update({"requires_payment": True, "demo": True})
    conn.close()
    return jsonify(resp)


@shop_bp.route("/api/payment/verify", methods=["POST"])
@login_required_json
def api_payment_verify():
    data = request.get_json(silent=True) or {}
    order_id = data.get("order_id", "")
    conn = get_db()
    order = conn.execute("SELECT * FROM orders WHERE order_id=? AND user_id=?", (order_id, session["user_id"])).fetchone()
    if not order or order["status"] != "Pending Payment":
        conn.close()
        return jsonify({"error": "Order not found or already processed."}), 404

    key_id, key_secret = razorpay_keys()
    payment_id = ""
    if key_id and key_secret:
        payment_id = data.get("razorpay_payment_id", "")
        signature = data.get("razorpay_signature", "")
        expected = hmac.new(key_secret.encode(), f"{order['razorpay_order_id']}|{payment_id}".encode(),
                            hashlib.sha256).hexdigest()
        if not payment_id or not hmac.compare_digest(expected, signature):
            conn.close()
            return jsonify({"error": "Payment verification failed."}), 400
        pay_status = "Paid"
    else:  # demo mode (no Razorpay keys configured)
        if not data.get("demo"):
            conn.close()
            return jsonify({"error": "Payment gateway not configured."}), 400
        payment_id = "demo_" + secrets.token_hex(4)
        pay_status = "Paid (Demo)"

    conn.execute("UPDATE orders SET status='Confirmed', payment_status=?, razorpay_payment_id=? WHERE order_id=?",
                 (pay_status, payment_id, order_id))
    conn.commit()
    conn.close()
    return jsonify({"success": True, "order_id": order_id})


@shop_bp.route("/api/payment/cancel", methods=["POST"])
@login_required_json
def api_payment_cancel():
    """User closed the payment window: cancel the pending order and put stock back."""
    order_id = (request.get_json(silent=True) or {}).get("order_id", "")
    conn = get_db()
    order = conn.execute("SELECT status FROM orders WHERE order_id=? AND user_id=?", (order_id, session["user_id"])).fetchone()
    if order and order["status"] == "Pending Payment":
        conn.execute("UPDATE orders SET status='Cancelled', payment_status='Not paid' WHERE order_id=?", (order_id,))
        restore_stock(conn, order_id)
        conn.commit()
    conn.close()
    return jsonify({"success": True})


# ───────────────────────── My Orders ─────────────────────────
@shop_bp.route("/orders")
def my_orders():
    if "user_id" not in session:
        return redirect(url_for("login", next="/orders"))
    conn = get_db()
    orders = [dict(o) for o in conn.execute(
        "SELECT * FROM orders WHERE user_id=? ORDER BY id DESC", (session["user_id"],))]
    for o in orders:
        o["lines"] = [dict(i) for i in conn.execute("SELECT * FROM order_items WHERE order_id=?", (o["order_id"],))]
    conn.close()
    return render_template("orders.html", orders=orders, statuses=ORDER_STATUSES[:-1])


@shop_bp.route("/api/orders/<order_id>/cancel", methods=["POST"])
@login_required_json
def api_cancel_order(order_id):
    conn = get_db()
    order = conn.execute("SELECT status FROM orders WHERE order_id=? AND user_id=?", (order_id, session["user_id"])).fetchone()
    if not order:
        conn.close()
        return jsonify({"error": "Order not found."}), 404
    if order["status"] not in ("Confirmed", "Pending Payment"):
        conn.close()
        return jsonify({"error": "इस stage पर order cancel नहीं हो सकता।"}), 400
    conn.execute("UPDATE orders SET status='Cancelled' WHERE order_id=?", (order_id,))
    restore_stock(conn, order_id)
    conn.commit()
    conn.close()
    return jsonify({"success": True})


# ───────────────────────── wishlist ─────────────────────────
@shop_bp.route("/api/wishlist")
def api_wishlist():
    if "user_id" not in session:
        return jsonify({"ids": []})
    conn = get_db()
    ids = [r[0] for r in conn.execute("SELECT product_id FROM wishlist WHERE user_id=?", (session["user_id"],))]
    conn.close()
    return jsonify({"ids": ids})


@shop_bp.route("/api/wishlist/<int:pid>", methods=["POST"])
@login_required_json
def api_wishlist_toggle(pid):
    conn = get_db()
    if not conn.execute("SELECT 1 FROM products WHERE id=? AND active=1", (pid,)).fetchone():
        conn.close()
        return jsonify({"error": "Product not found"}), 404
    exists = conn.execute("SELECT 1 FROM wishlist WHERE user_id=? AND product_id=?", (session["user_id"], pid)).fetchone()
    if exists:
        conn.execute("DELETE FROM wishlist WHERE user_id=? AND product_id=?", (session["user_id"], pid))
    else:
        conn.execute("INSERT INTO wishlist (user_id, product_id) VALUES (?,?)", (session["user_id"], pid))
    conn.commit()
    conn.close()
    return jsonify({"wishlisted": not exists})


# ───────────────────────── admin: products ─────────────────────────
@shop_bp.route("/admin/products")
@admin_required
def admin_products_page():
    return render_template("admin_products.html", categories=sorted(CATEGORIES))


@shop_bp.route("/admin/api/products", methods=["GET"])
@admin_required
def admin_api_products():
    conn = get_db()
    rows = conn.execute(f"{PRODUCT_SELECT} ORDER BY p.id DESC").fetchall()
    conn.close()
    return jsonify({"products": [product_dict(r) for r in rows]})


def _read_product_form():
    f = request.form
    try:
        price, mrp = float(f.get("price", "")), float(f.get("mrp") or f.get("price", ""))
        stock = int(f.get("stock", "0"))
    except ValueError:
        return None, "Price, MRP और Stock सही number होने चाहिए।"
    name, category = f.get("name", "").strip(), f.get("category", "").strip()
    if not name:
        return None, "Product का नाम ज़रूरी है।"
    if category not in CATEGORIES:
        return None, "Invalid category."
    if price <= 0 or mrp < price or stock < 0:
        return None, "Price > 0, MRP ≥ Price और Stock ≥ 0 होना चाहिए।"
    return {
        "name": name, "hindi": f.get("hindi", "").strip(), "icon": f.get("icon", "").strip() or "🌿",
        "category": category, "price": price, "mrp": mrp, "unit": f.get("unit", "").strip(),
        "description": f.get("description", "").strip(), "badge": f.get("badge", "").strip() or None,
        "stock": stock, "diseases": [d.strip() for d in f.get("diseases", "").split(",") if d.strip()],
    }, None


def _save_product_image():
    file = request.files.get("image")
    if not file or not file.filename:
        return None
    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in IMAGE_EXT:
        return "invalid"
    folder = os.path.join(current_app.static_folder, "product_images")
    os.makedirs(folder, exist_ok=True)
    fname = f"{datetime.datetime.now():%Y%m%d%H%M%S}_{secure_filename(file.filename)}"
    file.save(os.path.join(folder, fname))
    return fname


def _set_disease_links(conn, pid, diseases):
    conn.execute("DELETE FROM disease_products WHERE product_id=?", (pid,))
    for d in diseases:
        conn.execute("INSERT OR IGNORE INTO disease_products (disease_key, disease_name, product_id) VALUES (?,?,?)",
                     (norm_key(d), d, pid))


@shop_bp.route("/admin/api/products", methods=["POST"])
@admin_required
def admin_create_product():
    d, err = _read_product_form()
    if err:
        return jsonify({"error": err}), 400
    img = _save_product_image()
    if img == "invalid":
        return jsonify({"error": "Image png/jpg/webp होनी चाहिए।"}), 400
    conn = get_db()
    cur = conn.execute(
        """INSERT INTO products (name, hindi, icon, image, category, price, mrp, unit, description, badge, stock)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (d["name"], d["hindi"], d["icon"], img, d["category"], d["price"], d["mrp"], d["unit"],
         d["description"], d["badge"], d["stock"]))
    _set_disease_links(conn, cur.lastrowid, d["diseases"])
    conn.commit()
    conn.close()
    return jsonify({"success": True, "id": cur.lastrowid})


@shop_bp.route("/admin/api/products/<int:pid>", methods=["POST", "PUT"])
@admin_required
def admin_update_product(pid):
    d, err = _read_product_form()
    if err:
        return jsonify({"error": err}), 400
    img = _save_product_image()
    if img == "invalid":
        return jsonify({"error": "Image png/jpg/webp होनी चाहिए।"}), 400
    conn = get_db()
    if not conn.execute("SELECT 1 FROM products WHERE id=?", (pid,)).fetchone():
        conn.close()
        return jsonify({"error": "Product not found"}), 404
    conn.execute(
        """UPDATE products SET name=?, hindi=?, icon=?, category=?, price=?, mrp=?, unit=?, description=?,
           badge=?, stock=?, image=COALESCE(?, image) WHERE id=?""",
        (d["name"], d["hindi"], d["icon"], d["category"], d["price"], d["mrp"], d["unit"], d["description"],
         d["badge"], d["stock"], img, pid))
    _set_disease_links(conn, pid, d["diseases"])
    conn.commit()
    conn.close()
    return jsonify({"success": True})


@shop_bp.route("/admin/api/products/<int:pid>/toggle", methods=["POST"])
@admin_required
def admin_toggle_product(pid):
    """Hide/show a product (not deleted, so old orders keep working)."""
    conn = get_db()
    conn.execute("UPDATE products SET active = 1 - active WHERE id=?", (pid,))
    conn.commit()
    row = conn.execute("SELECT active FROM products WHERE id=?", (pid,)).fetchone()
    conn.close()
    if not row:
        return jsonify({"error": "Product not found"}), 404
    return jsonify({"success": True, "active": row["active"]})


# ───────────────────────── admin: orders ─────────────────────────
@shop_bp.route("/admin/orders")
@admin_required
def admin_orders_page():
    conn = get_db()
    orders = [dict(o) for o in conn.execute(
        """SELECT o.*, u.username FROM orders o LEFT JOIN users u ON u.id=o.user_id ORDER BY o.id DESC LIMIT 200""")]
    for o in orders:
        o["lines"] = [dict(i) for i in conn.execute("SELECT * FROM order_items WHERE order_id=?", (o["order_id"],))]
    conn.close()
    return render_template("admin_orders.html", orders=orders, statuses=ORDER_STATUSES)


@shop_bp.route("/admin/api/orders/<order_id>/status", methods=["POST"])
@admin_required
def admin_order_status(order_id):
    new = (request.get_json(silent=True) or {}).get("status")
    if new not in ORDER_STATUSES:
        return jsonify({"error": "Invalid status"}), 400
    conn = get_db()
    order = conn.execute("SELECT status FROM orders WHERE order_id=?", (order_id,)).fetchone()
    if not order:
        conn.close()
        return jsonify({"error": "Order not found"}), 404
    if order["status"] == "Cancelled" and new != "Cancelled":
        conn.close()
        return jsonify({"error": "Cancelled order को दोबारा active नहीं कर सकते।"}), 400
    if new == "Cancelled" and order["status"] != "Cancelled":
        restore_stock(conn, order_id)
    conn.execute("UPDATE orders SET status=? WHERE order_id=?", (new, order_id))
    conn.commit()
    conn.close()
    return jsonify({"success": True})
