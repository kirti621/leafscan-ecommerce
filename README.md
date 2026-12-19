# 🌿 LeafScan AI — Plant Disease Detection

A full-stack Flask web app that uses your trained VGG-16 model to detect plant diseases from leaf photos in real-time.



## Screenshots

### 1. Home Page
![Home Page](./home%20ss.png)

### 2. Disease Detection Page
![Detection Page](./detect%20ss.png)

### 5. Kisan AI Chatbot
![Kisan AI Chatbot](./Screenshot%202026-12-19%20220507.png)

### 3. Dashboard
![Dashboard](./dashboard%20ss.png)

### 4. Shop Page
![Shop Page](./shop%20ss.png)



## 📁 Project Structure

```
leafscan_project/
│
├── app.py                    ← Flask backend (this file)
├── plant_disease_model.h5    ← Your trained Keras model (copy here)
├── class_indices.json        ← Class label mapping (copy here)
├── disease_info.json         ← Disease descriptions/treatments (copy here)
├── database.db               ← Auto-created SQLite database
├── requirements.txt          ← Python dependencies
│
├── templates/
│   ├── base.html             ← Shared nav/footer layout
│   ├── home.html             ← Landing page
│   ├── upload.html           ← Main detector page ⭐
│   ├── login.html
│   ├── signup.html
│   ├── dashboard.html
│   ├── history.html
│   ├── feedback.html
│   └── admin.html
│
└── static/
    └── uploads/              ← Uploaded images stored here (auto-created)
```

---

## ⚙️ Setup Instructions

### 1. Copy your model files into the project root:
```
plant_disease_model.h5
class_indices.json
disease_info.json
```

### 2. Install dependencies:
```bash
pip install -r requirements.txt
```

### 3. Run the app:
```bash
python app.py
```

### 4. Open in browser:
```
http://localhost:5000
```

---

## 🔑 Key Routes

| Route | Description |
|-------|-------------|
| `/` | Home / landing page |
| `/upload` | **Main disease detector** — upload photo here |
| `/login` | User login |
| `/signup` | Create account |
| `/dashboard` | User's personal dashboard |
| `/history` | Scan history (logged-in users) |
| `/feedback` | Submit feedback |
| `/admin` | Admin panel (see all scans + feedbacks) |

---

## 🧠 How It Works

1. User uploads a leaf image on `/upload`
2. Flask saves it to `static/uploads/`
3. The image is preprocessed to 224×224 (VGG-16 input size)
4. `model.predict()` returns confidence scores for all 4 classes
5. The top class + confidence is returned as JSON
6. Frontend JavaScript renders the result card dynamically
7. If user is logged in, the prediction is saved to `database.db`

---

## 📝 Adding More Diseases

To expand beyond 4 Apple diseases:
1. Retrain your model with more classes on Google Colab
2. Update `class_indices.json` with new class names
3. Add entries to `disease_info.json` for descriptions/treatments
4. Replace `plant_disease_model.h5` with the new model

---

## 🔒 Security Notes

- Passwords are hashed with `werkzeug.security` (bcrypt)
- File uploads are sanitized with `secure_filename`
- Only image files (jpg, png, webp, bmp) are accepted
- Secret key should be changed for production

---

## 🚀 Deploy to Production

For production deployment:
```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

Or use Render, Railway, or any Python hosting platform.

---

## 🛒 E-commerce Upgrade (Kisan Shop)

LeafScan is now an **AI-powered agri e-commerce platform**: the disease detected from a leaf photo drives which products the shop recommends.

### What's new
| Area | Details |
|------|---------|
| **Database** | New tables `products`, `disease_products`, `order_items`, `wishlist`; `orders` now has `user_id`, `subtotal`, `delivery_fee`, `payment_status`, Razorpay ids; `users.is_admin`. Old databases are upgraded automatically on start. |
| **Products** | 36 products seeded from `products_seed.json`, served by `/api/products` (no more hardcoded JS list). |
| **AI → Shop** | After a scan, `/upload` returns `recommended_products`. Healthy plants get preventive-care products. Mapping lives in `db.py → DISEASE_PRODUCTS` and is editable from the admin panel. |
| **Secure checkout** | Login required. Server recalculates prices, delivery and total, validates phone/pincode, and blocks overselling with a locked stock check. The browser's price/total is never trusted. |
| **Payments** | COD works out of the box. UPI/Card use **Razorpay** (signature verified server-side). Without keys the shop runs a clearly-labelled **demo payment**. Closing the payment window restores stock. |
| **My Orders** | `/orders` with status tracker and cancel (restores stock). |
| **Wishlist** | ❤️ Saved filter in the shop. |
| **Admin** | `/admin` is now protected (admin only) and shows orders/revenue/low-stock. `/admin/products` = add/edit/hide products, images, linked diseases. `/admin/orders` = update status. |

### New / changed files
```
db.py                 ← all tables, migrations, seeding
shop_routes.py        ← shop, checkout, payments, wishlist, admin APIs (Flask Blueprint)
products_seed.json    ← initial catalogue
templates/orders.html, admin_products.html, admin_orders.html, error.html
```

### Configuration (environment variables)
```bash
SECRET_KEY=replace-with-a-long-random-secret
ADMIN_USERNAME=your-admin-username       # creates/updates the admin account
ADMIN_PASSWORD=replace-with-a-strong-password
RAZORPAY_KEY_ID=rzp_test_your_key_id     # optional: free test keys from razorpay.com
RAZORPAY_KEY_SECRET=your_razorpay_test_secret
FLASK_DEBUG=0                            # turn off debug outside development
```
If `ADMIN_*` are not set, no admin account is bootstrapped. Set both variables before the first start to initialize an admin account.

### Model note
`class_indices.json` currently has only 4 Apple classes. For the major project, retrain on more PlantVillage classes (38 available). The shop mapping already covers those class names, so recommendations work as soon as the new model is dropped in.

The model file is stored with Git LFS because it exceeds GitHub's regular file-size limit. Install Git LFS before cloning or pulling the repository.
