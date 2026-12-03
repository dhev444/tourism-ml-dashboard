import os
import secrets
from datetime import date, datetime, timedelta
from functools import wraps

from flask import Flask, abort, flash, jsonify, redirect, render_template, request, url_for
from flask_login import (
    LoginManager,
    UserMixin,
    current_user,
    login_required,
    login_user,
    logout_user,
)
from flask_sqlalchemy import SQLAlchemy
from flask_wtf.csrf import CSRFProtect
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from werkzeug.security import check_password_hash, generate_password_hash

from support_model import support_dataset_summary

db = SQLAlchemy()
login_manager = LoginManager()
csrf = CSRFProtect()


class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(20), nullable=False, default="tourist")
    interests = db.Column(db.String(300), default="")

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)


class Tour(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(140), nullable=False)
    destination = db.Column(db.String(100), nullable=False)
    category = db.Column(db.String(60), nullable=False)
    description = db.Column(db.Text, nullable=False)
    duration_days = db.Column(db.Integer, nullable=False, default=1)
    base_price = db.Column(db.Float, nullable=False)
    capacity = db.Column(db.Integer, nullable=False, default=12)
    image_url = db.Column(db.String(500), default="")
    bookings = db.relationship("Booking", backref="tour", lazy=True)


class Booking(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    tour_id = db.Column(db.Integer, db.ForeignKey("tour.id"), nullable=False)
    travel_date = db.Column(db.Date, nullable=False)
    travelers = db.Column(db.Integer, nullable=False, default=1)
    total_price = db.Column(db.Float, nullable=False)
    status = db.Column(db.String(20), nullable=False, default="confirmed")
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)


class Review(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    tour_id = db.Column(db.Integer, db.ForeignKey("tour.id"), nullable=False)
    rating = db.Column(db.Integer, nullable=False)
    text = db.Column(db.Text, nullable=False)
    sentiment = db.Column(db.String(20), nullable=False, default="neutral")
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
    author = db.relationship("User")
    tour = db.relationship("Tour")


class ItineraryItem(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    title = db.Column(db.String(140), nullable=False)
    item_date = db.Column(db.Date, nullable=False)
    notes = db.Column(db.String(500), default="")


def current_price(tour):
    """Illustrative pricing heuristic; not trained on competitor or live market data."""
    active = Booking.query.filter_by(tour_id=tour.id, status="confirmed").all()
    travelers = sum(item.travelers for item in active)
    occupancy = min(travelers / max(tour.capacity, 1), 1)
    multiplier = min(1.35, 1 + occupancy * 0.3)
    return round(tour.base_price * multiplier, 2)


def review_sentiment(text):
    positive = {"amazing", "excellent", "great", "loved", "wonderful", "helpful", "beautiful"}
    negative = {"awful", "bad", "boring", "disappointing", "poor", "terrible", "waste"}
    words = {word.strip(".,!?;:").lower() for word in text.split()}
    score = len(words & positive) - len(words & negative)
    return "positive" if score > 0 else "negative" if score < 0 else "neutral"


def recommend_tours(user, limit=3):
    tours = Tour.query.order_by(Tour.id).all()
    if not tours:
        return []
    bookings = Booking.query.filter_by(user_id=user.id, status="confirmed").all()
    booked_ids = {booking.tour_id for booking in bookings}
    preference_text = " ".join(
        [user.interests or ""]
        + [booking.tour.category + " " + booking.tour.destination for booking in bookings]
    )
    documents = [
        " ".join((tour.title, tour.destination, tour.category, tour.description))
        for tour in tours
    ]
    matrix = TfidfVectorizer(stop_words="english").fit_transform(
        [preference_text or "travel"] + documents
    )
    scores = cosine_similarity(matrix[0:1], matrix[1:]).ravel()
    ranked = sorted(
        ((score, tour) for score, tour in zip(scores, tours) if tour.id not in booked_ids),
        key=lambda pair: pair[0],
        reverse=True,
    )
    return [tour for _, tour in ranked[:limit]]


def role_required(*roles):
    def decorator(view):
        @wraps(view)
        @login_required
        def wrapped(*args, **kwargs):
            if current_user.role not in roles:
                abort(403)
            return view(*args, **kwargs)

        return wrapped

    return decorator


@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))


def create_app(test_config=None):
    app = Flask(__name__, instance_relative_config=True)
    app.config.from_mapping(
        SECRET_KEY=os.environ.get("SECRET_KEY") or secrets.token_hex(32),
        SQLALCHEMY_DATABASE_URI=os.environ.get(
            "DATABASE_URL", "sqlite:///" + os.path.join(app.instance_path, "tourism.db")
        ),
        SQLALCHEMY_TRACK_MODIFICATIONS=False,
    )
    if test_config:
        app.config.update(test_config)
    os.makedirs(app.instance_path, exist_ok=True)
    db.init_app(app)
    login_manager.init_app(app)
    login_manager.login_view = "login"
    csrf.init_app(app)

    @app.get("/")
    def index():
        query = request.args.get("q", "").strip()
        category = request.args.get("category", "").strip()
        tours_query = Tour.query
        if query:
            pattern = "%" + query + "%"
            tours_query = tours_query.filter(
                db.or_(Tour.title.ilike(pattern), Tour.destination.ilike(pattern))
            )
        if category:
            tours_query = tours_query.filter_by(category=category)
        tours = tours_query.order_by(Tour.id).all()
        suggestions = recommend_tours(current_user) if current_user.is_authenticated else []
        return render_template(
            "index.html",
            tours=tours,
            suggestions=suggestions,
            categories=[row[0] for row in db.session.query(Tour.category).distinct().all()],
            prices={tour.id: current_price(tour) for tour in tours + suggestions},
            today=date.today().isoformat(),
        )

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if request.method == "POST":
            name = request.form.get("name", "").strip()
            email = request.form.get("email", "").strip().lower()
            password = request.form.get("password", "")
            role = request.form.get("role", "tourist")
            if not name or not email or len(password) < 8:
                flash("Enter your name and email, and use a password with at least 8 characters.", "error")
            elif role not in ("tourist", "operator"):
                flash("Choose a valid account type.", "error")
            elif User.query.filter_by(email=email).first():
                flash("An account with that email already exists.", "error")
            else:
                user = User(name=name, email=email, role=role)
                user.set_password(password)
                db.session.add(user)
                db.session.commit()
                login_user(user)
                return redirect(url_for("index"))
        return render_template("auth.html", mode="register")

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            email = request.form.get("email", "").strip().lower()
            user = User.query.filter_by(email=email).first()
            if user and user.check_password(request.form.get("password", "")):
                login_user(user)
                return redirect(url_for("index"))
            flash("Email or password is incorrect.", "error")
        return render_template("auth.html", mode="login")

    @app.post("/logout")
    @login_required
    def logout():
        logout_user()
        return redirect(url_for("index"))

    @app.post("/book/<int:tour_id>")
    @role_required("tourist")
    def book_tour(tour_id):
        tour = db.get_or_404(Tour, tour_id)
        try:
            travel_date = date.fromisoformat(request.form.get("travel_date", ""))
            travelers = int(request.form.get("travelers", "1"))
        except (ValueError, TypeError):
            flash("Select a valid travel date and number of travelers.", "error")
            return redirect(url_for("index"))
        if travel_date < date.today() or not 1 <= travelers <= 20:
            flash("Travel date must be today or later; travelers must be between 1 and 20.", "error")
        else:
            occupied = sum(
                booking.travelers
                for booking in Booking.query.filter_by(tour_id=tour.id, travel_date=travel_date, status="confirmed")
            )
            if occupied + travelers > tour.capacity:
                flash("Not enough spaces remain for that date.", "error")
            else:
                db.session.add(
                    Booking(
                        user_id=current_user.id,
                        tour_id=tour.id,
                        travel_date=travel_date,
                        travelers=travelers,
                        total_price=current_price(tour) * travelers,
                    )
                )
                db.session.commit()
                flash("Booking confirmed in demo mode. No payment was collected.", "success")
        return redirect(url_for("index"))

    @app.get("/my-bookings")
    @role_required("tourist")
    def my_bookings():
        bookings = Booking.query.filter_by(user_id=current_user.id).order_by(Booking.created_at.desc()).all()
        return render_template("bookings.html", bookings=bookings)

    @app.post("/review/<int:tour_id>")
    @role_required("tourist")
    def add_review(tour_id):
        tour = db.get_or_404(Tour, tour_id)
        try:
            rating = int(request.form.get("rating", "0"))
        except ValueError:
            rating = 0
        text = request.form.get("text", "").strip()
        booked = Booking.query.filter_by(user_id=current_user.id, tour_id=tour.id).first()
        if not booked:
            flash("You need a booking for this tour to leave a review.", "error")
        elif not 1 <= rating <= 5 or not text:
            flash("Provide a review and a rating from 1 to 5.", "error")
        else:
            db.session.add(
                Review(
                    user_id=current_user.id,
                    tour_id=tour.id,
                    rating=rating,
                    text=text,
                    sentiment=review_sentiment(text),
                )
            )
            db.session.commit()
            flash("Thanks for sharing your feedback.", "success")
        return redirect(url_for("index"))

    @app.route("/itinerary", methods=["GET", "POST"])
    @role_required("tourist")
    def itinerary():
        if request.method == "POST":
            title = request.form.get("title", "").strip()
            try:
                item_date = date.fromisoformat(request.form.get("item_date", ""))
            except ValueError:
                item_date = None
            if not title or not item_date:
                flash("Enter an activity and a valid date.", "error")
            else:
                db.session.add(
                    ItineraryItem(
                        user_id=current_user.id,
                        title=title,
                        item_date=item_date,
                        notes=request.form.get("notes", "").strip(),
                    )
                )
                db.session.commit()
                return redirect(url_for("itinerary"))
        items = ItineraryItem.query.filter_by(user_id=current_user.id).order_by(ItineraryItem.item_date).all()
        return render_template("itinerary.html", items=items, today=date.today().isoformat())

    @app.post("/itinerary/<int:item_id>/delete")
    @role_required("tourist")
    def delete_itinerary_item(item_id):
        item = db.get_or_404(ItineraryItem, item_id)
        if item.user_id != current_user.id:
            abort(403)
        db.session.delete(item)
        db.session.commit()
        return redirect(url_for("itinerary"))

    @app.route("/operator/tours", methods=["GET", "POST"])
    @role_required("operator", "admin")
    def manage_tours():
        if request.method == "POST":
            title = request.form.get("title", "").strip()
            destination = request.form.get("destination", "").strip()
            category = request.form.get("category", "").strip()
            description = request.form.get("description", "").strip()
            try:
                price = float(request.form.get("base_price", "0"))
                duration = int(request.form.get("duration_days", "0"))
                capacity = int(request.form.get("capacity", "0"))
            except ValueError:
                price, duration, capacity = 0, 0, 0
            if not all((title, destination, category, description)) or min(price, duration, capacity) <= 0:
                flash("Complete all fields with positive price, duration, and capacity.", "error")
            else:
                db.session.add(
                    Tour(
                        title=title,
                        destination=destination,
                        category=category,
                        description=description,
                        base_price=price,
                        duration_days=duration,
                        capacity=capacity,
                    )
                )
                db.session.commit()
                return redirect(url_for("manage_tours"))
        tours = Tour.query.order_by(Tour.id.desc()).all()
        return render_template("operator.html", tours=tours)

    @app.post("/operator/tours/<int:tour_id>/delete")
    @role_required("operator", "admin")
    def delete_tour(tour_id):
        tour = db.get_or_404(Tour, tour_id)
        if Booking.query.filter_by(tour_id=tour.id).first():
            flash("Tours with booking history cannot be deleted.", "error")
        else:
            db.session.delete(tour)
            db.session.commit()
        return redirect(url_for("manage_tours"))

    @app.get("/admin")
    @role_required("admin")
    def admin_dashboard():
        bookings = Booking.query.filter_by(status="confirmed").all()
        popular = (
            db.session.query(Tour.destination, db.func.count(Booking.id).label("count"))
            .join(Booking, Booking.tour_id == Tour.id)
            .group_by(Tour.destination)
            .order_by(db.desc("count"))
            .limit(5)
            .all()
        )
        return render_template(
            "admin.html",
            users=User.query.count(),
            tours=Tour.query.count(),
            bookings=len(bookings),
            revenue=round(sum(booking.total_price for booking in bookings), 2),
            popular=popular,
            reviews=Review.query.order_by(Review.created_at.desc()).limit(8).all(),
            support_summary=support_dataset_summary(),
        )

    @app.get("/api/chat")
    def chat():
        message = request.args.get("message", "").strip()
        if not message:
            return jsonify({"error": "Enter a message to classify."}), 400
        normalized = message.lower()
        if any(word in normalized for word in ("book", "reservation", "reserve")):
            answer = "Explore available tours, sign in as a tourist, then select a travel date and traveler count."
        elif any(word in normalized for word in ("cancel", "refund", "payment", "billing")):
            answer = "This demo does not process payments, refunds, or cancellations. Contact your tour operator."
        elif any(word in normalized for word in ("recommend", "suggest")):
            answer = "Sign in and add interests to your profile to see personalized tour recommendations."
        elif any(word in normalized for word in ("itinerary", "plan", "schedule")):
            answer = "Sign in as a tourist and open My itinerary to add and organize your travel plans."
        else:
            answer = "I can help with finding tours, booking steps, recommendations, itineraries, or payment questions."
        return jsonify({"answer": answer})

    @app.get("/api/forecast")
    @role_required("admin", "operator")
    def demand_forecast():
        from sklearn.ensemble import RandomForestRegressor
        import numpy as np

        records = (
            db.session.query(db.func.date(Booking.created_at), db.func.count(Booking.id))
            .filter(Booking.status == "confirmed")
            .group_by(db.func.date(Booking.created_at))
            .order_by(db.func.date(Booking.created_at))
            .all()
        )
        counts = {str(day): count for day, count in records}
        history = []
        start = date.today() - timedelta(days=13)
        for offset in range(14):
            day = start + timedelta(days=offset)
            history.append(counts.get(day.isoformat(), 0))
        x_train = np.arange(14).reshape(-1, 1)
        model = RandomForestRegressor(n_estimators=50, random_state=7)
        model.fit(x_train, history)
        prediction = max(0, round(float(model.predict(np.array([[14]]))[0])))
        return jsonify({"predicted_bookings_next_day": prediction, "history": history})

    demo_admin_password = os.environ.get("DEMO_ADMIN_PASSWORD")
    with app.app_context():
        db.create_all()
        if Tour.query.count() == 0:
            db.session.add_all(
                [
                    Tour(
                        title="Old City & Street Food Walk",
                        destination="Jaipur",
                        category="Culture",
                        description="Explore historic architecture, colorful bazaars, and local Rajasthani food.",
                        duration_days=1,
                        base_price=45,
                        capacity=16,
                    ),
                    Tour(
                        title="Himalayan Valley Escape",
                        destination="Manali",
                        category="Adventure",
                        description="Scenic mountain trails, fresh air, river views, and guided outdoor adventure.",
                        duration_days=3,
                        base_price=180,
                        capacity=12,
                    ),
                    Tour(
                        title="Backwaters Houseboat Stay",
                        destination="Alappuzha",
                        category="Nature",
                        description="Relax on Kerala backwaters with village visits and traditional meals.",
                        duration_days=2,
                        base_price=135,
                        capacity=10,
                    ),
                    Tour(
                        title="Sunrise at the Taj Mahal",
                        destination="Agra",
                        category="Culture",
                        description="A guided sunrise visit to the Taj Mahal with Mughal history and local breakfast.",
                        duration_days=1,
                        base_price=60,
                        capacity=18,
                    ),
                ]
            )
            db.session.commit()
        if demo_admin_password and not User.query.filter_by(email="admin@example.com").first():
            admin = User(name="Demo Admin", email="admin@example.com", role="admin")
            admin.set_password(demo_admin_password)
            db.session.add(admin)
            db.session.commit()

    return app



app = create_app()

if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")


