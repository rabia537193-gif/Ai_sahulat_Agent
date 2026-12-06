"""
database.py — SQLite Persistence & Seeding Layer for Sahulat Multi-Agent Concierge.

Initializes `sahulat.db` automatically from `./Sahulat_Data_Pack/clean/` on first run
and provides clean, parameterized CRUD helpers for agents, tools, and the Streamlit UI.
"""

from __future__ import annotations

import csv
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Sahulat_Data_Pack" / "clean"
DEFAULT_DB_PATH = BASE_DIR / "sahulat.db"
DEFAULT_WALLET_BALANCE_PKR = 25000.0


@contextmanager
def get_connection(db_path: Path | str = DEFAULT_DB_PATH) -> Generator[sqlite3.Connection, None, None]:
    """Yield a SQLite connection with Row factory and foreign keys enabled."""
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _create_tables(conn: sqlite3.Connection) -> None:
    """Create core dataset tables and persistent application state tables."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS customers (
            customer_id TEXT PRIMARY KEY,
            full_name TEXT NOT NULL,
            gender TEXT,
            email TEXT,
            phone TEXT,
            area TEXT,
            city TEXT,
            signup_date TEXT,
            preferred_language TEXT,
            wallet_balance_pkr REAL NOT NULL DEFAULT 25000.0
        );

        CREATE TABLE IF NOT EXISTS services (
            service_id TEXT PRIMARY KEY,
            category TEXT NOT NULL,
            service_name TEXT NOT NULL,
            min_price_pkr REAL NOT NULL,
            max_price_pkr REAL NOT NULL
        );

        CREATE TABLE IF NOT EXISTS providers (
            provider_id TEXT PRIMARY KEY,
            provider_name TEXT NOT NULL,
            service_id TEXT NOT NULL,
            category TEXT NOT NULL,
            areas_served TEXT NOT NULL,
            rating_avg REAL NOT NULL,
            years_experience INTEGER NOT NULL,
            verified INTEGER NOT NULL DEFAULT 0,
            joined_date TEXT,
            FOREIGN KEY (service_id) REFERENCES services(service_id)
        );

        CREATE TABLE IF NOT EXISTS provider_availability (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            provider_id TEXT NOT NULL,
            date TEXT NOT NULL,
            slot TEXT NOT NULL,
            is_booked INTEGER NOT NULL DEFAULT 0,
            UNIQUE(provider_id, date, slot),
            FOREIGN KEY (provider_id) REFERENCES providers(provider_id)
        );

        CREATE TABLE IF NOT EXISTS bookings (
            booking_id TEXT PRIMARY KEY,
            customer_id TEXT NOT NULL,
            provider_id TEXT NOT NULL,
            service_id TEXT NOT NULL,
            area TEXT,
            booked_at TEXT NOT NULL,
            scheduled_for TEXT NOT NULL,
            slot TEXT,
            status TEXT NOT NULL,
            quoted_price_pkr REAL NOT NULL,
            channel TEXT NOT NULL,
            FOREIGN KEY (customer_id) REFERENCES customers(customer_id),
            FOREIGN KEY (provider_id) REFERENCES providers(provider_id),
            FOREIGN KEY (service_id) REFERENCES services(service_id)
        );

        CREATE TABLE IF NOT EXISTS payments (
            payment_id TEXT PRIMARY KEY,
            booking_id TEXT NOT NULL,
            method TEXT NOT NULL,
            amount_pkr REAL NOT NULL,
            paid_at TEXT NOT NULL,
            is_flagged_fraud INTEGER NOT NULL DEFAULT 0,
            FOREIGN KEY (booking_id) REFERENCES bookings(booking_id)
        );

        CREATE TABLE IF NOT EXISTS reviews (
            review_id TEXT PRIMARY KEY,
            booking_id TEXT NOT NULL,
            rating INTEGER NOT NULL,
            comment TEXT,
            reviewed_at TEXT,
            FOREIGN KEY (booking_id) REFERENCES bookings(booking_id)
        );

        CREATE TABLE IF NOT EXISTS wallet_transactions (
            tx_id TEXT PRIMARY KEY,
            customer_id TEXT NOT NULL,
            booking_id TEXT,
            amount_pkr REAL NOT NULL,
            tx_type TEXT NOT NULL,
            description TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
        );

        CREATE TABLE IF NOT EXISTS chat_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            customer_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            agent_name TEXT,
            handoff_badge TEXT,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS trace_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            customer_id TEXT,
            agent_name TEXT NOT NULL,
            step_type TEXT NOT NULL,
            tool_name TEXT,
            details_masked TEXT NOT NULL,
            latency_ms REAL NOT NULL DEFAULT 0.0,
            tokens_est INTEGER NOT NULL DEFAULT 0,
            cost_usd_est REAL NOT NULL DEFAULT 0.0,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS escalations (
            escalation_id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            customer_id TEXT NOT NULL,
            reason TEXT NOT NULL,
            severity TEXT NOT NULL,
            summary_masked TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'OPEN_HUMAN_REVIEW',
            created_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_providers_category ON providers(category);
        CREATE INDEX IF NOT EXISTS idx_avail_provider_date ON provider_availability(provider_id, date, is_booked);
        CREATE INDEX IF NOT EXISTS idx_bookings_customer ON bookings(customer_id);
        CREATE INDEX IF NOT EXISTS idx_payments_booking ON payments(booking_id);
        CREATE INDEX IF NOT EXISTS idx_traces_session ON trace_logs(session_id);
        """
    )


def _read_csv_rows(csv_path: Path) -> List[Dict[str, str]]:
    """Read all rows from a UTF-8 CSV file as dictionaries."""
    with open(csv_path, mode="r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _seed_from_clean_data(conn: sqlite3.Connection, data_dir: Path) -> None:
    """Seed SQLite tables from `./Sahulat_Data_Pack/clean/` CSVs and JSON."""
    # 1. Services
    services_rows = _read_csv_rows(data_dir / "services.csv")
    conn.executemany(
        """
        INSERT INTO services (service_id, category, service_name, min_price_pkr, max_price_pkr)
        VALUES (?, ?, ?, ?, ?)
        """,
        [
            (
                r["service_id"],
                r["category"],
                r["service_name"],
                float(r["min_price_pkr"]),
                float(r["max_price_pkr"]),
            )
            for r in services_rows
        ],
    )

    # 2. Customers
    customers_rows = _read_csv_rows(data_dir / "customers.csv")
    conn.executemany(
        """
        INSERT INTO customers (
            customer_id, full_name, gender, email, phone, area, city,
            signup_date, preferred_language, wallet_balance_pkr
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                r["customer_id"],
                r["full_name"],
                r["gender"],
                r["email"],
                r["phone"],
                r["area"],
                r["city"],
                r["signup_date"],
                r["preferred_language"],
                DEFAULT_WALLET_BALANCE_PKR,
            )
            for r in customers_rows
        ],
    )

    # 3. Providers (prefer providers.json if available, otherwise providers.csv)
    providers_json_path = data_dir / "providers.json"
    if providers_json_path.exists():
        with open(providers_json_path, mode="r", encoding="utf-8") as f:
            providers_rows = json.load(f)
    else:
        providers_rows = _read_csv_rows(data_dir / "providers.csv")

    conn.executemany(
        """
        INSERT INTO providers (
            provider_id, provider_name, service_id, category, areas_served,
            rating_avg, years_experience, verified, joined_date
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                r["provider_id"],
                r["provider_name"],
                r["service_id"],
                r["category"],
                r["areas_served"],
                float(r["rating_avg"]),
                int(r["years_experience"]),
                1 if str(r["verified"]).lower() in ("true", "1", "yes") else 0,
                r["joined_date"],
            )
            for r in providers_rows
        ],
    )

    # 4. Provider Availability
    avail_rows = _read_csv_rows(data_dir / "provider_availability.csv")
    conn.executemany(
        """
        INSERT OR IGNORE INTO provider_availability (provider_id, date, slot, is_booked)
        VALUES (?, ?, ?, 0)
        """,
        [(r["provider_id"], r["date"], r["slot"]) for r in avail_rows],
    )

    # 5. Bookings
    bookings_rows = _read_csv_rows(data_dir / "bookings.csv")
    conn.executemany(
        """
        INSERT INTO bookings (
            booking_id, customer_id, provider_id, service_id, area,
            booked_at, scheduled_for, slot, status, quoted_price_pkr, channel
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                r["booking_id"],
                r["customer_id"],
                r["provider_id"],
                r["service_id"],
                r["area"],
                r["booked_at"],
                r["scheduled_for"],
                None,
                r["status"],
                float(r["quoted_price_pkr"]),
                r["channel"],
            )
            for r in bookings_rows
        ],
    )

    # 6. Payments
    payments_rows = _read_csv_rows(data_dir / "payments.csv")
    conn.executemany(
        """
        INSERT INTO payments (payment_id, booking_id, method, amount_pkr, paid_at, is_flagged_fraud)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        [
            (
                r["payment_id"],
                r["booking_id"],
                r["method"],
                float(r["amount_pkr"]),
                r["paid_at"],
                int(r["is_flagged_fraud"]),
            )
            for r in payments_rows
        ],
    )

    # 7. Reviews
    reviews_rows = _read_csv_rows(data_dir / "reviews.csv")
    conn.executemany(
        """
        INSERT INTO reviews (review_id, booking_id, rating, comment, reviewed_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        [
            (
                r["review_id"],
                r["booking_id"],
                int(r["rating"]),
                r["comment"],
                r["reviewed_at"],
            )
            for r in reviews_rows
        ],
    )


def init_db(db_path: Path | str = DEFAULT_DB_PATH, data_dir: Path | str = DATA_DIR) -> None:
    """Create database tables and seed initial data if empty."""
    data_path = Path(data_dir)
    with get_connection(db_path) as conn:
        _create_tables(conn)
        count = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
        if count == 0:
            _seed_from_clean_data(conn, data_path)


# ---------------------------------------------------------------------------
# Customer & Wallet Helpers
# ---------------------------------------------------------------------------

def list_customers(limit: int = 100, db_path: Path | str = DEFAULT_DB_PATH) -> List[Dict[str, Any]]:
    """Return customer records ordered by customer_id for UI selection."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT customer_id, full_name, gender, email, phone, area, city,
                   signup_date, preferred_language, wallet_balance_pkr
            FROM customers
            ORDER BY customer_id ASC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_customer(customer_id: str, db_path: Path | str = DEFAULT_DB_PATH) -> Optional[Dict[str, Any]]:
    """Fetch a single customer profile by customer_id."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM customers WHERE customer_id = ?",
            (customer_id,),
        ).fetchone()
        return dict(row) if row else None


def get_customer_wallet(customer_id: str, db_path: Path | str = DEFAULT_DB_PATH) -> float:
    """Return current Sahulat Wallet balance in PKR for a customer."""
    cust = get_customer(customer_id, db_path=db_path)
    return float(cust["wallet_balance_pkr"]) if cust else 0.0


def get_customer_bookings(
    customer_id: str, limit: int = 20, db_path: Path | str = DEFAULT_DB_PATH
) -> List[Dict[str, Any]]:
    """Return recent bookings for a customer joined with service and provider names."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT b.booking_id, b.customer_id, b.provider_id, p.provider_name,
                   b.service_id, s.service_name, s.category, b.area,
                   b.booked_at, b.scheduled_for, b.slot, b.status,
                   b.quoted_price_pkr, b.channel
            FROM bookings b
            LEFT JOIN providers p ON b.provider_id = p.provider_id
            LEFT JOIN services s ON b.service_id = s.service_id
            WHERE b.customer_id = ?
            ORDER BY b.booked_at DESC, b.booking_id DESC
            LIMIT ?
            """,
            (customer_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]


def get_booking(booking_id: str, db_path: Path | str = DEFAULT_DB_PATH) -> Optional[Dict[str, Any]]:
    """Fetch full details of a booking by booking_id."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT b.*, p.provider_name, s.service_name, s.category
            FROM bookings b
            LEFT JOIN providers p ON b.provider_id = p.provider_id
            LEFT JOIN services s ON b.service_id = s.service_id
            WHERE b.booking_id = ?
            """,
            (booking_id.strip().upper(),),
        ).fetchone()
        return dict(row) if row else None


# ---------------------------------------------------------------------------
# Agent Tool Queries & Mutations
# ---------------------------------------------------------------------------

def search_providers_db(
    category: str = "",
    city_or_area: str = "",
    min_rating: float = 0.0,
    limit: int = 8,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> List[Dict[str, Any]]:
    """
    Search providers by category/service keyword, area/city, and minimum rating.

    Matches against both `providers.category` (e.g. 'Home Services', 'Health')
    and `services.service_name` (e.g. 'Electrician', 'AC Repair', 'GP Consultation').
    """
    cat_q = (category or "").strip().lower()
    area_q = (city_or_area or "").strip().lower()
    # Treat 'karachi' as city-wide match since all customers/areas in dataset are in Karachi
    filter_by_area = bool(area_q) and area_q not in ("karachi", "all", "any")

    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT p.provider_id, p.provider_name, p.service_id, s.service_name,
                   p.category, p.areas_served, p.rating_avg, p.years_experience,
                   p.verified, s.min_price_pkr, s.max_price_pkr
            FROM providers p
            JOIN services s ON p.service_id = s.service_id
            WHERE p.rating_avg >= ?
            ORDER BY p.verified DESC, p.rating_avg DESC, p.years_experience DESC
            """,
            (min_rating,),
        ).fetchall()

        results: List[Dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            cat_text = f"{item['category']} {item['service_name']}".lower()
            areas_text = item["areas_served"].lower()

            # Flexible keyword matching for category or service name
            if cat_q:
                tokens = [t for t in cat_q.replace("/", " ").split() if len(t) > 1]
                if not (cat_q in cat_text or any(tok in cat_text for tok in tokens)):
                    continue

            if filter_by_area and area_q not in areas_text:
                continue

            item["verified"] = bool(item["verified"])
            results.append(item)
            if len(results) >= limit:
                break
        return results


def _parse_date_and_slot(date_or_slot: str) -> Tuple[Optional[str], Optional[str]]:
    """Extract optional YYYY-MM-DD date and HH:MM slot from a string."""
    raw = (date_or_slot or "").strip()
    if not raw:
        return None, None
    date_part: Optional[str] = None
    slot_part: Optional[str] = None
    for token in raw.replace("T", " ").split():
        if len(token) == 10 and token[4] == "-" and token[7] == "-":
            date_part = token
        elif ":" in token and len(token) <= 5:
            # Normalize e.g. 9:00 -> 09:00
            parts = token.split(":")
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                slot_part = f"{int(parts[0]):02d}:{int(parts[1]):02d}"
    return date_part, slot_part


def check_availability_db(
    provider_id: str,
    date_or_slot: str = "",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """
    Check available slots for a provider from `provider_availability`.

    Returns provider metadata, whether the exact requested date/slot is available,
    and a list of upcoming open slots.
    """
    pid = (provider_id or "").strip().upper()
    date_part, slot_part = _parse_date_and_slot(date_or_slot)

    with get_connection(db_path) as conn:
        prov = conn.execute(
            """
            SELECT p.provider_id, p.provider_name, p.service_id, s.service_name,
                   p.category, p.areas_served, p.rating_avg, p.years_experience,
                   p.verified, s.min_price_pkr, s.max_price_pkr
            FROM providers p
            JOIN services s ON p.service_id = s.service_id
            WHERE p.provider_id = ?
            """,
            (pid,),
        ).fetchone()
        if not prov:
            return {"found": False, "error": f"Provider {pid} not found."}
        prov_dict = dict(prov)
        prov_dict["verified"] = bool(prov_dict["verified"])

        query = """
            SELECT date, slot, is_booked
            FROM provider_availability
            WHERE provider_id = ? AND is_booked = 0
        """
        params: List[Any] = [pid]
        if date_part:
            query += " AND date = ?"
            params.append(date_part)
        if slot_part:
            query += " AND slot = ?"
            params.append(slot_part)
        query += " ORDER BY date ASC, slot ASC LIMIT 12"

        open_slots = [dict(r) for r in conn.execute(query, params).fetchall()]

        # If a specific date/slot was requested and unavailable, also fetch alternatives
        alternatives: List[Dict[str, Any]] = []
        if (date_part or slot_part) and not open_slots:
            alt_rows = conn.execute(
                """
                SELECT date, slot FROM provider_availability
                WHERE provider_id = ? AND is_booked = 0
                ORDER BY date ASC, slot ASC LIMIT 6
                """,
                (pid,),
            ).fetchall()
            alternatives = [dict(r) for r in alt_rows]

        return {
            "found": True,
            "provider": prov_dict,
            "requested": {"date": date_part, "slot": slot_part},
            "is_requested_available": len(open_slots) > 0 if (date_part or slot_part) else None,
            "available_slots": open_slots,
            "alternative_slots": alternatives,
        }


def _next_id(conn: sqlite3.Connection, table: str, column: str, prefix: str, width: int) -> str:
    """Generate the next sequential formatted ID like B008074 or T008071."""
    row = conn.execute(f"SELECT MAX({column}) FROM {table} WHERE {column} LIKE ?", (f"{prefix}%",)).fetchone()
    max_val = row[0] if row and row[0] else None
    if max_val:
        num_str = max_val[len(prefix):]
        next_num = int(num_str) + 1 if num_str.isdigit() else 1
    else:
        next_num = 1
    return f"{prefix}{next_num:0{width}d}"


def create_booking_db(
    customer_id: str,
    provider_id: str,
    service_id: str,
    slot: str,
    amount: float,
    channel: str = "AI Assistant",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """
    Persist a new booking into SQLite and lock the provider availability slot if applicable.
    """
    cid = customer_id.strip().upper()
    pid = provider_id.strip().upper()
    sid = service_id.strip().upper()
    date_part, slot_part = _parse_date_and_slot(slot)
    if not date_part:
        return {"success": False, "error": "Slot must include a date (YYYY-MM-DD), e.g., '2026-12-07 11:00'."}

    with get_connection(db_path) as conn:
        cust = conn.execute("SELECT customer_id, area FROM customers WHERE customer_id = ?", (cid,)).fetchone()
        if not cust:
            return {"success": False, "error": f"Customer {cid} not found."}

        prov = conn.execute("SELECT provider_id, service_id, provider_name FROM providers WHERE provider_id = ?", (pid,)).fetchone()
        if not prov:
            return {"success": False, "error": f"Provider {pid} not found."}

        if not sid:
            sid = prov["service_id"]

        svc = conn.execute("SELECT service_id, service_name FROM services WHERE service_id = ?", (sid,)).fetchone()
        if not svc:
            return {"success": False, "error": f"Service {sid} not found."}

        # Verify slot availability if a specific HH:MM slot is given
        if slot_part:
            avail = conn.execute(
                """
                SELECT id, is_booked FROM provider_availability
                WHERE provider_id = ? AND date = ? AND slot = ?
                """,
                (pid, date_part, slot_part),
            ).fetchone()
            if not avail:
                return {
                    "success": False,
                    "error": f"Provider {pid} has no listed availability on {date_part} at {slot_part}.",
                }
            if avail["is_booked"] == 1:
                return {
                    "success": False,
                    "error": f"Slot conflict: Provider {pid} is already booked on {date_part} at {slot_part}.",
                }
            conn.execute("UPDATE provider_availability SET is_booked = 1 WHERE id = ?", (avail["id"],))
        else:
            # Check if any slot exists on that date and book the earliest open one
            avail = conn.execute(
                """
                SELECT id, slot FROM provider_availability
                WHERE provider_id = ? AND date = ? AND is_booked = 0
                ORDER BY slot ASC LIMIT 1
                """,
                (pid, date_part),
            ).fetchone()
            if not avail:
                return {
                    "success": False,
                    "error": f"No available slots for provider {pid} on {date_part}.",
                }
            slot_part = avail["slot"]
            conn.execute("UPDATE provider_availability SET is_booked = 1 WHERE id = ?", (avail["id"],))

        booking_id = _next_id(conn, "bookings", "booking_id", "B", 6)
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        conn.execute(
            """
            INSERT INTO bookings (
                booking_id, customer_id, provider_id, service_id, area,
                booked_at, scheduled_for, slot, status, quoted_price_pkr, channel
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                booking_id,
                cid,
                pid,
                sid,
                cust["area"],
                now_str,
                date_part,
                slot_part,
                "Pending",
                float(amount),
                channel,
            ),
        )

        return {
            "success": True,
            "booking_id": booking_id,
            "customer_id": cid,
            "provider_id": pid,
            "provider_name": prov["provider_name"],
            "service_id": sid,
            "service_name": svc["service_name"],
            "scheduled_for": date_part,
            "slot": slot_part,
            "quoted_price_pkr": float(amount),
            "status": "Pending",
        }


def cancel_booking_db(booking_id: str, db_path: Path | str = DEFAULT_DB_PATH) -> Dict[str, Any]:
    """Cancel an existing booking and release its slot in `provider_availability`."""
    bid = (booking_id or "").strip().upper()
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT b.*, s.category, s.service_name
            FROM bookings b
            LEFT JOIN services s ON b.service_id = s.service_id
            WHERE b.booking_id = ?
            """,
            (bid,),
        ).fetchone()
        if not row:
            return {"success": False, "error": f"Booking {bid} not found."}
        if row["status"] == "Cancelled":
            return {"success": False, "error": f"Booking {bid} is already cancelled."}
        if row["status"] == "Completed":
            return {"success": False, "error": f"Booking {bid} is already completed and cannot be cancelled."}

        conn.execute("UPDATE bookings SET status = 'Cancelled' WHERE booking_id = ?", (bid,))

        # Free the slot if it was tracked in provider_availability
        if row["slot"]:
            conn.execute(
                """
                UPDATE provider_availability SET is_booked = 0
                WHERE provider_id = ? AND date = ? AND slot = ?
                """,
                (row["provider_id"], row["scheduled_for"], row["slot"]),
            )

        return {
            "success": True,
            "booking_id": bid,
            "previous_status": row["status"],
            "new_status": "Cancelled",
            "category": row["category"],
            "service_name": row["service_name"],
            "scheduled_for": row["scheduled_for"],
            "slot": row["slot"],
        }


def charge_wallet_db(
    customer_id: str,
    amount: float,
    booking_id: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """
    Deduct `amount` PKR from the customer's Sahulat Wallet and record both a
    `payments` row and a `wallet_transactions` row.
    """
    cid = customer_id.strip().upper()
    bid = booking_id.strip().upper()
    amt = float(amount)
    if amt <= 0:
        return {"success": False, "error": "Charge amount must be positive."}

    with get_connection(db_path) as conn:
        cust = conn.execute(
            "SELECT wallet_balance_pkr FROM customers WHERE customer_id = ?",
            (cid,),
        ).fetchone()
        if not cust:
            return {"success": False, "error": f"Customer {cid} not found."}

        balance = float(cust["wallet_balance_pkr"])
        if balance < amt:
            return {
                "success": False,
                "error": f"Insufficient Sahulat Wallet balance (PKR {balance:,.0f} available, PKR {amt:,.0f} required).",
            }

        booking = conn.execute("SELECT booking_id FROM bookings WHERE booking_id = ?", (bid,)).fetchone()
        if not booking:
            return {"success": False, "error": f"Booking {bid} not found."}

        new_balance = balance - amt
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        payment_id = _next_id(conn, "payments", "payment_id", "T", 6)
        tx_id = _next_id(conn, "wallet_transactions", "tx_id", "W", 6)

        conn.execute(
            "UPDATE customers SET wallet_balance_pkr = ? WHERE customer_id = ?",
            (new_balance, cid),
        )
        conn.execute(
            """
            INSERT INTO payments (payment_id, booking_id, method, amount_pkr, paid_at, is_flagged_fraud)
            VALUES (?, ?, 'Sahulat Wallet', ?, ?, 0)
            """,
            (payment_id, bid, amt, now_str),
        )
        conn.execute(
            """
            INSERT INTO wallet_transactions (tx_id, customer_id, booking_id, amount_pkr, tx_type, description, created_at)
            VALUES (?, ?, ?, ?, 'DEBIT', ?, ?)
            """,
            (tx_id, cid, bid, amt, f"Payment for booking {bid}", now_str),
        )

        return {
            "success": True,
            "payment_id": payment_id,
            "tx_id": tx_id,
            "booking_id": bid,
            "amount_pkr": amt,
            "remaining_wallet_pkr": new_balance,
            "paid_at": now_str,
        }


# ---------------------------------------------------------------------------
# Chat History, Observability Traces & Human Escalations
# ---------------------------------------------------------------------------

def log_chat_message(
    session_id: str,
    customer_id: str,
    role: str,
    content: str,
    agent_name: Optional[str] = None,
    handoff_badge: Optional[str] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Persist a chat turn in SQLite so conversations survive restarts."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO chat_sessions (session_id, customer_id, role, content, agent_name, handoff_badge, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (session_id, customer_id, role, content, agent_name, handoff_badge, now_str),
        )


def get_chat_history(
    session_id: str, limit: int = 50, db_path: Path | str = DEFAULT_DB_PATH
) -> List[Dict[str, Any]]:
    """Load persisted chat messages for a given session_id."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT role, content, agent_name, handoff_badge, created_at
            FROM chat_sessions
            WHERE session_id = ?
            ORDER BY id ASC
            LIMIT ?
            """,
            (session_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]


def log_trace(
    session_id: str,
    customer_id: str,
    agent_name: str,
    step_type: str,
    details_masked: str,
    tool_name: Optional[str] = None,
    latency_ms: float = 0.0,
    tokens_est: int = 0,
    cost_usd_est: float = 0.0,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Persist a PII-masked agent execution trace step."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO trace_logs (
                session_id, customer_id, agent_name, step_type, tool_name,
                details_masked, latency_ms, tokens_est, cost_usd_est, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                customer_id,
                agent_name,
                step_type,
                tool_name,
                details_masked,
                round(latency_ms, 2),
                int(tokens_est),
                round(cost_usd_est, 6),
                now_str,
            ),
        )


def get_traces(
    session_id: Optional[str] = None,
    limit: int = 100,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> List[Dict[str, Any]]:
    """Fetch recent trace logs, optionally filtered by session_id."""
    with get_connection(db_path) as conn:
        if session_id:
            rows = conn.execute(
                """
                SELECT * FROM trace_logs
                WHERE session_id = ?
                ORDER BY id DESC LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM trace_logs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]


def create_escalation(
    session_id: str,
    customer_id: str,
    reason: str,
    severity: str,
    summary_masked: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> str:
    """Record a Human-in-the-Loop escalation ticket in SQLite."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection(db_path) as conn:
        esc_id = _next_id(conn, "escalations", "escalation_id", "ESC", 5)
        conn.execute(
            """
            INSERT INTO escalations (
                escalation_id, session_id, customer_id, reason, severity, summary_masked, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'OPEN_HUMAN_REVIEW', ?)
            """,
            (esc_id, session_id, customer_id, reason, severity, summary_masked, now_str),
        )
        return esc_id


def get_table_preview(
    table_name: str, limit: int = 50, db_path: Path | str = DEFAULT_DB_PATH
) -> List[Dict[str, Any]]:
    """Safely return latest rows from an allowlisted table for the DB Viewer UI."""
    allowed_tables = {
        "bookings": "booked_at DESC, booking_id DESC",
        "payments": "paid_at DESC, payment_id DESC",
        "wallet_transactions": "created_at DESC, tx_id DESC",
        "escalations": "created_at DESC, escalation_id DESC",
        "customers": "customer_id ASC",
        "providers": "rating_avg DESC",
        "provider_availability": "date ASC, slot ASC",
        "services": "service_id ASC",
    }
    if table_name not in allowed_tables:
        raise ValueError(f"Unsupported table: {table_name}")
    order_clause = allowed_tables[table_name]
    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM {table_name} ORDER BY {order_clause} LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]
