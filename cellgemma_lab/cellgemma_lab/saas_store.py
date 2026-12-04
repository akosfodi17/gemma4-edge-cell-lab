"""Lightweight SQLite-backed SaaS persistence for B2C + B2B MedGemma 2 Web App.

Handles:
- User accounts & PBKDF2-SHA256 password hashing + HMAC-SHA256 signed session tokens
- Subscription plans & monthly report quotas (Free, B2C Single/Monthly/Family, B2B Praxis/Lab/Clinic)
- Organizations & white-label branding (logo, clinic name, footer disclaimer)
- Saved reports (lab / soap / vision), clinician approval workflow, and audit logs
- Time-series lab observations for B2C longitudinal trend charts
- Operator/Admin metrics (users, MRR estimate, estimated serverless GPU cost)
- Seeded demo accounts (B2C + B2B) for immediate interactive testing
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PLANS: dict[str, dict[str, Any]] = {
    "free": {
        "id": "free",
        "segment": "b2c",
        "name": "Ingyenes Próba",
        "price_huf": 0,
        "billing_cycle": "hó",
        "monthly_quota": 3,
        "features": [
            "3 db lelet- vagy jegyzet-elemzés / hó",
            "Automatikus TAJ / PII anonimizálás",
            "Validált klinikai kalkulátorok (eGFR, BMI, HOMA-IR)",
        ],
    },
    "b2c_single": {
        "id": "b2c_single",
        "segment": "b2c",
        "name": "Egyszeri Okoslelet (1 db)",
        "price_huf": 1990,
        "billing_cycle": "alkalom",
        "monthly_quota": 5,
        "features": [
            "Azonnali érthető magyar leletmagyarázó",
            "5 okos kérdés az orvosomhoz",
            "PDF laborlelet feltöltés",
        ],
    },
    "b2c_monthly": {
        "id": "b2c_monthly",
        "segment": "b2c",
        "name": "Magán Prémium",
        "price_huf": 3490,
        "billing_cycle": "hó",
        "monthly_quota": 30,
        "features": [
            "30 elemzés / hó + PDF feltöltés",
            "Hosszú távú vérkép trendgrafikon (HbA1c, TSH, Ferritin...)",
            "5 kérdés az orvoshoz + Red Flag figyelmeztetés",
        ],
    },
    "b2c_family": {
        "id": "b2c_family",
        "segment": "b2c",
        "name": "Családi Egészség (4 profil)",
        "price_huf": 5990,
        "billing_cycle": "hó",
        "monthly_quota": 80,
        "features": [
            "80 elemzés / hó, akár 4 családtag profil",
            "Külön trendkövetés minden családtagnak",
            "Kép-előszűrés (Vision) + PDF export",
        ],
    },
    "b2b_praxis": {
        "id": "b2b_praxis",
        "segment": "b2b",
        "name": "Háziorvosi Praxis",
        "price_huf": 39000,
        "billing_cycle": "hó",
        "monthly_quota": 500,
        "features": [
            "500 elemzés / hó (SOAP + BNO-10 + FHIR + Labor)",
            "1 kattintásos másolás MedMax / NetDoktor / Ixnet-be",
            "Orvosi jóváhagyási gomb & audit napló",
        ],
    },
    "b2b_lab": {
        "id": "b2b_lab",
        "segment": "b2b",
        "name": "Diagnosztikai Kis Labor",
        "price_huf": 79000,
        "billing_cycle": "hó",
        "monthly_quota": 2500,
        "features": [
            "2 500 elemzés / hó + saját logós A4 PDF Okoslelet",
            "Kettős riport (labororvosi + páciens magyarázat)",
            "Vision előszűrés + REST API integráció",
        ],
    },
    "b2b_clinic": {
        "id": "b2b_clinic",
        "segment": "b2b",
        "name": "On-Premise Klinika (26B MoE)",
        "price_huf": 169000,
        "billing_cycle": "hó",
        "monthly_quota": 10000,
        "features": [
            "Korlátlan helyi GPU / 26B MoE + CellGemma K+F modul",
            "Teljes white-label branding + audit napló",
            "Dedikált kulcsrakész telepítés & SLA",
        ],
    },
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _current_month_key() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


def _hash_password(password: str, salt: bytes | None = None) -> str:
    salt_b = salt or secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_b, 120_000)
    return f"pbkdf2_sha256${base64.b64encode(salt_b).decode()}${base64.b64encode(dk).decode()}"


def _verify_password(password: str, stored: str) -> bool:
    try:
        _, salt_s, hash_s = stored.split("$", 2)
        salt_b = base64.b64decode(salt_s)
        expected = base64.b64decode(hash_s)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_b, 120_000)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


class SaaSStore:
    """Thread-safe SQLite store for the MedGemma 2 B2C + B2B Web SaaS."""

    def __init__(self, db_path: str | Path | None = None, secret_key: str | None = None) -> None:
        if db_path is None:
            env_path = os.getenv("MEDGEMMA_SAAS_DB")
            if env_path:
                db_path = Path(env_path)
            else:
                db_path = Path.home() / ".cache" / "medgemma_saas" / "saas.db"
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.secret_key = (
            secret_key
            or os.getenv("MEDGEMMA_SECRET_KEY")
            or "dev-local-medgemma-saas-secret-change-in-prod"
        ).encode("utf-8")
        self._init_db()
        self._seed_demo_data()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS organizations (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    subtitle TEXT NOT NULL DEFAULT '',
                    logo_data_url TEXT NOT NULL DEFAULT '',
                    footer_disclaimer TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    email TEXT NOT NULL UNIQUE,
                    full_name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'b2c_user',
                    org_id TEXT,
                    auth_provider TEXT NOT NULL DEFAULT 'email',
                    default_age INTEGER NOT NULL DEFAULT 45,
                    default_sex TEXT NOT NULL DEFAULT 'female',
                    family_profiles_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (org_id) REFERENCES organizations(id)
                );

                CREATE TABLE IF NOT EXISTS subscriptions (
                    user_id TEXT PRIMARY KEY,
                    tier TEXT NOT NULL DEFAULT 'free',
                    monthly_quota INTEGER NOT NULL DEFAULT 3,
                    used_this_month INTEGER NOT NULL DEFAULT 0,
                    usage_month TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id)
                );

                CREATE TABLE IF NOT EXISTS reports (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    org_id TEXT,
                    report_type TEXT NOT NULL,
                    profile_label TEXT NOT NULL DEFAULT 'Saját profil',
                    title TEXT NOT NULL,
                    redacted_pii_count INTEGER NOT NULL DEFAULT 0,
                    result_json TEXT NOT NULL,
                    clinician_approved INTEGER NOT NULL DEFAULT 0,
                    approved_by TEXT,
                    approved_at TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id)
                );

                CREATE TABLE IF NOT EXISTS lab_observations (
                    id TEXT PRIMARY KEY,
                    report_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    profile_label TEXT NOT NULL DEFAULT 'Saját profil',
                    loinc_code TEXT NOT NULL,
                    canonical_name TEXT NOT NULL,
                    value REAL NOT NULL,
                    unit TEXT NOT NULL,
                    flag TEXT NOT NULL,
                    measured_at TEXT NOT NULL,
                    FOREIGN KEY (report_id) REFERENCES reports(id)
                );

                CREATE TABLE IF NOT EXISTS audit_logs (
                    id TEXT PRIMARY KEY,
                    user_id TEXT,
                    actor_email TEXT,
                    action TEXT NOT NULL,
                    resource_id TEXT,
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                """
            )
            for col_sql in (
                "ALTER TABLE users ADD COLUMN auth_provider TEXT NOT NULL DEFAULT 'email'",
                "ALTER TABLE users ADD COLUMN default_age INTEGER NOT NULL DEFAULT 45",
                "ALTER TABLE users ADD COLUMN default_sex TEXT NOT NULL DEFAULT 'female'",
                "ALTER TABLE users ADD COLUMN family_profiles_json TEXT NOT NULL DEFAULT '[]'",
            ):
                try:
                    conn.execute(col_sql)
                except sqlite3.OperationalError:
                    pass

    # ---------- Auth & Tokens ----------

    def issue_token(self, user_id: str, email: str, role: str) -> str:
        payload = json.dumps(
            {"uid": user_id, "email": email, "role": role, "exp": int(time.time()) + 86400 * 7},
            separators=(",", ":"),
        ).encode("utf-8")
        b64 = base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")
        sig = hmac.new(self.secret_key, b64.encode("ascii"), hashlib.sha256).hexdigest()
        return f"{b64}.{sig}"

    def verify_token(self, token: str | None) -> dict[str, Any] | None:
        if not token or "." not in token:
            return None
        try:
            b64, sig = token.split(".", 1)
            expected = hmac.new(self.secret_key, b64.encode("ascii"), hashlib.sha256).hexdigest()
            if not hmac.compare_digest(sig, expected):
                return None
            padded = b64 + "=" * (-len(b64) % 4)
            data = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
            if int(data.get("exp", 0)) < int(time.time()):
                return None
            return self.get_user_by_id(data["uid"])
        except Exception:
            return None

    def register_user(
        self,
        *,
        email: str,
        password: str,
        full_name: str,
        account_type: str = "b2c",
        org_name: str | None = None,
        initial_tier: str | None = None,
    ) -> dict[str, Any]:
        email_clean = email.strip().lower()
        if "@" not in email_clean or len(password) < 4:
            raise ValueError("Érvényes e-mail cím és legalább 4 karakteres jelszó szükséges.")

        role = "b2b_clinician" if account_type == "b2b" else "b2c_user"
        tier = initial_tier or ("b2b_lab" if account_type == "b2b" else "free")
        if tier not in PLANS:
            tier = "free"

        uid = str(uuid.uuid4())
        now = _utc_now_iso()
        org_id: str | None = None

        with self._connect() as conn:
            existing = conn.execute("SELECT id FROM users WHERE email = ?", (email_clean,)).fetchone()
            if existing:
                raise ValueError("Ez az e-mail cím már regisztrálva van.")

            if account_type == "b2b":
                org_id = str(uuid.uuid4())
                conn.execute(
                    """
                    INSERT INTO organizations (id, name, subtitle, logo_data_url, footer_disclaimer, created_at)
                    VALUES (?, ?, ?, '', ?, ?)
                    """,
                    (
                        org_id,
                        (org_name or f"{full_name} Diagnosztikai Labor").strip(),
                        "Akkreditált magán vérvételi pont & szakorvosi rendelő",
                        "Ez a közérthető összefoglaló a laborlelet melléklete; szakorvosi jóváhagyással érvényes.",
                        now,
                    ),
                )

            conn.execute(
                """
                INSERT INTO users (id, email, full_name, password_hash, role, org_id, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (uid, email_clean, full_name.strip() or email_clean, _hash_password(password), role, org_id, now),
            )
            plan = PLANS[tier]
            conn.execute(
                """
                INSERT INTO subscriptions (user_id, tier, monthly_quota, used_this_month, usage_month, updated_at)
                VALUES (?, ?, ?, 0, ?, ?)
                """,
                (uid, tier, plan["monthly_quota"], _current_month_key(), now),
            )

        self.log_audit(uid, email_clean, "user.register", uid, {"role": role, "tier": tier})
        user = self.get_user_by_id(uid)
        assert user is not None
        return {
            "token": self.issue_token(uid, email_clean, role),
            "user": user,
        }

    def authenticate(self, email: str, password: str) -> dict[str, Any]:
        email_clean = email.strip().lower()
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE email = ?", (email_clean,)).fetchone()
        if not row or not _verify_password(password, row["password_hash"]):
            raise ValueError("Hibás e-mail cím vagy jelszó.")
        user = self.get_user_by_id(row["id"])
        assert user is not None
        self.log_audit(row["id"], email_clean, "user.login", row["id"], {})
        return {
            "token": self.issue_token(row["id"], email_clean, row["role"]),
            "user": user,
        }

    def authenticate_or_create_oauth(
        self,
        *,
        email: str,
        full_name: str = "",
        provider: str = "google",
    ) -> dict[str, Any]:
        email_clean = email.strip().lower()
        if "@" not in email_clean:
            raise ValueError("Érvénytelen OAuth e-mail cím.")
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE email = ?", (email_clean,)).fetchone()
        if row:
            if provider == "google" and row["auth_provider"] != "google":
                with self._connect() as conn:
                    conn.execute("UPDATE users SET auth_provider = 'google' WHERE id = ?", (row["id"],))
            user = self.get_user_by_id(row["id"])
            assert user is not None
            self.log_audit(row["id"], email_clean, "user.oauth_login", row["id"], {"provider": provider})
            return {
                "token": self.issue_token(row["id"], email_clean, row["role"]),
                "user": user,
            }
        # First-time Google sign-in creates a free B2C account with a random internal password
        res = self.register_user(
            email=email_clean,
            password=secrets.token_urlsafe(24),
            full_name=full_name or email_clean.split("@", 1)[0],
            account_type="b2c",
            initial_tier="free",
        )
        with self._connect() as conn:
            conn.execute("UPDATE users SET auth_provider = ? WHERE id = ?", (provider, res["user"]["id"]))
        res["user"] = self.get_user_by_id(res["user"]["id"])
        return res

    def get_user_by_id(self, user_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            u = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            if not u:
                return None
            sub = conn.execute("SELECT * FROM subscriptions WHERE user_id = ?", (user_id,)).fetchone()
            org = (
                conn.execute("SELECT * FROM organizations WHERE id = ?", (u["org_id"],)).fetchone()
                if u["org_id"]
                else None
            )

        tier = sub["tier"] if sub else "free"
        plan = PLANS.get(tier, PLANS["free"])
        month = _current_month_key()
        used = sub["used_this_month"] if (sub and sub["usage_month"] == month) else 0
        quota = sub["monthly_quota"] if sub else plan["monthly_quota"]
        try:
            family_profiles = json.loads(u["family_profiles_json"] or "[]")
            if not isinstance(family_profiles, list):
                family_profiles = []
        except Exception:
            family_profiles = []

        return {
            "id": u["id"],
            "email": u["email"],
            "full_name": u["full_name"],
            "role": u["role"],
            "org_id": u["org_id"],
            "created_at": u["created_at"],
            "profile": {
                "default_age": int(u["default_age"] if u["default_age"] is not None else 45),
                "default_sex": u["default_sex"] or "female",
                "auth_provider": u["auth_provider"] or "email",
                "family_profiles": family_profiles,
            },
            "subscription": {
                "tier": tier,
                "plan_name": plan["name"],
                "segment": plan["segment"],
                "price_huf": plan["price_huf"],
                "monthly_quota": quota,
                "used_this_month": used,
                "remaining": max(0, quota - used),
            },
            "organization": dict(org) if org else None,
        }

    def update_user_profile(
        self,
        user_id: str,
        *,
        full_name: str | None = None,
        default_age: int | None = None,
        default_sex: str | None = None,
        family_profiles: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        with self._connect() as conn:
            u = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            if not u:
                raise ValueError("Felhasználó nem található.")

            new_name = (full_name.strip() if full_name is not None else u["full_name"]) or u["full_name"]
            new_age = int(default_age) if default_age is not None else int(u["default_age"] or 45)
            if new_age < 1 or new_age > 120:
                raise ValueError("Az életkor 1 és 120 év között lehet.")
            new_sex = default_sex if default_sex in ("female", "male") else (u["default_sex"] or "female")

            if family_profiles is not None:
                cleaned_profiles: list[dict[str, Any]] = []
                for item in family_profiles[:4]:
                    lbl = str(item.get("label") or "").strip()
                    if not lbl:
                        continue
                    age_val = max(1, min(120, int(item.get("age") or new_age)))
                    sex_val = item.get("sex") if item.get("sex") in ("female", "male") else new_sex
                    cleaned_profiles.append(
                        {
                            "id": str(item.get("id") or uuid.uuid4().hex[:8]),
                            "label": lbl[:40],
                            "age": age_val,
                            "sex": sex_val,
                        }
                    )
                new_fp_json = json.dumps(cleaned_profiles, ensure_ascii=False)
            else:
                new_fp_json = u["family_profiles_json"] or "[]"

            conn.execute(
                """
                UPDATE users
                SET full_name = ?, default_age = ?, default_sex = ?, family_profiles_json = ?
                WHERE id = ?
                """,
                (new_name, new_age, new_sex, new_fp_json, user_id),
            )

        self.log_audit(user_id, u["email"], "user.profile_updated", user_id, {"default_age": new_age, "default_sex": new_sex})
        updated = self.get_user_by_id(user_id)
        assert updated is not None
        return updated

    # ---------- Subscriptions & Quotas ----------

    def change_plan(self, user_id: str, tier: str) -> dict[str, Any]:
        if tier not in PLANS:
            raise ValueError(f"Ismeretlen csomag: {tier}")
        plan = PLANS[tier]
        now = _utc_now_iso()
        month = _current_month_key()

        with self._connect() as conn:
            u = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            if not u:
                raise ValueError("Felhasználó nem található.")

            # If upgrading to B2B and no org exists yet, create one automatically
            org_id = u["org_id"]
            role = u["role"]
            if plan["segment"] == "b2b":
                role = "b2b_clinician"
                if not org_id:
                    org_id = str(uuid.uuid4())
                    conn.execute(
                        """
                        INSERT INTO organizations (id, name, subtitle, logo_data_url, footer_disclaimer, created_at)
                        VALUES (?, ?, ?, '', ?, ?)
                        """,
                        (
                            org_id,
                            f"{u['full_name']} Rendelő & Labor",
                            "Márkázott Okoslelet & Klinikai Dokumentáció",
                            "A lelethez tartozó közérthető összefoglaló szakorvosi felülvizsgálattal érvényes.",
                            now,
                        ),
                    )
                conn.execute("UPDATE users SET role = ?, org_id = ? WHERE id = ?", (role, org_id, user_id))

            conn.execute(
                """
                INSERT INTO subscriptions (user_id, tier, monthly_quota, used_this_month, usage_month, updated_at)
                VALUES (?, ?, ?, 0, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    tier = excluded.tier,
                    monthly_quota = excluded.monthly_quota,
                    updated_at = excluded.updated_at
                """,
                (user_id, tier, plan["monthly_quota"], month, now),
            )

        self.log_audit(user_id, u["email"], "billing.plan_changed", user_id, {"tier": tier, "price_huf": plan["price_huf"]})
        user = self.get_user_by_id(user_id)
        assert user is not None
        return user

    def consume_quota(self, user_id: str) -> dict[str, Any]:
        """Increment monthly usage or raise PermissionError if quota exceeded."""
        month = _current_month_key()
        now = _utc_now_iso()
        with self._connect() as conn:
            sub = conn.execute("SELECT * FROM subscriptions WHERE user_id = ?", (user_id,)).fetchone()
            if not sub:
                raise PermissionError("Nincs aktív előfizetési rekord.")
            used = sub["used_this_month"] if sub["usage_month"] == month else 0
            quota = sub["monthly_quota"]
            if used >= quota:
                raise PermissionError(
                    f"Elérted a havi keretedet ({used}/{quota} elemzés). "
                    "Válts nagyobb csomagra az Előfizetés fülön a folytatáshoz!"
                )
            conn.execute(
                """
                UPDATE subscriptions
                SET used_this_month = ?, usage_month = ?, updated_at = ?
                WHERE user_id = ?
                """,
                (used + 1, month, now, user_id),
            )
            return {"used": used + 1, "quota": quota, "remaining": max(0, quota - (used + 1))}

    # ---------- Organization Branding ----------

    def update_org_branding(
        self,
        user_id: str,
        *,
        name: str,
        subtitle: str = "",
        logo_data_url: str = "",
        footer_disclaimer: str = "",
    ) -> dict[str, Any]:
        now = _utc_now_iso()
        with self._connect() as conn:
            u = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            if not u:
                raise ValueError("Felhasználó nem található.")
            org_id = u["org_id"]
            if not org_id:
                org_id = str(uuid.uuid4())
                conn.execute(
                    """
                    INSERT INTO organizations (id, name, subtitle, logo_data_url, footer_disclaimer, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (org_id, name.strip(), subtitle.strip(), logo_data_url.strip(), footer_disclaimer.strip(), now),
                )
                conn.execute("UPDATE users SET org_id = ? WHERE id = ?", (org_id, user_id))
            else:
                conn.execute(
                    """
                    UPDATE organizations
                    SET name = ?, subtitle = ?, logo_data_url = ?, footer_disclaimer = ?
                    WHERE id = ?
                    """,
                    (name.strip(), subtitle.strip(), logo_data_url.strip(), footer_disclaimer.strip(), org_id),
                )
            org = conn.execute("SELECT * FROM organizations WHERE id = ?", (org_id,)).fetchone()
        self.log_audit(user_id, u["email"], "org.branding_updated", org_id, {"name": name.strip()})
        return dict(org)

    # ---------- Reports, Trends & Clinician Approval ----------

    def save_report(
        self,
        *,
        user_id: str,
        org_id: str | None,
        report_type: str,
        profile_label: str,
        title: str,
        result: dict[str, Any],
        redacted_pii_count: int = 0,
        measured_at: str | None = None,
    ) -> str:
        rid = str(uuid.uuid4())
        now = _utc_now_iso()
        meas_date = measured_at or now[:10]

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO reports (
                    id, user_id, org_id, report_type, profile_label, title,
                    redacted_pii_count, result_json, clinician_approved, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    rid,
                    user_id,
                    org_id,
                    report_type,
                    profile_label.strip() or "Saját profil",
                    title.strip() or "Elemzés",
                    redacted_pii_count,
                    json.dumps(result, ensure_ascii=False),
                    now,
                ),
            )
            obs_list = result.get("observations") or result.get("parsed_observations") or []
            for obs in obs_list:
                if obs.get("loinc") and obs.get("loinc") != "unknown" and obs.get("value") is not None:
                    conn.execute(
                        """
                        INSERT INTO lab_observations (
                            id, report_id, user_id, profile_label, loinc_code,
                            canonical_name, value, unit, flag, measured_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            str(uuid.uuid4()),
                            rid,
                            user_id,
                            profile_label.strip() or "Saját profil",
                            str(obs["loinc"]),
                            str(obs["name"]),
                            float(obs["value"]),
                            str(obs.get("unit", "")),
                            str(obs.get("flag", "N")),
                            meas_date,
                        ),
                    )
        return rid

    def list_reports(self, user_id: str, limit: int = 30) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, report_type, profile_label, title, redacted_pii_count,
                       clinician_approved, approved_by, approved_at, created_at
                FROM reports
                WHERE user_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
        return [
            {
                **dict(r),
                "clinician_approved": bool(r["clinician_approved"]),
            }
            for r in rows
        ]

    def get_report(self, report_id: str, user_id: str | None = None) -> dict[str, Any] | None:
        with self._connect() as conn:
            if user_id:
                row = conn.execute(
                    "SELECT * FROM reports WHERE id = ? AND user_id = ?",
                    (report_id, user_id),
                ).fetchone()
            else:
                row = conn.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
            if not row:
                return None
            org = (
                conn.execute("SELECT * FROM organizations WHERE id = ?", (row["org_id"],)).fetchone()
                if row["org_id"]
                else None
            )
        return {
            "id": row["id"],
            "user_id": row["user_id"],
            "org_id": row["org_id"],
            "report_type": row["report_type"],
            "profile_label": row["profile_label"],
            "title": row["title"],
            "redacted_pii_count": row["redacted_pii_count"],
            "result": json.loads(row["result_json"]),
            "clinician_approved": bool(row["clinician_approved"]),
            "approved_by": row["approved_by"],
            "approved_at": row["approved_at"],
            "created_at": row["created_at"],
            "organization": dict(org) if org else None,
        }

    def approve_report(self, report_id: str, user_id: str, approver_name: str, approver_email: str) -> dict[str, Any]:
        now = _utc_now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE reports
                SET clinician_approved = 1, approved_by = ?, approved_at = ?
                WHERE id = ? AND user_id = ?
                """,
                (approver_name, now, report_id, user_id),
            )
            if cur.rowcount == 0:
                raise ValueError("A riport nem található vagy nincs jogosultságod hozzá.")
        self.log_audit(user_id, approver_email, "report.clinician_approved", report_id, {"approver": approver_name})
        rep = self.get_report(report_id, user_id)
        assert rep is not None
        return rep

    def get_lab_trends(self, user_id: str, profile_label: str | None = None) -> dict[str, Any]:
        """Return longitudinal time-series grouped by LOINC code for B2C/B2B trend charts."""
        with self._connect() as conn:
            if profile_label:
                rows = conn.execute(
                    """
                    SELECT loinc_code, canonical_name, value, unit, flag, measured_at, profile_label
                    FROM lab_observations
                    WHERE user_id = ? AND profile_label = ?
                    ORDER BY measured_at ASC
                    """,
                    (user_id, profile_label),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT loinc_code, canonical_name, value, unit, flag, measured_at, profile_label
                    FROM lab_observations
                    WHERE user_id = ?
                    ORDER BY measured_at ASC
                    """,
                    (user_id,),
                ).fetchall()

        series: dict[str, dict[str, Any]] = {}
        for r in rows:
            code = r["loinc_code"]
            if code not in series:
                series[code] = {
                    "loinc": code,
                    "name": r["canonical_name"],
                    "unit": r["unit"],
                    "points": [],
                }
            series[code]["points"].append(
                {
                    "date": r["measured_at"],
                    "value": r["value"],
                    "flag": r["flag"],
                    "profile": r["profile_label"],
                }
            )
        return {"series": list(series.values())}

    def delete_user_data(self, user_id: str, email: str, *, delete_account: bool = False) -> dict[str, Any]:
        """GDPR right-to-erasure: permanently delete stored reports/observations (and optionally account)."""
        with self._connect() as conn:
            obs_del = conn.execute("DELETE FROM lab_observations WHERE user_id = ?", (user_id,)).rowcount
            rep_del = conn.execute("DELETE FROM reports WHERE user_id = ?", (user_id,)).rowcount
            account_deleted = False
            if delete_account:
                conn.execute("DELETE FROM subscriptions WHERE user_id = ?", (user_id,))
                account_deleted = conn.execute("DELETE FROM users WHERE id = ?", (user_id,)).rowcount > 0
        self.log_audit(
            None if account_deleted else user_id,
            "[torolt-fiok]" if account_deleted else email,
            "gdpr.account_erased" if account_deleted else "gdpr.data_erased",
            user_id,
            {"reports": rep_del, "observations": obs_del, "account_deleted": account_deleted},
        )
        return {
            "deleted_reports": rep_del,
            "deleted_observations": obs_del,
            "account_deleted": account_deleted,
        }

    # ---------- Audit & Admin Telemetry ----------

    def log_audit(
        self,
        user_id: str | None,
        actor_email: str | None,
        action: str,
        resource_id: str | None,
        meta: dict[str, Any],
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_logs (id, user_id, actor_email, action, resource_id, meta_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (str(uuid.uuid4()), user_id, actor_email, action, resource_id, json.dumps(meta, ensure_ascii=False), _utc_now_iso()),
            )

    def list_audit_logs(self, user_id: str, limit: int = 25) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, actor_email, action, resource_id, meta_json, created_at
                FROM audit_logs
                WHERE user_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "actor_email": r["actor_email"],
                "action": r["action"],
                "resource_id": r["resource_id"],
                "meta": json.loads(r["meta_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def admin_metrics(self) -> dict[str, Any]:
        with self._connect() as conn:
            total_users = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
            total_orgs = conn.execute("SELECT COUNT(*) FROM organizations").fetchone()[0]
            total_reports = conn.execute("SELECT COUNT(*) FROM reports").fetchone()[0]
            approved_reports = conn.execute("SELECT COUNT(*) FROM reports WHERE clinician_approved = 1").fetchone()[0]
            tier_rows = conn.execute("SELECT tier, COUNT(*) AS cnt FROM subscriptions GROUP BY tier").fetchall()

        tier_breakdown = {r["tier"]: r["cnt"] for r in tier_rows}
        est_mrr = sum(PLANS.get(t, PLANS["free"])["price_huf"] * cnt for t, cnt in tier_breakdown.items())
        est_gpu_cost_huf = total_reports * 2  # ~2 Ft / report on EU serverless GPU
        return {
            "total_users": total_users,
            "total_organizations": total_orgs,
            "total_reports": total_reports,
            "approved_reports": approved_reports,
            "tier_breakdown": tier_breakdown,
            "estimated_mrr_huf": est_mrr,
            "estimated_gpu_cost_huf": est_gpu_cost_huf,
            "estimated_gross_margin_pct": round((1 - est_gpu_cost_huf / max(est_mrr, 1)) * 100, 1) if est_mrr > 0 else 0.0,
        }

    # ---------- Demo Seeding ----------

    def _seed_demo_data(self) -> None:
        with self._connect() as conn:
            has_any = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        if has_any:
            return

        # 1) B2C Demo account with 3 historical lab measurements so trends chart works immediately
        b2c = self.register_user(
            email="demo@lelet.hu",
            password="demo1234",
            full_name="Kovács Anna (B2C Demo)",
            account_type="b2c",
            initial_tier="b2c_monthly",
        )
        b2c_uid = b2c["user"]["id"]
        history = [
            ("2026-06-12", 7.8, 7.2, 5.4, 18.0),
            ("2026-09-10", 7.1, 6.7, 4.3, 29.0),
            ("2026-12-01", 6.3, 6.2, 3.1, 44.0),
        ]
        for dt, glu, hba1c, tsh, ferr in history:
            self.save_report(
                user_id=b2c_uid,
                org_id=None,
                report_type="lab",
                profile_label="Saját profil",
                title=f"Kontroll vérkép ({dt})",
                measured_at=dt,
                result={
                    "observations": [
                        {"loinc": "1558-6", "name": "Éhomi glükóz", "value": glu, "unit": "mmol/L", "flag": "H" if glu > 6.0 else "N"},
                        {"loinc": "4548-4", "name": "HbA1c (IFCC/NGSP)", "value": hba1c, "unit": "%", "flag": "H" if hba1c > 6.0 else "N"},
                        {"loinc": "3016-3", "name": "TSH", "value": tsh, "unit": "mIU/L", "flag": "H" if tsh > 4.0 else "N"},
                        {"loinc": "2276-4", "name": "Ferritin", "value": ferr, "unit": "ug/L", "flag": "L" if ferr < 20 else "N"},
                    ],
                    "patient_explanation": "Korábbi kontroll lelet a trendkövetéshez.",
                },
            )

        # 2) B2B Kis Labor / Praxis Demo account
        self.register_user(
            email="labor@praxis.hu",
            password="labor1234",
            full_name="Dr. Szabó Péter (B2B Labor Demo)",
            account_type="b2b",
            org_name="Duna-Med Diagnosztikai Vérvételi Pont",
            initial_tier="b2b_lab",
        )
