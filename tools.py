"""Deterministic backend tools & optional mock database for TokoCare AI Agent.

The mock logistics database is OPTIONAL for live tracking demonstrations.
The agent itself supports ANY e-commerce complaint through open-domain tools:
  - check_shipping          (cek status resi di DB opsional)
  - process_refund          (persetujuan refund otomatis untuk resi eligible)
  - initiate_return         (tiket RMA retur/refund barang rusak, salah, kurang, cacat)
  - check_payment           (tiket verifikasi pembayaran dobel, pending, VA gagal)
  - create_escalation_ticket (eskalasi manusia untuk penipuan, akun, & keluhan bebas lainnya)
"""

from __future__ import annotations

import copy
import re
from difflib import SequenceMatcher
from datetime import datetime
from typing import Any

INITIAL_DATABASE_LOGISTIK: dict[str, dict[str, Any]] = {
    "JNE8899": {
        "status": "IN_TRANSIT",
        "kurir": "JNE Reguler",
        "lokasi": "Hub Logistik Transit Jakarta Barat",
        "eta": "Hari ini sebelum 18:00 WIB",
        "eligible_refund": False,
        "catatan": "Paket sedang dalam perjalanan menuju alamat tujuan sesuai jadwal.",
    },
    "SICEPAT77": {
        "status": "LOST_IN_DELIVERY",
        "kurir": "SiCepat",
        "lokasi": "Gudang Sortir (Stuck > 7 hari)",
        "eta": "Terlambat / Hilang",
        "eligible_refund": True,
        "catatan": "Tidak ada pembaruan pemindaian selama lebih dari 7 hari kalender.",
    },
    "JNT1234": {
        "status": "DELIVERED",
        "kurir": "J&T Express",
        "lokasi": "Alamat Tujuan — Diterima oleh Budi (Keluarga)",
        "eta": "Sudah diterima (kemarin pukul 14:22 WIB)",
        "eligible_refund": False,
        "catatan": "Paket telah ditandai terkirim dengan bukti foto serah terima.",
    },
    "POS5566": {
        "status": "DELAYED_ELIGIBLE",
        "kurir": "Pos Indonesia",
        "lokasi": "Sentral Pengolahan Pos Bandung",
        "eta": "Melewati batas SLA (+5 hari keterlambatan)",
        "eligible_refund": True,
        "catatan": "Melewati batas jaminan pengiriman TokoCare sehingga layak refund.",
    },
    "SPX2026": {
        "status": "RETURN_TO_SENDER",
        "kurir": "SPX Express",
        "lokasi": "Gudang Penjual (Retur Gagal Kirim)",
        "eta": "Dikembalikan ke pengirim",
        "eligible_refund": True,
        "catatan": "Gagal kirim 3x (penerima tidak di lokasi), paket kembali ke penjual.",
    },
}

# Prefixes that are commonly currency, phone, unit, or metadata tokens — NOT tracking codes.
NON_TRACKING_PREFIXES = {
    "RP", "IDR", "USD", "EUR", "WA", "HP", "TEL", "OTP", "PIN", "CVV",
    "NO", "VA", "TRF", "KTP", "SIM", "NIK", "NPWP", "SKU", "QTY", "PCS",
    "KG", "GR", "MG", "ML", "CM", "MM", "KM", "GB", "TB", "MB", "KB",
    "RAM", "SSD", "HDD", "USB", "HDMI", "LED", "LCD", "PRO", "MAX", "MIN",
    "PLUS", "JAM", "TGL", "BLN", "THN", "RT", "RW", "LT", "COD", "BCA",
    "BNI", "BRI", "BSI", "OVO", "DANA", "GOPAY", "SLA", "CS", "RMA",
}

KNOWN_COURIER_PREFIXES = (
    "JNE", "JNT", "JT", "SICEPAT", "SC", "ANTERAJA", "SPX", "POS",
    "TIKI", "NINJA", "IDEXPRESS", "IDX", "LION", "WAHANA", "SAP",
    "REX", "FIRST", "JET", "GOJEK", "GOSEND", "GRAB", "SHOPEE",
)

TRACKING_CONTEXT_RE = re.compile(
    r"\b(resi|awb|lacak|tracking|kurir|ekspedisi|pengiriman|no\.?\s*resi|cek\s+paket)\b",
    flags=re.IGNORECASE,
)


def clone_default_database() -> dict[str, dict[str, Any]]:
    """Return a deep copy of the initial optional logistics database."""
    return copy.deepcopy(INITIAL_DATABASE_LOGISTIK)


def normalize_resi(raw_resi: str) -> str:
    """Normalize tracking number format by stripping whitespace and punctuation."""
    return re.sub(r"[^A-Za-z0-9]", "", raw_resi or "").upper()


def _is_plausible_tracking_code(
    token: str,
    user_query: str,
    database: dict[str, dict[str, Any]] | None = None,
) -> bool:
    """Decide whether an alphanumeric code actually looks like a shipping resi."""
    norm = normalize_resi(token)
    if not norm:
        return False

    if database and norm in database:
        return True

    prefix_match = re.match(r"^([A-Z]+)(\d+)$", norm)
    if not prefix_match:
        return False

    prefix, digits = prefix_match.group(1), prefix_match.group(2)
    if prefix in NON_TRACKING_PREFIXES:
        return False

    if prefix.startswith(KNOWN_COURIER_PREFIXES) and len(digits) >= 2:
        return True

    # Only accept generic alphanumeric tokens when the query mentions shipping/tracking context
    if TRACKING_CONTEXT_RE.search(user_query or "") and len(prefix) >= 2 and len(digits) >= 3:
        return True

    return False


def extract_resi_candidates(
    text: str,
    database: dict[str, dict[str, Any]] | None = None,
) -> list[str]:
    """Extract plausible shipping tracking codes while ignoring prices/OTP/units."""
    raw_candidates = re.findall(r"\b[A-Za-z]{2,12}\d{2,14}\b", text or "")
    seen: list[str] = []
    for item in raw_candidates:
        norm = item.upper()
        if norm in seen:
            continue
        if _is_plausible_tracking_code(norm, text, database=database):
            seen.append(norm)
    return seen


def _char_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a.upper(), b.upper()).ratio()


def reconcile_resi_with_query(
    llm_resi: str | None,
    user_query: str,
    database: dict[str, dict[str, Any]] | None = None,
) -> tuple[str | None, str | None]:
    """Cross-check LLM-extracted tracking number against verbatim user text."""
    query_candidates = extract_resi_candidates(user_query, database=database)
    if not llm_resi:
        if query_candidates:
            return (
                query_candidates[0],
                f"Kode resi '{query_candidates[0]}' terdeteksi verbatim pada keluhan pengguna.",
            )
        return None, None

    norm_llm = normalize_resi(llm_resi)
    if not norm_llm or norm_llm in {"NULL", "NONE", "NA"}:
        if query_candidates:
            return (
                query_candidates[0],
                f"Kode resi '{query_candidates[0]}' dipulihkan dari teks keluhan pengguna.",
            )
        return None, None

    if norm_llm in query_candidates:
        return norm_llm, None

    best_match = None
    best_score = 0.0
    for cand in query_candidates:
        score = _char_similarity(norm_llm, cand)
        if score > best_score:
            best_score = score
            best_match = cand

    if best_match and best_score >= 0.72:
        return (
            best_match,
            f"Normalisasi typo ekstraksi LLM: '{norm_llm}' → '{best_match}' (kemiripan {best_score:.0%}).",
        )

    # Reject obvious false positives like RP150000 or BCA1234
    if not _is_plausible_tracking_code(norm_llm, user_query, database=database):
        return None, None

    return norm_llm, None


def extract_amount_hint(text: str) -> str | None:
    """Extract rupiah amount mention from user message (e.g., Rp150.000)."""
    match = re.search(
        r"\b(?:rp\.?\s*)([\d\.]+(?:,\d+)?)\b",
        text or "",
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    raw = match.group(1).rstrip(".")
    if len(re.sub(r"\D", "", raw)) < 3:
        return None
    return f"Rp{raw}"


def extract_bank_hint(text: str) -> str | None:
    """Detect common Indonesian payment methods/banks mentioned in complaint."""
    banks = [
        "BCA", "BNI", "BRI", "BSI", "Mandiri", "CIMB", "Permata", "Danamon",
        "BTN", "Jago", "SeaBank", "GoPay", "OVO", "DANA", "ShopeePay",
        "LinkAja", "QRIS", "COD", "Kartu Kredit", "PayLater", "Virtual Account",
    ]
    for b in banks:
        if re.search(rf"\b{re.escape(b)}\b", text or "", flags=re.IGNORECASE):
            return b
    return None


def _make_id(prefix: str, suffix: str = "") -> str:
    tag = re.sub(r"[^A-Z0-9]", "", suffix.upper())[:10]
    stamp = datetime.now().strftime("%H%M%S")
    return f"{prefix}-{tag}-{stamp}" if tag else f"{prefix}-{stamp}"


def check_shipping(
    resi: str, database: dict[str, dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Lookup tracking number status in the optional logistics database."""
    db = database if database is not None else INITIAL_DATABASE_LOGISTIK
    norm_resi = normalize_resi(resi)
    if not norm_resi:
        return {
            "resi": "",
            "status": "NOT_FOUND",
            "eligible_refund": False,
            "pesan": "Nomor resi kosong atau tidak valid.",
        }

    record = db.get(norm_resi)
    if record is None:
        return {
            "resi": norm_resi,
            "status": "NOT_FOUND",
            "eligible_refund": False,
            "pesan": (
                f"Nomor resi {norm_resi} belum ditemukan dalam sistem pelacakan saat ini."
            ),
        }

    result = copy.deepcopy(record)
    result["resi"] = norm_resi
    return result


def process_refund(
    resi: str,
    reason: str = "",
    database: dict[str, dict[str, Any]] | None = None,
    refund_store: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute a deterministic refund approval if the tracking status allows it."""
    shipping = check_shipping(resi, database=database)
    norm_resi = shipping.get("resi") or normalize_resi(resi)

    if shipping.get("status") == "NOT_FOUND":
        return {
            "approved": False,
            "resi": norm_resi,
            "status_refund": "REJECTED_NOT_FOUND",
            "pesan": f"Refund otomatis belum dapat diproses karena resi {norm_resi} belum ditemukan.",
        }

    if not shipping.get("eligible_refund", False):
        return {
            "approved": False,
            "resi": norm_resi,
            "status_refund": "REJECTED_NOT_ELIGIBLE",
            "pesan": (
                f"Refund belum memenuhi syarat karena status paket adalah "
                f"{shipping.get('status')}."
            ),
        }

    if refund_store is not None and norm_resi in refund_store:
        existing = copy.deepcopy(refund_store[norm_resi])
        existing["already_processed"] = True
        return existing

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ticket_id = _make_id("RF", norm_resi)
    ticket = {
        "approved": True,
        "refund_id": ticket_id,
        "resi": norm_resi,
        "kurir": shipping.get("kurir", "-"),
        "status_paket": shipping.get("status"),
        "status_refund": "APPROVED_PROCESSING",
        "estimasi_dana": "1x24 jam ke metode pembayaran awal",
        "alasan": reason or shipping.get("catatan", "Memenuhi syarat kebijakan refund."),
        "dibuat_pada": timestamp,
        "already_processed": False,
    }
    if refund_store is not None:
        refund_store[norm_resi] = copy.deepcopy(ticket)
    return ticket


def initiate_return(
    summary: str,
    category: str = "barang_bermasalah",
    resi: str | None = None,
    ticket_store: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Open a return/refund (RMA) ticket for damaged, wrong, defective, or missing items."""
    norm_resi = normalize_resi(resi or "") or "MENYUSUL"
    ticket = {
        "ticket_id": _make_id("RMA", norm_resi if norm_resi != "MENYUSUL" else "RETUR"),
        "jenis_tiket": "RETUR_REFUND",
        "kategori": category,
        "resi": norm_resi,
        "ringkasan": summary[:220],
        "status": "AWAITING_EVIDENCE",
        "bukti_diperlukan": [
            "Foto kondisi barang & kemasan/label pengiriman",
            "Video unboxing utuh tanpa jeda (jika tersedia)",
            "Nomor pesanan / invoice transaksi",
        ],
        "sla": "Review mediasi maksimal 1x24 jam; pencairan dana 1-3 hari kerja setelah verifikasi",
        "dibuat_pada": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    if ticket_store is not None:
        ticket_store.append(copy.deepcopy(ticket))
    return ticket


def check_payment(
    summary: str,
    amount: str | None = None,
    method: str | None = None,
    ticket_store: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Register a payment verification/reconciliation ticket for ANY payment issue."""
    ticket = {
        "ticket_id": _make_id("PAY", method or "TRX"),
        "jenis_tiket": "VERIFIKASI_PEMBAYARAN",
        "kategori": "pembayaran",
        "metode_pembayaran": method or "Tidak disebutkan",
        "nominal_terdeteksi": amount or "Tidak disebutkan",
        "ringkasan": summary[:220],
        "status": "PENDING_RECONCILIATION",
        "bukti_diperlukan": [
            "Bukti transfer / tangkapan layar mutasi rekening",
            "Tanggal, jam, dan nomor referensi transaksi",
            "Nomor pesanan / Virtual Account yang digunakan",
        ],
        "sla": "Verifikasi maksimal 1x24 jam kerja; pengembalian dana dobel 1-3 hari kerja",
        "dibuat_pada": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    if ticket_store is not None:
        ticket_store.append(copy.deepcopy(ticket))
    return ticket


def create_escalation_ticket(
    resi: str | None,
    summary: str,
    category: str = "umum",
    priority: str = "NORMAL",
    ticket_store: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Create a human-agent escalation ticket for ANY complex, sensitive, or novel complaint."""
    norm_resi = normalize_resi(resi or "") or "TANPA-RESI"
    prio = priority.upper() if priority else "NORMAL"
    if prio not in {"RENDAH", "NORMAL", "TINGGI", "KRITIS"}:
        prio = "NORMAL"

    sla = (
        "Prioritas tinggi — maksimal 1-4 jam kerja"
        if prio in {"TINGGI", "KRITIS"}
        else "Maksimal 1x24 jam kerja"
    )
    ticket = {
        "ticket_id": _make_id("ESC", norm_resi if norm_resi != "TANPA-RESI" else category),
        "jenis_tiket": "ESKALASI_MANUSIA",
        "kategori": category,
        "prioritas": prio,
        "resi": norm_resi,
        "ringkasan": summary[:220],
        "status": "OPEN_ESCALATION",
        "sla": sla,
        "dibuat_pada": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    if ticket_store is not None:
        ticket_store.append(copy.deepcopy(ticket))
    return ticket


def parse_uploaded_database(df_records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Convert uploaded CSV/JSON rows into logistics DB dictionary format."""
    parsed: dict[str, dict[str, Any]] = {}
    for row in df_records:
        raw_resi = row.get("resi") or row.get("Resi") or row.get("tracking_number") or ""
        norm = normalize_resi(str(raw_resi))
        if not norm:
            continue
        elig_raw = row.get("eligible_refund", row.get("Layak Refund", False))
        if isinstance(elig_raw, str):
            eligible = elig_raw.strip().lower() in {"true", "1", "ya", "yes"}
        else:
            eligible = bool(elig_raw)
        parsed[norm] = {
            "status": str(row.get("status") or row.get("Status") or "IN_TRANSIT").strip().upper(),
            "kurir": str(row.get("kurir") or row.get("Kurir") or "Kurir").strip(),
            "lokasi": str(row.get("lokasi") or row.get("Lokasi") or "-").strip(),
            "eta": str(row.get("eta") or row.get("ETA") or "-").strip(),
            "eligible_refund": eligible,
            "catatan": str(row.get("catatan") or row.get("Catatan") or "").strip(),
        }
    return parsed
