"""Core ReAct Autonomous Agent for TokoCare AI Agent (Open-Domain E-Commerce).

Handles ALL possible customer complaints — NOT limited to the mock logistics JSON DB:
  1. GenAI Call #1 — Open-domain reasoning, sentiment, category, urgency & tool selection
  2. Deterministic Tool Execution — check_shipping / process_refund / initiate_return /
     check_payment / escalate_ticket / none (open-domain response)
  3. GenAI Call #2 — Grounded, empathetic Indonesian synthesis tailored to the exact case
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from config import COMPLAINT_PLAYBOOKS, DEFAULT_MODEL_ID
from tools import (
    INITIAL_DATABASE_LOGISTIK,
    check_payment,
    check_shipping,
    create_escalation_ticket,
    extract_amount_hint,
    extract_bank_hint,
    initiate_return,
    process_refund,
    reconcile_resi_with_query,
)

VALID_ACTIONS = {
    "check_shipping",
    "initiate_return",
    "check_payment",
    "escalate_ticket",
    "none",
}

SYSTEM_REASONING_PROMPT = """Anda adalah modul penalaran ReAct TokoCare AI Agent untuk SEMUA jenis komplain layanan pelanggan e-commerce.
Analisis keluhan pembeli (bebas, tidak dibatasi daftar tertentu) dan pilih TEPAT SATU action:

1. "check_shipping": HANYA jika ada nomor resi/tracking pengiriman (contoh: JNE8899, SICEPAT77, ANTERAJA9999, JNT1234). Isi "action_input" dengan nomor resi persis.
2. "initiate_return": jika barang sudah sampai tapi rusak, pecah, cacat, salah kirim, kurang, palsu ringan, atau kedaluwarsa (tanpa nomor resi) dan pembeli ingin retur/refund. Isi "action_input" dengan ringkasan masalah barang.
3. "check_payment": jika keluhan terkait pembayaran (transfer dobel, saldo terpotong tapi belum lunas, VA gagal, error e-wallet/kartu, tagihan salah). Isi "action_input" dengan ringkasan masalah pembayaran.
4. "escalate_ticket": jika ada indikasi darurat/keamanan/penipuan berat (akun diretas, transaksi mencurigakan, paket kosong berisi batu, penjual memblokir, ancaman hukum) ATAU pembeli meminta bicara dengan agen manusia. Isi "action_input" dengan ringkasan kasus.
5. "none": untuk pertanyaan umum, kebijakan refund, voucher/promo gagal, cara belanja, sapaan, atau keluhan ringan lainnya yang tidak memerlukan tiket baru. Isi "action_input" dengan null.

ATURAN OUTPUT: JANGAN menjawab keluhan pembeli di tahap ini. Balas HANYA dengan 1 objek JSON valid tanpa teks tambahan di luar JSON.

Contoh 1:
User: "Paket saya no resi JNE8899 telat, minta refund!"
{"thought": "Ada nomor resi JNE8899 sehingga saya wajib mengecek pengiriman.", "category": "pengiriman", "sentiment": "kecewa", "urgency": "sedang", "wants_refund": true, "action": "check_shipping", "action_input": "JNE8899"}

Contoh 2:
User: "Gelas yang saya beli pecah pas sampai, penjual cuek, mau retur."
{"thought": "Keluhan barang rusak setelah diterima, perlu membuka tiket retur (RMA).", "category": "barang_rusak", "sentiment": "marah", "urgency": "tinggi", "wants_refund": true, "action": "initiate_return", "action_input": "Gelas pecah saat sampai dan penjual tidak merespons"}

Contoh 3:
User: "Saya transfer dua kali lewat BCA Rp250000 tapi status masih belum bayar."
{"thought": "Keluhan pembayaran ganda yang perlu verifikasi/rekonsiliasi.", "category": "pembayaran_ganda", "sentiment": "kecewa", "urgency": "tinggi", "wants_refund": true, "action": "check_payment", "action_input": "Transfer ganda BCA Rp250000 status belum dibayar"}

Contoh 4:
User: "Akun saya tiba-tiba logout dan ada transaksi mencurigakan!"
{"thought": "Kasus keamanan akun darurat, harus segera dieskalasi ke tim manusia.", "category": "keamanan_akun", "sentiment": "marah", "urgency": "kritis", "wants_refund": false, "action": "escalate_ticket", "action_input": "Akun logout sendiri dan ada transaksi mencurigakan"}

Contoh 5:
User: "Kenapa voucher gratis ongkir saya tidak bisa dipakai waktu checkout?"
{"thought": "Pertanyaan kendala promo/voucher yang dapat dijawab langsung.", "category": "promo_voucher", "sentiment": "netral", "urgency": "rendah", "wants_refund": false, "action": "none", "action_input": null}"""

SYSTEM_SYNTHESIS_PROMPT = (
    "Anda adalah asisten Customer Care TokoCare yang ramah, santun, empatik, dan solutif. "
    "Jawab dalam Bahasa Indonesia yang alami, jelas, dan ringkas (2-3 paragraf pendek atau poin singkat). "
    "Patuhi HANYA fakta yang tertulis pada bagian Konteks Sistem dan pesan pembeli. "
    "JANGAN mengarang nomor resi, status database, nominal, atau kode variabel teknis."
)


def _detect_refund_request(query: str) -> bool:
    pattern = (
        r"\b(refund|kembali(?:kan)?\s+dana|kembali(?:kan)?\s+uang|"
        r"uang\s+kembali|balikin\s+uang|klaim\s+dana|ganti\s+rugi)\b"
    )
    return bool(re.search(pattern, query or "", flags=re.IGNORECASE))


def _is_definitional_question(query: str) -> bool:
    """Detect conceptual/definition questions (e.g. 'apa itu tiket eskalasi?')."""
    return bool(
        re.search(
            r"\b(apa\s+itu|apa\s+maksud(?:nya)?|apa\s+arti(?:nya)?|arti\s+dari|"
            r"maksudnya|pengertian|definisi|bedanya|apa\s+bedanya|fungsi\s+dari|"
            r"what\s+is|what\s+does\s+.+\s+mean)\b",
            query or "",
            flags=re.IGNORECASE,
        )
    )


def _match_playbook_key(user_query: str, category: str) -> str | None:
    """Return the best matching playbook key, or None for completely open/novel questions."""
    q_lower = (user_query or "").lower()
    combined = f"{category} {user_query}".lower()

    # Check conceptual/ticket-explanation questions FIRST so 'apa itu tiket eskalasi'
    # never falls into cancellation/warranty or creates a spurious ticket.
    if _is_definitional_question(user_query) and any(
        k in q_lower
        for k in [
            "tiket", "eskalasi", "esc", "rma", "retur", "sla", "pay-", "rf-",
            "refund", "verifikasi", "mediasi", "rekening bersama",
        ]
    ):
        return "tiket_layanan"

    if any(
        k in combined
        for k in [
            "hack", "bobol", "diretas", "retas", "logout", "otp", "pin",
            "password", "kata sandi", "diblokir", "blokir akun", "mencurigakan",
            "keamanan", "login",
        ]
    ):
        return "akun_keamanan"
    if any(
        k in combined
        for k in [
            "penipuan", "nipu", "tipu", "scam", "kardus kosong", "paket kosong",
            "berisi batu", "isi batu", "palsu", "kw", "memblokir chat", "blokir chat",
            "laporkan polisi", "hukum", "somasi", "sengketa",
        ]
    ):
        return "penipuan_sengketa"
    if any(
        k in combined
        for k in [
            "transfer", "pembayaran", "bayar", "dobel", "ganda", "terpotong",
            "saldo", "virtual account", "bca", "bni", "bri", "bsi", "mandiri",
            "gopay", "ovo", "dana", "shopeepay", "qris", "kartu kredit", "paylater",
            "tagihan", "va ", "lunas",
        ]
    ):
        return "pembayaran"
    if any(
        k in combined
        for k in [
            "rusak", "pecah", "penyok", "cacat", "retak", "sobek", "bocor",
            "salah kirim", "salah barang", "salah warna", "salah ukuran",
            "kurang", "tidak lengkap", "hilang isi", "kedaluwarsa", "kadaluarsa",
            "expired", "basi", "retur", "tukar barang", "tidak sesuai", "beda foto",
        ]
    ):
        return "barang_bermasalah"
    if any(
        k in combined
        for k in ["voucher", "promo", "diskon", "cashback", "kupon", "gratis ongkir", "ongkir gratis"]
    ):
        return "promo_voucher"
    if any(
        k in combined
        for k in ["batal", "pembatalan", "cancel", "sepihak", "ubah alamat", "ganti alamat"]
    ):
        return "pembatalan_pesanan"
    if any(
        k in combined
        for k in ["garansi", "faktur", "invoice", "pajak", "npwp"]
    ):
        return "garansi_faktur"
    if any(
        k in q_lower
        for k in ["tiket eskalasi", "tiket rma", "tiket retur", "tiket pembayaran", "apa itu sla"]
    ):
        return "tiket_layanan"
    return None


def _build_synthesis_instruction(
    tool_name: str,
    tool_result: dict[str, Any] | None,
    followup_tool_result: dict[str, Any] | None,
    user_query: str,
    category: str,
) -> str:
    """Build a crisp, case-specific grounding prompt tailored for 1.5B LLMs."""
    if tool_name == "check_shipping" and tool_result is not None:
        status = tool_result.get("status", "")
        resi = tool_result.get("resi", "-")
        kurir = tool_result.get("kurir", "-")
        lokasi = tool_result.get("lokasi", "-")
        eta = tool_result.get("eta", "-")
        catatan = tool_result.get("catatan", "")

        if status == "IN_TRANSIT":
            return (
                f"Konteks Sistem (SUDAH DICEK):\n"
                f"- Nomor Resi: {resi}\n"
                f"- Kurir: {kurir}\n"
                f"- Status: Masih dalam perjalanan (IN_TRANSIT)\n"
                f"- Lokasi Terakhir: {lokasi}\n"
                f"- Estimasi Tiba (ETA): {eta}\n"
                f"- Kelayakan Refund Saat Ini: Belum dapat diproses\n\n"
                "Tugas:\n"
                "1. Sampaikan maaf dengan empatik atas kekhawatiran pelanggan.\n"
                f"2. Sebutkan secara persis bahwa paket resi {resi} ({kurir}) masih dalam perjalanan di {lokasi} dengan ETA \"{eta}\".\n"
                "3. Jelaskan dengan sopan bahwa refund belum dapat diproses saat ini karena paket masih aktif dalam perjalanan.\n"
                f"4. Arahkan pelanggan menunggu hingga \"{eta}\", lalu hubungi kembali jika belum tiba."
            )

        if status in {"LOST_IN_DELIVERY", "DELAYED_ELIGIBLE", "RETURN_TO_SENDER"}:
            if followup_tool_result and followup_tool_result.get("approved"):
                rf_id = followup_tool_result.get("refund_id", "-")
                rf_eta = followup_tool_result.get("estimasi_dana", "1x24 jam ke metode pembayaran awal")
                return (
                    f"Konteks Sistem (SUDAH DICEK & REFUND DISETUJUI):\n"
                    f"- Nomor Resi: {resi}\n"
                    f"- Kurir: {kurir}\n"
                    f"- Status Paket: {status} ({lokasi})\n"
                    f"- Keterangan: {catatan or eta}\n"
                    f"- Status Refund: DISETUJUI OTOMATIS (ID Refund: {rf_id})\n"
                    f"- Estimasi Dana: {rf_eta}\n\n"
                    "Tugas:\n"
                    "1. Sampaikan permohonan maaf yang tulus atas kendala pengiriman tersebut.\n"
                    f"2. Jelaskan kondisi paket resi {resi} ({kurir}) di {lokasi}.\n"
                    f"3. Tegaskan bahwa klaim refund TELAH DISETUJUI otomatis dengan ID `{rf_id}` dan dana dikembalikan dalam {rf_eta}.\n"
                    "4. Jangan meminta pelanggan menunggu ETA pengiriman."
                )
            return (
                f"Konteks Sistem (SUDAH DICEK):\n"
                f"- Nomor Resi: {resi}\n"
                f"- Kurir: {kurir}\n"
                f"- Status Paket: {status} ({lokasi})\n"
                f"- Keterangan: {catatan or eta}\n"
                f"- Kelayakan Refund: YA (memenuhi syarat refund otomatis)\n\n"
                "Tugas:\n"
                "1. Sampaikan maaf dan jelaskan kondisi paket secara transparan.\n"
                "2. Informasikan bahwa paket memenuhi syarat refund otomatis dan tawarkan untuk langsung memprosesnya."
            )

        if status == "DELIVERED":
            return (
                f"Konteks Sistem (SUDAH DICEK):\n"
                f"- Nomor Resi: {resi}\n"
                f"- Kurir: {kurir}\n"
                f"- Status Paket: Sudah diterima (DELIVERED)\n"
                f"- Lokasi / Penerima: {lokasi}\n"
                f"- Waktu Terima: {eta}\n"
                f"- Catatan: {catatan}\n\n"
                "Tugas:\n"
                f"1. Sampaikan dengan sopan bahwa paket resi {resi} ({kurir}) tercatat sudah diterima ({lokasi}, {eta}).\n"
                "2. Sebutkan adanya bukti foto serah terima jika ada.\n"
                "3. Jika pelanggan belum menerima paket, sarankan konfirmasi dengan keluarga/tetangga/keamanan setempat atau hubungi kembali untuk eskalasi investigasi."
            )

        return (
            f"Konteks Sistem (SUDAH DICEK):\n"
            f"- Nomor Resi: {resi}\n"
            f"- Status: TIDAK DITEMUKAN di sistem pelacakan saat ini\n\n"
            "Tugas:\n"
            f"1. Sampaikan dengan ramah bahwa nomor resi {resi} belum ditemukan di sistem pelacakan TokoCare saat ini.\n"
            "2. Sarankan memeriksa kembali ejaan huruf dan angka pada nomor resi, atau menunggu sinkronisasi data dari pihak ekspedisi.\n"
            "3. Jika paket mengalami masalah lain (rusak/salah/terlambat lama), tawarkan untuk membantu eskalasi atau retur bila pelanggan mengirimkan detail pesanan & bukti.\n"
            "4. Jangan meminta pelanggan menunggu ETA pengiriman."
        )

    if tool_name == "initiate_return" and tool_result is not None:
        bukti = "\n".join(f"  * {b}" for b in tool_result.get("bukti_diperlukan", []))
        return (
            f"Konteks Sistem (TIKET RETUR/RMA TELAH DIBUAT):\n"
            f"- ID Tiket: {tool_result.get('ticket_id')}\n"
            f"- Kategori: {tool_result.get('kategori')}\n"
            f"- Ringkasan: {tool_result.get('ringkasan')}\n"
            f"- SLA: {tool_result.get('sla')}\n"
            f"- Bukti yang perlu disiapkan:\n{bukti}\n\n"
            "Tugas:\n"
            "1. Sampaikan permohonan maaf tulus atas kondisi barang/kendala yang dialami pelanggan (sebutkan masalah spesifik dari pesan pembeli).\n"
            f"2. Informasikan bahwa tiket retur/refund `{tool_result.get('ticket_id')}` telah dibuat.\n"
            "3. Jelaskan bukti singkat yang perlu disiapkan dan ingatkan agar TIDAK menekan tombol 'Pesanan Selesai'.\n"
            f"4. Sebutkan SLA: {tool_result.get('sla')}.\n"
            "5. Jangan mengaku sudah mengecek nomor resi/database logistik."
        )

    if tool_name == "check_payment" and tool_result is not None:
        bukti = "\n".join(f"  * {b}" for b in tool_result.get("bukti_diperlukan", []))
        return (
            f"Konteks Sistem (TIKET VERIFIKASI PEMBAYARAN TELAH DIBUAT):\n"
            f"- ID Tiket: {tool_result.get('ticket_id')}\n"
            f"- Metode Pembayaran: {tool_result.get('metode_pembayaran')}\n"
            f"- Nominal Terdeteksi: {tool_result.get('nominal_terdeteksi')}\n"
            f"- SLA: {tool_result.get('sla')}\n"
            f"- Bukti yang perlu disiapkan:\n{bukti}\n\n"
            "Tugas:\n"
            "1. Tenangkan pelanggan dan sampaikan maaf atas kendala pembayaran tersebut.\n"
            f"2. WAJIB sebutkan ID tiket verifikasi pembayaran `{tool_result.get('ticket_id')}` beserta metode ({tool_result.get('metode_pembayaran')}) dan nominal ({tool_result.get('nominal_terdeteksi')}).\n"
            "3. Sebutkan bukti transfer/mutasi yang perlu dikirimkan dan ingatkan pembeli agar TIDAK melakukan transfer ulang.\n"
            f"4. Sebutkan SLA: {tool_result.get('sla')}.\n"
            "5. Jangan menyebut status resi atau mengatakan 'resi tidak ditemukan'."
        )

    if tool_name == "escalate_ticket" and tool_result is not None:
        pb_key = _match_playbook_key(user_query, category)
        pb = COMPLAINT_PLAYBOOKS.get(pb_key) if pb_key else None
        if pb:
            langkah = "\n".join(f"  * {l}" for l in pb["langkah"])
            guide_block = f"- Panduan Keamanan/Penanganan ({pb['judul']}):\n{langkah}\n"
        else:
            guide_block = ""
        return (
            f"Konteks Sistem (TIKET ESKALASI PRIORITAS TELAH DIBUAT):\n"
            f"- ID Tiket: {tool_result.get('ticket_id')}\n"
            f"- Prioritas: {tool_result.get('prioritas')}\n"
            f"- Kategori: {tool_result.get('kategori')}\n"
            f"- SLA: {tool_result.get('sla')}\n"
            f"{guide_block}\n"
            "Tugas:\n"
            "1. Sampaikan empati yang mendalam dan tanggapi keseriusan keluhan pelanggan secara spesifik.\n"
            f"2. Tegaskan bahwa tiket eskalasi `{tool_result.get('ticket_id')}` (Prioritas: {tool_result.get('prioritas')}) telah dibuat untuk tim spesialis manusia.\n"
            "3. Cantumkan langkah penting yang relevan secara singkat.\n"
            f"4. Sebutkan SLA: {tool_result.get('sla')}.\n"
            "5. Jangan menyebut 'resi tidak ditemukan'."
        )

    # Open-domain general complaint / question / promo / novel issue (tool_name == "none")
    pb_key = _match_playbook_key(user_query, category)
    if pb_key and pb_key in COMPLAINT_PLAYBOOKS:
        pb = COMPLAINT_PLAYBOOKS[pb_key]
        langkah = "\n".join(f"  * {l}" for l in pb["langkah"])
        return (
            f"Konteks Layanan TokoCare ({pb['judul']}):\n"
            f"{langkah}\n"
            f"- Catatan/SLA: {pb['sla']}\n\n"
            "Tugas:\n"
            "1. Jawab langsung pertanyaan TERBARU pembeli di atas menggunakan informasi yang relevan di bagian Konteks Layanan TokoCare.\n"
            "2. Sampaikan dengan bahasa yang ramah, jelas, dan mudah dipahami pelanggan awam.\n"
            "3. JANGAN mengulangi jawaban topik lain sebelumnya dan JANGAN mengatakan 'nomor resi tidak ditemukan'."
        )

    # Completely open/unmatched question: DO NOT inject unrelated cancellation/warranty rules!
    return (
        "Konteks: Pertanyaan atau keluhan umum pelanggan (tidak ada pengecekan resi maupun tiket baru).\n\n"
        "Tugas:\n"
        "1. Jawab langsung dan spesifik sesuai isi PESAN PEMBELI TERBARU di atas.\n"
        "2. Sampaikan dengan ramah, jelas, dan praktis sebagai Customer Care TokoCare.\n"
        "3. Jika pelanggan membutuhkan pengecekan pesanan/resi atau ingin membuat laporan resmi, tawarkan bantuan lebih lanjut.\n"
        "4. JANGAN membahas pembatalan/garansi/faktur/resi tidak ditemukan kecuali memang ditanyakan oleh pembeli."
    )


@dataclass
class AgentResult:
    user_query: str
    backend_name: str
    reasoning_raw: str
    parsed_reasoning: dict[str, Any]
    tool_name: str
    tool_input: str | None
    tool_note: str | None
    tool_result: dict[str, Any] | None
    followup_tool_name: str | None = None
    followup_tool_result: dict[str, Any] | None = None
    final_response: str = ""
    reasoning_latency_ms: float = 0.0
    synthesis_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    json_parse_ok: bool = True


def _extract_json_object(raw_text: str) -> tuple[dict[str, Any], bool]:
    """Robustly parse a JSON object out of LLM output."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj, True
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        candidate = re.sub(r",\s*}", "}", match.group(0))
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj, True
        except json.JSONDecodeError:
            pass

    return {
        "thought": f"Fallback parser digunakan untuk respons LLM: {raw_text[:180]}",
        "category": "umum",
        "sentiment": "netral",
        "urgency": "sedang",
        "wants_refund": "refund" in raw_text.lower(),
        "action": "none",
        "action_input": None,
    }, False


class BaseLLMBackend:
    """Interface for LLM inference backends."""

    name: str = "base"

    def chat(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 384,
        temperature: float = 0.2,
    ) -> tuple[str, int, int]:
        raise NotImplementedError

    def tokenize(self, text: str) -> list[dict[str, Any]]:
        raise NotImplementedError

    def vocab_size(self) -> int | None:
        return None


class LocalQwenBackend(BaseLLMBackend):
    """Local Hugging Face Transformers backend for Qwen/Qwen2.5-1.5B-Instruct."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, prefer_gpu: bool = True):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.torch = torch

        use_cuda = prefer_gpu and torch.cuda.is_available()
        use_mps = (
            prefer_gpu
            and not use_cuda
            and hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        )

        if use_cuda:
            self.device = "cuda"
            dtype = torch.float16
        elif use_mps:
            self.device = "mps"
            dtype = torch.float16
        else:
            self.device = "cpu"
            dtype = torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)

        load_kwargs: dict[str, Any] = {}
        if use_cuda:
            load_kwargs["device_map"] = "auto"

        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=dtype,
                **load_kwargs,
            )
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=dtype,
                **load_kwargs,
            )

        if not use_cuda:
            self.model = self.model.to(self.device)
        self.model.eval()

        device_label = (
            f"CUDA ({torch.cuda.get_device_name(0)})"
            if use_cuda
            else self.device.upper()
        )
        self.name = f"Local {model_id} · {device_label}"
        self.device_label = device_label
        self.dtype_label = str(dtype).replace("torch.", "")

    def chat(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 384,
        temperature: float = 0.2,
    ) -> tuple[str, int, int]:
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        prompt_len = int(inputs.input_ids.shape[1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "pad_token_id": self.tokenizer.eos_token_id,
            "repetition_penalty": 1.05,
        }
        if temperature > 0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = 0.9
        else:
            gen_kwargs["do_sample"] = False

        with self.torch.inference_mode():
            outputs = self.model.generate(**inputs, **gen_kwargs)

        gen_ids = outputs[0][prompt_len:]
        completion_len = int(gen_ids.shape[0])
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return text, prompt_len, completion_len

    def tokenize(self, text: str) -> list[dict[str, Any]]:
        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        raw_tokens = self.tokenizer.convert_ids_to_tokens(token_ids)
        rows: list[dict[str, Any]] = []
        for idx, (tid, raw_tok) in enumerate(zip(token_ids, raw_tokens), 1):
            decoded = self.tokenizer.decode([tid])
            rows.append(
                {
                    "No": idx,
                    "Subword Token": decoded,
                    "Raw BPE": raw_tok,
                    "Token ID": int(tid),
                    "Bytes": len(decoded.encode("utf-8")),
                }
            )
        return rows

    def vocab_size(self) -> int:
        return int(len(self.tokenizer))


class RemoteOpenAICompatBackend(BaseLLMBackend):
    """Lightweight OpenAI-compatible HTTP backend (ideal for Streamlit Cloud free tier)."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://router.huggingface.co/v1",
        model_id: str = DEFAULT_MODEL_ID,
        timeout: int = 60,
    ):
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.model_id = model_id.strip()
        self.timeout = timeout
        self.name = f"Remote API · {self.model_id}"

    def chat(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 384,
        temperature: float = 0.2,
    ) -> tuple[str, int, int]:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model_id,
            "messages": messages,
            "max_tokens": int(max_new_tokens),
            "temperature": float(temperature),
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"HTTP {exc.code} dari Remote API: {body}") from exc

        text = data["choices"][0]["message"]["content"].strip()
        usage = data.get("usage", {})
        return (
            text,
            int(usage.get("prompt_tokens", 0)),
            int(usage.get("completion_tokens", 0)),
        )

    def tokenize(self, text: str) -> list[dict[str, Any]]:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        raw_tokens = tokenizer.convert_ids_to_tokens(token_ids)
        rows = []
        for idx, (tid, raw_tok) in enumerate(zip(token_ids, raw_tokens), 1):
            decoded = tokenizer.decode([tid])
            rows.append(
                {
                    "No": idx,
                    "Subword Token": decoded,
                    "Raw BPE": raw_tok,
                    "Token ID": int(tid),
                    "Bytes": len(decoded.encode("utf-8")),
                }
            )
        return rows


class TokoCareAgent:
    """Open-domain Autonomous E-Commerce Support Agent using the ReAct framework."""

    def __init__(self, backend: BaseLLMBackend):
        self.backend = backend

    def run(
        self,
        user_query: str,
        history: list[dict[str, str]] | None = None,
        database: dict[str, dict[str, Any]] | None = None,
        refund_store: dict[str, dict[str, Any]] | None = None,
        ticket_store: list[dict[str, Any]] | None = None,
        synthesis_temperature: float = 0.35,
        max_new_tokens: int = 420,
    ) -> AgentResult:
        t_start = time.perf_counter()
        db = database if database is not None else INITIAL_DATABASE_LOGISTIK

        # Only pass brief previous-topic context for explicit contextual follow-ups
        # (e.g. "terus berapa lama?", "yang tadi gimana?"). Never inject it on
        # standalone or definitional questions ('apa itu tiket eskalasi?'), because
        # small 1.5B models anchor on the previous topic and repeat the old answer.
        prev_user_msgs = [
            m.get("content", "").strip()
            for m in (history or [])
            if m.get("role") == "user" and m.get("content", "").strip()
        ]
        is_contextual_followup = bool(
            prev_user_msgs
            and not _is_definitional_question(user_query)
            and re.search(
                r"\b(tadi|tersebut|itu\s+gimana|terus|lalu|lanjut|selanjutnya|kalau\s+begitu|kalo\s+gitu|berapa\s+lama)\b",
                user_query,
                flags=re.IGNORECASE,
            )
            and len(user_query.split()) <= 10
        )
        prev_topic_note = prev_user_msgs[-1][:140] if is_contextual_followup else ""

        # ------------------------------------------------------------------
        # FASE 1: Open-Domain Reasoning & Tool Selection (GenAI Call #1)
        # ------------------------------------------------------------------
        step1_messages = [
            {"role": "system", "content": SYSTEM_REASONING_PROMPT},
            {"role": "user", "content": user_query},
        ]

        t1 = time.perf_counter()
        reasoning_raw, p1, c1 = self.backend.chat(
            step1_messages,
            max_new_tokens=220,
            temperature=0.0,
        )
        t1_ms = (time.perf_counter() - t1) * 1000.0

        parsed, parse_ok = _extract_json_object(reasoning_raw)
        action = str(parsed.get("action") or "none").strip().lower()
        if action not in VALID_ACTIONS:
            action = "none"

        raw_input = parsed.get("action_input")
        raw_input_str = None if raw_input in (None, "null", "None", "") else str(raw_input)
        category = str(parsed.get("category") or "umum").strip()
        urgency = str(parsed.get("urgency") or "sedang").strip().lower()
        wants_refund = bool(parsed.get("wants_refund")) or _detect_refund_request(user_query)

        # ------------------------------------------------------------------
        # FASE 2: Deterministic Tool Execution (with Open-Domain Support)
        # ------------------------------------------------------------------
        tool_name = action
        tool_input: str | None = raw_input_str
        tool_note: str | None = None
        tool_result: dict[str, Any] | None = None
        followup_tool_name: str | None = None
        followup_tool_result: dict[str, Any] | None = None

        # Guardrail only fires on GENUINE shipping/tracking codes (ignores Rp/BCA/OTP/etc.)
        reconciled_resi, resi_note = reconcile_resi_with_query(
            raw_input_str if action == "check_shipping" else None,
            user_query,
            database=db,
        )

        if tool_name == "check_shipping":
            if reconciled_resi:
                tool_input = reconciled_resi
                tool_note = resi_note
                tool_result = check_shipping(reconciled_resi, database=db)
            else:
                # No genuine tracking code found — gracefully reroute based on complaint domain
                pb_key = _match_playbook_key(user_query, category)
                if pb_key == "barang_bermasalah":
                    tool_name = "initiate_return"
                    tool_note = "Tidak ada resi valid; dialihkan ke tiket retur/RMA."
                elif pb_key == "pembayaran":
                    tool_name = "check_payment"
                    tool_note = "Tidak ada resi valid; dialihkan ke verifikasi pembayaran."
                elif pb_key in {"akun_keamanan", "penipuan_sengketa"}:
                    tool_name = "escalate_ticket"
                    tool_note = "Tidak ada resi valid; dialihkan ke eskalasi prioritas."
                else:
                    tool_name = "none"
                    tool_input = None
                    tool_note = "Tidak ada resi valid; ditangani sebagai komplain/pertanyaan terbuka."
        elif reconciled_resi and tool_name in {"none", "escalate_ticket", "initiate_return"}:
            prev_action = tool_name
            tool_name = "check_shipping"
            tool_input = reconciled_resi
            tool_note = (
                f"Policy guardrail: {prev_action} dialihkan ke check_shipping "
                f"karena resi '{reconciled_resi}' terdeteksi pada keluhan."
            )
            if resi_note:
                tool_note += f" ({resi_note})"
            tool_result = check_shipping(reconciled_resi, database=db)

        # Conceptual/definitional questions ('apa itu tiket eskalasi?') should explain,
        # NOT open a new ticket.
        if _is_definitional_question(user_query) and not reconciled_resi:
            tool_name = "none"
            tool_input = None
            tool_note = "Pertanyaan penjelasan/definisi; dijawab langsung tanpa membuat tiket baru."

        # Upgrade severe fraud/security/empty-box cases to priority human escalation
        pb_key = _match_playbook_key(user_query, category)
        severe_escalation_cues = (
            "darurat", "logout", "diretas", "bobol", "mencurigakan",
            "kardus kosong", "paket kosong", "berisi batu", "isi batu",
            "memblokir chat", "blokir chat", "penipuan", "scam",
        )
        if tool_name in {"none", "initiate_return"} and pb_key in {
            "akun_keamanan",
            "penipuan_sengketa",
        } and any(k in user_query.lower() for k in severe_escalation_cues):
            prev_action = tool_name
            tool_name = "escalate_ticket"
            category = "dugaan_penipuan" if pb_key == "penipuan_sengketa" else "keamanan_akun"
            tool_input = raw_input_str or user_query[:180]
            tool_note = (
                f"Guardrail prioritas: {prev_action} ditingkatkan ke escalate_ticket "
                f"karena terdeteksi indikasi '{category}'."
            )

        # Execute selected non-shipping open-domain tool
        if tool_name == "initiate_return":
            summary = raw_input_str or user_query[:200]
            tool_input = summary
            tool_result = initiate_return(
                summary=summary,
                category=category or "barang_bermasalah",
                resi=reconciled_resi,
                ticket_store=ticket_store,
            )
        elif tool_name == "check_payment":
            summary = raw_input_str or user_query[:200]
            tool_input = summary
            tool_result = check_payment(
                summary=summary,
                amount=extract_amount_hint(user_query),
                method=extract_bank_hint(user_query),
                ticket_store=ticket_store,
            )
        elif tool_name == "escalate_ticket":
            summary = raw_input_str or user_query[:200]
            tool_input = summary
            pb_key = _match_playbook_key(user_query, category)
            priority = (
                "TINGGI"
                if pb_key in {"akun_keamanan", "penipuan_sengketa"} or urgency in {"tinggi", "kritis"}
                else "NORMAL"
            )
            tool_result = create_escalation_ticket(
                resi=reconciled_resi,
                summary=summary,
                category=category or pb_key,
                priority=priority,
                ticket_store=ticket_store,
            )

        # Follow-up automatic refund approval when eligible shipping case requests refund
        if (
            tool_name == "check_shipping"
            and tool_result
            and tool_result.get("eligible_refund") is True
            and wants_refund
        ):
            followup_tool_name = "process_refund"
            followup_tool_result = process_refund(
                resi=tool_result["resi"],
                reason=parsed.get("thought") or user_query[:180],
                database=db,
                refund_store=refund_store,
            )

        # ------------------------------------------------------------------
        # FASE 3: Grounded, Empathetic Synthesis (GenAI Call #2)
        # ------------------------------------------------------------------
        status_instruction = _build_synthesis_instruction(
            tool_name=tool_name,
            tool_result=tool_result,
            followup_tool_result=followup_tool_result,
            user_query=user_query,
            category=category,
        )
        topic_line = (
            f"Referensi topik sebelumnya (opsional, abaikan bila pesan terbaru berbeda topik): \"{prev_topic_note}\"\n"
            if prev_topic_note
            else ""
        )
        synthesis_user_prompt = (
            f"{topic_line}"
            f"Pesan Pembeli TERBARU: \"{user_query}\"\n"
            f"Kategori: {category} | Sentimen: {parsed.get('sentiment', 'netral')} | Urgensi: {urgency}\n\n"
            f"{status_instruction}\n\n"
            "Tuliskan respons akhir Customer Care TokoCare yang menjawab PESAN PEMBELI TERBARU sekarang:"
        )

        step2_messages = [
            {"role": "system", "content": SYSTEM_SYNTHESIS_PROMPT},
            {"role": "user", "content": synthesis_user_prompt},
        ]

        t2 = time.perf_counter()
        final_response, p2, c2 = self.backend.chat(
            step2_messages,
            max_new_tokens=max_new_tokens,
            temperature=synthesis_temperature,
        )
        t2_ms = (time.perf_counter() - t2) * 1000.0

        # Ensure generated ticket/refund ID is always surfaced verbatim in final text
        ticket_id = (
            (followup_tool_result or {}).get("refund_id")
            or (tool_result or {}).get("ticket_id")
        )
        if ticket_id and ticket_id.lower() not in final_response.lower():
            sla = (
                (followup_tool_result or {}).get("estimasi_dana")
                or (tool_result or {}).get("sla")
            )
            label = "ID Refund" if followup_tool_result else "ID Tiket"
            suffix = f"\n\n**{label}:** `{ticket_id}`"
            if sla:
                suffix += f" · Estimasi/SLA: {sla}"
            final_response = final_response.rstrip() + suffix

        total_ms = (time.perf_counter() - t_start) * 1000.0

        return AgentResult(
            user_query=user_query,
            backend_name=self.backend.name,
            reasoning_raw=reasoning_raw,
            parsed_reasoning={
                **parsed,
                "category": category,
                "urgency": urgency,
                "action": tool_name,
                "action_input": tool_input,
                "wants_refund": wants_refund,
            },
            tool_name=tool_name,
            tool_input=tool_input,
            tool_note=tool_note,
            tool_result=tool_result,
            followup_tool_name=followup_tool_name,
            followup_tool_result=followup_tool_result,
            final_response=final_response,
            reasoning_latency_ms=round(t1_ms, 1),
            synthesis_latency_ms=round(t2_ms, 1),
            total_latency_ms=round(total_ms, 1),
            prompt_tokens=p1 + p2,
            completion_tokens=c1 + c2,
            json_parse_ok=parse_ok,
        )
