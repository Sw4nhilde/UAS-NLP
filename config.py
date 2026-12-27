"""Konfigurasi utama TokoCare AI Agent (Open-Domain E-Commerce Support)."""

from typing import Any

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

DEFAULT_SAMPLE_TOKENIZATION_TEXT = (
    "Paket saya no resi JNE8899 belum sampai sejak kemarin, "
    "tolong bantu ajukan refund ya!"
)

# Skenario evaluasi mencakup kasus logistik inti UTS + komplain terbuka di luar DB resi
DEFAULT_SCENARIOS = [
    {
        "id": "kasus_a",
        "label": "Kasus A — Paket Aktif (JNE8899)",
        "group": "core",
        "query": (
            "Paket saya no resi JNE8899 belum sampai sejak kemarin, "
            "tolong bantu ajukan refund ya!"
        ),
        "expected_action": "check_shipping",
        "expected_resi": "JNE8899",
        "expected_status": "IN_TRANSIT",
        "expected_refund": False,
    },
    {
        "id": "kasus_b",
        "label": "Kasus B — Paket Hilang (SICEPAT77)",
        "group": "core",
        "query": (
            "Min barang saya resi SICEPAT77 stuck seminggu gak jalan! "
            "Saya minta refund uang saya sekarang."
        ),
        "expected_action": "check_shipping",
        "expected_resi": "SICEPAT77",
        "expected_status": "LOST_IN_DELIVERY",
        "expected_refund": True,
    },
    {
        "id": "kasus_c",
        "label": "Kasus C — Resi Tidak Ditemukan (ANTERAJA9999)",
        "group": "core",
        "query": "Halo tolong cek resi ANTERAJA9999 barang saya belum sampai",
        "expected_action": "check_shipping",
        "expected_resi": "ANTERAJA9999",
        "expected_status": "NOT_FOUND",
        "expected_refund": False,
    },
    {
        "id": "kasus_d",
        "label": "Kasus D — Terkirim (JNT1234)",
        "group": "extra",
        "query": "Tolong cek resi JNT1234 dong, status paket saya gimana?",
        "expected_action": "check_shipping",
        "expected_resi": "JNT1234",
        "expected_status": "DELIVERED",
        "expected_refund": False,
    },
    {
        "id": "kasus_e",
        "label": "Kasus E — Pertanyaan Kebijakan (Tanpa Resi)",
        "group": "extra",
        "query": "Bagaimana syarat dan prosedur pengajuan refund di TokoCare?",
        "expected_action": "none",
        "expected_resi": None,
        "expected_status": None,
        "expected_refund": False,
    },
    {
        "id": "kasus_f",
        "label": "Kasus F — Barang Rusak / Pecah (Di Luar DB)",
        "group": "open_domain",
        "query": (
            "Saya beli gelas kaca harganya Rp150000 tapi pas sampai pecah semua "
            "dan kardusnya penyok! Penjual tidak mau tanggung jawab, saya mau retur dan refund."
        ),
        "expected_action": "initiate_return",
        "expected_resi": None,
        "expected_status": None,
        "expected_refund": False,
    },
    {
        "id": "kasus_g",
        "label": "Kasus G — Pembayaran Dobel (Di Luar DB)",
        "group": "open_domain",
        "query": (
            "Min saya transfer dua kali lewat BCA sebesar Rp250000 karena aplikasi lag, "
            "saldo sudah terpotong dua kali tapi status pesanan masih belum dibayar!"
        ),
        "expected_action": "check_payment",
        "expected_resi": None,
        "expected_status": None,
        "expected_refund": False,
    },
    {
        "id": "kasus_h",
        "label": "Kasus H — Akun Dibobol / Keamanan (Di Luar DB)",
        "group": "open_domain",
        "query": (
            "Tolong darurat! Akun saya tiba-tiba logout sendiri dan ada transaksi mencurigakan "
            "yang bukan saya lakukan. Tolong blokir sementara dan sambungkan ke tim keamanan!"
        ),
        "expected_action": "escalate_ticket",
        "expected_resi": None,
        "expected_status": None,
        "expected_refund": False,
    },
    {
        "id": "kasus_i",
        "label": "Kasus I — Promo / Voucher Gagal (Di Luar DB)",
        "group": "open_domain",
        "query": (
            "Kenapa voucher gratis ongkir dan cashback saya tidak bisa dipakai waktu checkout "
            "padahal syarat belanja sudah terpenuhi?"
        ),
        "expected_action": "none",
        "expected_resi": None,
        "expected_status": None,
        "expected_refund": False,
    },
    {
        "id": "kasus_j",
        "label": "Kasus J — Paket Kosong / Dugaan Penipuan (Di Luar DB)",
        "group": "open_domain",
        "query": (
            "Saya pesan HP baru Rp3000000 tapi yang datang cuma kardus kosong berisi batu! "
            "Saya punya video unboxing lengkap, penjual memblokir chat saya."
        ),
        "expected_action": "escalate_ticket",
        "expected_resi": None,
        "expected_status": None,
        "expected_refund": False,
    },
]

REFUND_POLICY_ROWS = [
    {
        "Kategori Komplain": "Pengiriman — IN_TRANSIT",
        "Layak Refund Langsung?": "Tidak",
        "Tindakan Agent": "Tolak refund sementara secara sopan, informasikan lokasi & ETA.",
    },
    {
        "Kategori Komplain": "Pengiriman — LOST / DELAYED / RETURN",
        "Layak Refund Langsung?": "Ya (Otomatis)",
        "Tindakan Agent": "Setujui refund via `process_refund`, estimasi dana 1x24 jam.",
    },
    {
        "Kategori Komplain": "Pengiriman — DELIVERED (Sengketa)",
        "Layak Refund Langsung?": "Perlu Investigasi",
        "Tindakan Agent": "Infokan detail penerima; arahkan cek sekitar atau eskalasi jika bukan penerima.",
    },
    {
        "Kategori Komplain": "Barang Rusak / Salah / Kurang / Cacat",
        "Layak Refund Langsung?": "Retur / Refund (RMA)",
        "Tindakan Agent": "Buka tiket retur (`initiate_return`) & pandu bukti foto/video unboxing.",
    },
    {
        "Kategori Komplain": "Pembayaran Dobel / Pending / VA Error",
        "Layak Refund Langsung?": "Verifikasi Pembayaran",
        "Tindakan Agent": "Catat tiket investigasi pembayaran (`check_payment`) & minta bukti transfer.",
    },
    {
        "Kategori Komplain": "Akun Dibobol / Penipuan / Paket Kosong",
        "Layak Refund Langsung?": "Eskalasi Prioritas",
        "Tindakan Agent": "Buat tiket eskalasi manusia (`escalate_ticket`) dengan prioritas tinggi.",
    },
    {
        "Kategori Komplain": "Voucher / Promo / Pertanyaan Umum / Lainnya",
        "Layak Refund Langsung?": "Tidak Perlu",
        "Tindakan Agent": "Jawab solutif berbasis kebijakan & penalaran LLM untuk segala jenis keluhan.",
    },
]

# Knowledge base ringkas untuk membantu grounding pada komplain terbuka (non-resi)
COMPLAINT_PLAYBOOKS: dict[str, dict[str, Any]] = {
    "barang_bermasalah": {
        "judul": "Barang Rusak / Cacat / Salah Kirim / Kurang / Kedaluwarsa",
        "langkah": [
            "Siapkan foto kondisi barang, foto kemasan & label pengiriman, serta video unboxing tanpa jeda.",
            "Jangan klik tombol 'Pesanan Selesai' agar dana tetap ditahan aman oleh sistem rekening bersama.",
            "Pilih solusi retur barang (penjemputan kurir gratis bila memenuhi syarat) atau pengembalian dana sebagian/penuh.",
        ],
        "sla": "Review penjual/tim mediasi maksimal 1x24 jam; pencairan dana 1-3 hari kerja setelah verifikasi.",
    },
    "pembayaran": {
        "judul": "Pembayaran Ganda / Saldo Terpotong / Status Belum Berubah / VA & Refund",
        "langkah": [
            "Siapkan bukti transfer/mutasi rekening (tanggal, jam, nominal, nomor referensi transaksi, nama bank/e-wallet).",
            "Dana pembayaran ganda atau gagal verifikasi akan dikembalikan ke saldo/rekening sumber setelah rekonsiliasi bank.",
            "Hindari melakukan transfer ulang selama transaksi sebelumnya masih berstatus menunggu verifikasi.",
        ],
        "sla": "Verifikasi pembayaran maksimal 1x24 jam kerja; pengembalian dana dobel 1-3 hari kerja (tergantung bank).",
    },
    "akun_keamanan": {
        "judul": "Akun Diretas / Transaksi Mencurigakan / OTP / Pemblokiran Akun",
        "langkah": [
            "Segera ubah kata sandi email & akun serta aktifkan verifikasi dua langkah (2FA).",
            "JANGAN pernah membagikan kode OTP atau PIN kepada siapa pun termasuk pihak yang mengaku CS.",
            "Tim Keamanan akan membekukan sementara aktivitas mencurigakan dan meninjau transaksi terkait.",
        ],
        "sla": "Prioritas tinggi — penanganan awal tim keamanan maksimal 1-4 jam kerja.",
    },
    "penipuan_sengketa": {
        "judul": "Dugaan Penipuan / Paket Kosong / Barang Palsu / Penjual Tidak Responsif",
        "langkah": [
            "Simpan video unboxing utuh, foto label resi & isi paket, serta tangkapan layar chat dengan penjual.",
            "Dana pembeli ditahan oleh proteksi transaksi TokoCare selama sengketa sedang diinvestigasi.",
            "Jangan membatalkan laporan sengketa sebelum solusi resmi diterima dari tim mediasi.",
        ],
        "sla": "Investigasi sengketa prioritas oleh tim mediasi maksimal 1x24 jam kerja.",
    },
    "promo_voucher": {
        "judul": "Voucher / Gratis Ongkir / Cashback / Promo Gagal Dipakai",
        "langkah": [
            "Periksa ketentuan minimum belanja, masa berlaku, kuota harian, metode pembayaran, dan kategori produk yang dikecualikan.",
            "Pastikan aplikasi sudah versi terbaru dan voucher tidak bertumpuk dengan promo yang tidak bisa digabung.",
            "Jika semua syarat sudah terpenuhi namun tetap gagal, kirimkan tangkapan layar checkout untuk pengecekan manual.",
        ],
        "sla": "Bantuan pengecekan promo manual maksimal 1x24 jam kerja.",
    },
    "tiket_layanan": {
        "judul": "Penjelasan Tiket Layanan TokoCare (Eskalasi, Retur, Pembayaran, Refund, SLA)",
        "langkah": [
            "Tiket Eskalasi (ESC-...): laporan khusus yang diteruskan ke tim spesialis manusia karena kasusnya membutuhkan penanganan manual/investigasi lebih lanjut (seperti sengketa penjual, pembatalan sepihak, akun mencurigakan, atau dugaan penipuan).",
            "Tiket Retur/RMA (RMA-...): tiket pengajuan pengembalian barang atau dana untuk produk yang rusak, cacat, salah kirim, kurang, atau kedaluwarsa.",
            "Tiket Verifikasi Pembayaran (PAY-...): tiket pencocokan transaksi dengan bank/e-wallet untuk pembayaran ganda, saldo terpotong, atau status belum berubah.",
            "Refund Otomatis (RF-...): persetujuan pengembalian dana otomatis untuk paket yang hilang (>7 hari tanpa update), melewati batas SLA, atau dikembalikan ke penjual.",
            "SLA (Service Level Agreement): perkiraan batas waktu maksimal tim TokoCare meninjau atau menyelesaikan laporan (biasanya 1-4 jam untuk prioritas tinggi, atau maksimal 1x24 jam kerja untuk kasus reguler).",
        ],
        "sla": "Pelanggan cukup menyimpan nomor tiket tersebut sebagai referensi saat menindaklanjuti status laporan.",
    },
    "pembatalan_pesanan": {
        "judul": "Pembatalan Pesanan / Ubah Alamat / Pembatalan Sepihak oleh Penjual",
        "langkah": [
            "Pembatalan atau perubahan alamat oleh pembeli hanya dapat dilakukan sebelum paket diserahkan ke pihak kurir.",
            "Jika penjual membatalkan pesanan secara sepihak, dana pembayaran akan dikembalikan otomatis ke metode pembayaran awal atau saldo TokoCare.",
            "Apabila terdapat kerugian berulang (misalnya promo hangus atau penjual sering membatalkan), pelanggan dapat melaporkannya agar ditinjau tim TokoCare.",
        ],
        "sla": "Pengembalian dana pembatalan biasanya 1x24 jam hingga 1-3 hari kerja tergantung metode pembayaran.",
    },
    "garansi_faktur": {
        "judul": "Klaim Garansi / Faktur Pajak / Dokumen Pesanan",
        "langkah": [
            "Untuk klaim garansi, siapkan nomor pesanan, invoice, foto kerusakan, dan deskripsi kendala penggunaan.",
            "Untuk permintaan faktur atau invoice resmi, sertakan nomor pesanan serta detail identitas/NPWP jika diperlukan.",
        ],
        "sla": "Respons lanjutan tim CS maksimal 1x24 jam kerja.",
    },
}

FAQ_ITEMS: list[dict[str, str]] = [
    {
        "q": "Kapan saya bisa mengajukan refund pengiriman?",
        "a": (
            "Refund otomatis disetujui apabila paket tidak bergerak lebih dari 7 hari, "
            "melewati batas estimasi (SLA), atau dikembalikan ke penjual. Jika paket masih "
            "dalam perjalanan sesuai jadwal, mohon tunggu hingga batas estimasi tiba."
        ),
    },
    {
        "q": "Bagaimana jika barang rusak, salah, atau kurang?",
        "a": (
            "Jangan tekan tombol 'Pesanan Selesai'. Sampaikan keluhan di chat ini lalu "
            "siapkan foto barang, foto label kemasan, dan video unboxing tanpa jeda untuk "
            "pengajuan retur atau pengembalian dana."
        ),
    },
    {
        "q": "Saldo terpotong dua kali atau pembayaran belum masuk?",
        "a": (
            "Hindari melakukan transfer ulang. Siapkan bukti transfer atau mutasi rekening "
            "(nominal, tanggal, jam, dan nomor referensi) lalu laporkan di chat agar tiket "
            "verifikasi pembayaran segera dibuat."
        ),
    },
    {
        "q": "Mengapa nomor resi belum ditemukan?",
        "a": (
            "Pastikan penulisan huruf dan angka resi sudah sesuai. Data pelacakan dari "
            "ekspedisi juga terkadang memerlukan waktu sinkronisasi setelah penjual "
            "menyerahkan paket."
        ),
    },
    {
        "q": "Akun mencurigakan atau menerima paket kosong?",
        "a": (
            "Segera laporkan melalui chat ini untuk eskalasi prioritas ke tim spesialis. "
            "Jangan pernah membagikan kode OTP atau PIN kepada siapa pun, dan simpan video "
            "unboxing serta tangkapan layar chat penjual."
        ),
    },
    {
        "q": "Berapa lama dana refund dicairkan?",
        "a": (
            "Refund otomatis untuk paket hilang/terlambat dicairkan dalam 1x24 jam ke "
            "metode pembayaran awal. Untuk retur barang atau pembayaran ganda, pencairan "
            "memakan waktu 1-3 hari kerja setelah verifikasi."
        ),
    },
    {
        "q": "Kenapa voucher atau promo tidak bisa dipakai?",
        "a": (
            "Periksa minimum belanja, masa berlaku, kuota harian, metode pembayaran, dan "
            "kategori produk yang berlaku. Anda juga bisa menanyakan detailnya langsung "
            "di chat."
        ),
    },
]

STARTER_PROMPTS: list[dict[str, str]] = [
    {
        "title": "Lacak paket terlambat",
        "prompt": "Paket saya no resi JNE8899 belum sampai sejak kemarin, tolong bantu ajukan refund ya!",
    },
    {
        "title": "Barang rusak saat diterima",
        "prompt": "Saya beli gelas kaca harganya Rp150000 tapi pas sampai pecah semua, saya mau retur dan refund.",
    },
    {
        "title": "Pembayaran terpotong dua kali",
        "prompt": "Saya transfer dua kali lewat BCA sebesar Rp250000 tapi status pesanan masih belum dibayar.",
    },
    {
        "title": "Paket kosong atau akun bermasalah",
        "prompt": "Akun saya tiba-tiba logout sendiri dan ada transaksi mencurigakan yang bukan saya lakukan!",
    },
]

