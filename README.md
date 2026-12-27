# TokoCare AI Agent — Open-Domain E-Commerce Support (ReAct + Qwen2.5)

Implementasi web interaktif berbasis **Streamlit** dari rancangan **TokoCare AI Agent** pada [ARTIKEL_UTS_NLP_TOKOCARE_AGENT.md](ARTIKEL_UTS_NLP_TOKOCARE_AGENT.md) dan prototipe [UTS_NLP.ipynb](UTS_NLP.ipynb) — **diperluas untuk menangani semua jenis komplain pelanggan**, tidak terbatas pada database resi simulasi.

## Arsitektur Sistem

Sistem mengimplementasikan siklus **Reasoning + Acting (ReAct)** menggunakan model pre-trained **`Qwen/Qwen2.5-1.5B-Instruct`** (Decoder-Only Transformer dengan RoPE, GQA, SwiGLU, dan tokenisasi *Byte-Pair Encoding*):

1. **Fase 1 — Open-Domain Reasoning & Tool Selection (GenAI Call #1)**  
   Menganalisis keluhan bebas pelanggan (kategori dinamis, sentimen, urgensi, kebutuhan refund) dalam format JSON terstruktur untuk memilih tool yang paling tepat:
   - `check_shipping` — pelacakan nomor resi pengiriman
   - `initiate_return` — tiket retur/refund (`RMA-...`) untuk barang rusak, pecah, salah kirim, kurang, cacat, atau kedaluwarsa
   - `check_payment` — tiket verifikasi pembayaran (`PAY-...`) untuk transfer ganda, saldo terpotong, VA gagal, atau e-wallet error
   - `escalate_ticket` — tiket eskalasi manusia (`ESC-...`) untuk akun diretas, transaksi mencurigakan, dugaan penipuan/paket kosong, maupun keluhan berat/kompleks lainnya
   - `none` — jawaban langsung berbasis penalaran LLM & playbook layanan untuk promo/voucher, pembatalan, garansi, pertanyaan kebijakan, atau keluhan umum baru lainnya
2. **Fase 2 — Deterministic Tool Execution**  
   Menjalankan tool terpilih terhadap database pelacakan **opsional** (atau membuat tiket `RMA`/`PAY`/`ESC` dan otomatis menyetujui refund `RF-...` untuk paket yang memenuhi syarat). Database resi juga dapat diperluas kapan saja melalui unggahan **CSV / JSON** di aplikasi.
3. **Fase 3 — Contextual & Empathetic Synthesis (GenAI Call #2)**  
   Menyusun jawaban Bahasa Indonesia yang santun, empatik, konkret, dan *grounded* sesuai fakta tool atau playbook kategori terkait.

## Struktur Proyek

```text
├── app.py                     # Aplikasi web Streamlit (4 tab interaktif)
├── agent.py                   # TokoCareAgent (Open-Domain ReAct) + Local & Remote Backend
├── tools.py                   # Tool deterministik (shipping, refund, return, payment, escalation) + CSV/JSON loader
├── config.py                  # Konstanta model, 10 skenario uji, kebijakan & playbook lintas kategori
├── test_agent.py              # Skrip pengujian end-to-end 10 skenario (CLI)
├── requirements.txt           # Daftar dependensi Python
├── .streamlit/config.toml     # Tema & konfigurasi server Streamlit
├── ARTIKEL_UTS_NLP_TOKOCARE_AGENT.md
└── UTS_NLP.ipynb
```

## Cara Menjalankan di Lokal

```bash
cd c:\Users\EKA\Documents\NGAMPUS\Zemester7\NLP\uts
streamlit run app.py
```

Pengujian CLI (10 skenario: 5 logistik/kebijakan + 5 open-domain di luar DB):
```bash
python test_agent.py
```

## Hosting di Streamlit Community Cloud

1. Push file proyek (`app.py`, `agent.py`, `tools.py`, `config.py`, `requirements.txt`, `.streamlit/config.toml`) ke GitHub.
2. Buka [share.streamlit.io](https://share.streamlit.io) dan atur *main file path* ke `app.py`.
3. Pada *free tier* (~1 GB RAM), pilih mode **Remote API (HF / OpenAI-compatible)** di sidebar dan isi **Settings → Secrets**:
   ```toml
   API_BASE_URL = "https://router.huggingface.co/v1"
   API_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
   API_KEY = "hf_xxxxxxxxxxxxxxxxxxxxxxxx"
   ```

---
*Catatan: File `intents.json` yang sudah ada di folder merupakan dataset helpdesk kampus terpisah dan tidak membatasi cakupan agent TokoCare.*
