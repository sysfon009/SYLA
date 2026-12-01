# Pre-Implementation Plan: SYLA-Liquid (Hybrid Local-Dev + Colab T4 & Debug-Ready)

> **Arsitektur Kerja (Hybrid Workflow):** Pengembangan kode, *unit testing*, *CPU smoke-test* (0% beban GPU laptop), dan inspeksi visual dilakukan di **lokal** (`f:\AIproject\SYLA\`). Eksekusi komputasi berat dijalankan di **Google Colab Tesla T4 (16 GB VRAM)** melalui notebook *thin runner* tipis, dengan seluruh log, metrik, grafik, dan *replay* langsung tersimpan persisten ke Google Drive / direktori `--out-dir` serta tercatat di `index.csv`.

---

## 1. Struktur Direktori Proyek (`f:\AIproject\SYLA\`)

Kode dipisah ke modul Python independen (bukan di sel notebook Colab) agar mudah dilacak lewat Git, di-*debug* di lokal, dan dijalankan via satu baris perintah CLI yang identik baik di laptop maupun di Colab T4:

* `syla/__init__.py`
* `syla/config.py`: Pusat konfigurasi (`dataclass` & preset profil: `cpu_smoke`, `colab_t4`, `local_gpu_light`), dimensi grid (`16×16`), jumlah kanal (`C`), batas stabilitas CFL, konstanta redaman aktif (`γ_on`) dan *Kill-Switch* (`γ_off`), konstanta injeksi daya (`α`), jumlah slot sub-sel (`K`), dimensi sub-sel (`D_sub`), jadwal *annealing* (`τ_loc`, `β_gate`), seed deterministik, serta opsi `--debug` dan tracking.
* `syla/liquid_core.py`: Implementasi persamaan gelombang diskrit orde-2 dengan redaman adaptif *Kill-Switch*, gerbang injeksi *Power* berbasis sinyal bipolar, dan akumulator riwayat aktivitas (`A_t`).
* `syla/plasticity.py`: *Pre-allocated Sub-Cell Pool* dengan parameterisasi multi-kanal (`C × 256`), rekrutmen spasial berbasis *Soft-Attention* (dengan normalisasi puncak), proyeksi fitur melalui bobot efektif `W_eff,k`, serta pembaruan dan pemangkasan (*soft-pruning*) sinaps Hebbian yang *differentiable*.
* `syla/eval_gates.py`: Harness otomatis untuk menjalankan Gerbang 1 (*Phenomenology & Kill-Switch*), Gerbang 2 (*Separation & Fading Memory* dengan normalisasi skala tetap), dan Gerbang 3 (*Mean-Centered SVD Effective Rank & Linear Probe* dengan *train/val split*).
* `syla/model.py`: *Sparse Sensory Encoder* (kombinasi *Top-K* gating STE + penalti L1), unroll sekuensial *SYLA-Liquid*, dan *Readout Gate*.
* `syla/debug_utils.py`: Modul khusus debugging: `DebugMonitor`, *invariant assertions* (CFL, NaN/Inf fail-fast, batas `P_t`/`sparsity`), *gradient norm audit*, `autograd` anomaly toggle, *crash dump* `.npz`, serta *ASCII heatmap inspector* untuk terminal.
* `syla/tracker.py`: Pencatat eksperimen persisten (menulis `config.json`, `metrics.json`, menangkap `git_commit`, menambah baris ke `<out_dir>/index.csv` dengan auto-upgrade skema, serta CLI `--rebuild`).
* `syla/run_experiment.py`: CLI entrypoint utama (`--phase`, `--profile`, `--device`, `--out-dir`, `--exp-name`, `--debug`, `--debug-level`, `--seed`, `--wandb`) yang otomatis me-mirror seluruh output ke `run.log`.
* `syla/viz/`: Paket visualisasi terpisah (`telemetry.py`, `replay_player.py`, `gate_diagnostics.py`, `plasticity_view.py`).
* `tests/`: *Unit & sanity tests* berbasis `unittest` (bawaan Python, tanpa ketergantungan wajib ke `pytest`).
* `colab_runner.ipynb`: Notebook *thin runner* (4 sel saja: *mount Google Drive* → *sync repo* → jalankan `unittest` + `python -m syla.run_experiment ... --profile colab_t4 --out-dir /content/drive/MyDrive/SYLA_runs` → preview hasil). Tidak berisi logika model.
* `runs/<timestamp>_<exp_name>/` *(lokal)* atau `/content/drive/MyDrive/SYLA_runs/<timestamp>_<exp_name>/` *(Colab)*: Direktori artefak persisten per eksperimen (`config.json`, `metrics.json`, `run.log`, `debug.log`, `trace.jsonl`, `telemetry.npz`, `telemetry_meta.json`, `gates_report.png`, `plasticity_report.png`, `replay.html`, `crash_dump_*.npz`), plus `<root_out_dir>/index.csv`.

---

## 2. Profil Eksekusi & Alokasi Perangkat Keras

Pemisahan peran antara mesin lokal dan Colab T4 menjaga laptop tetap ringan sambil memberi ruang komputasi penuh di T4:

| Profil Preset | Lingkungan & Device | `batch_size` | `grad_accum` | `C` | `K` | `D_sub` | `T` | `N_gate3` | `checkpoint_every` | Tujuan |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `cpu_smoke` *(default lokal)* | Laptop **CPU** (0% beban GPU) | 4 | 1 | 1 / 4 | 4 | 16 | 15 | 64 | 0 (off) | Verifikasi cepat alur, bentuk tensor, dan gradien (< 5 detik). |
| `colab_t4` *(default training)* | Colab **Tesla T4 (16 GB)** | 32–64 | 1 | 1 → 4 | 8 | 32–64 | 30–60 | 1024 | 10 *(bila `T > 40`)* | Kalibrasi, uji 3 Gerbang, dan training penuh *end-to-end*. |
| `local_gpu_light` *(opsional)* | Laptop GTX 1650 (4 GB) | 16 | 2 | 1 → 4 | 8 | 32 | 30–50 | 512 | 5–10 | Cadangan jika sesekali ingin menguji CUDA langsung di lokal tanpa OOM. |

> **Catatan Budget VRAM:** Pada `plasticity.py`, matriks Hebbian per-sampel `W_dyn,k` berukuran `[B, K, D_sub, C·256]`. Di **Colab T4 (16 GB)**, profil `colab_t4` (`B=32..64, D_sub=32..64, checkpoint_every=10`) berjalan lega di bawah ~4–6 GB VRAM. Jika sewaktu-waktu dijalankan di GPU 4 GB (`local_gpu_light`), `B=16` + `grad_accum=2` + `checkpoint_every=5` menjaga puncak VRAM di kisaran ~1.5–2.2 GB.

* **Presisi Numerik:** Dinamika gelombang (`S_t`, `A_t`, `γ_eff`) dan evaluasi Gerbang **wajib berjalan di `float32`** agar uji *Kill-Switch* `< 10⁻⁴` akurat dan bebas *underflow*.

---

## 3. Alur Hybrid Tracking & Eksekusi (Lokal ↔ Colab T4)

1. **Di Laptop (Lokal — Tanpa Beban GPU):**
   * Edit kode di `f:\AIproject\SYLA\`, commit ke Git.
   * Jalankan *sanity checks* sebelum push:
     ```bash
     python -m unittest discover -s tests
     python -m syla.run_experiment --phase all --profile cpu_smoke --device cpu --debug
     ```
   * Jika semua unit test dan *smoke test* hijau, `git push` ke repo.

2. **Di Google Colab T4 (Thin Runner — `colab_runner.ipynb`):**
   * **Sel 1:** Mount Google Drive (`/content/drive/MyDrive/SYLA_runs`) & `git clone` / `git pull` repo.
   * **Sel 2:** Jalankan eksperimen dengan output diarahkan langsung ke Drive:
     ```bash
     python -m syla.run_experiment --phase all --profile colab_t4 --debug --exp-name exp_01 --out-dir /content/drive/MyDrive/SYLA_runs
     ```
   * **Sel 3 (Opsional):** Tampilkan `gates_report.png` atau buka ringkasan `index.csv` langsung di Colab jika perlu melihat cepat.
   * **Ketahanan Putus Sesi:** Karena setiap run menulis log (`debug.log`, `trace.jsonl`), `telemetry.npz`, `.png`, `replay.html`, dan baris `index.csv` langsung ke Google Drive, putusnya runtime Colab tidak menghilangkan jejak eksperimen.

3. **Kembali ke Laptop (Analisis & Debugging Visual):**
   * Buka folder hasil dari Google Drive (atau Google Drive for Desktop): periksa `index.csv` untuk membandingkan skor antar eksperimen, buka `replay.html` langsung di browser lokal, atau inspeksi `crash_dump_t{t}.npz` lewat terminal.

---

## 4. Fase 1: Mesin Dinamika Dasar & Kontrol Daya (`syla/liquid_core.py`)

Fokus fase ini adalah memvalidasi keseimbangan energi antara suplai *Power* dan redaman (*damping*) pada rentang `t = 15..50` sebelum menambahkan kompleksitas sub-sel.

* **Representasi State:** Tensor berdimensi `[B, C, 16, 16]` (`float32`) untuk `S_t` dan `S_{t-1}` (mulai dengan `C = 1` untuk replikasi dan kalibrasi dasar, lalu naikkan ke `C = 4` untuk pemisahan sinyal multi-kanal).
* **Operator Laplacian & Kondisi Batas:**
  * Gunakan `F.conv2d` dengan kernel tetap `[[0, 1, 0], [1, -4, 1], [0, 1, 0]]` per kanal (`groups=C`, disimpan sebagai `register_buffer`).
  * Terapkan `F.pad(S_t, (1, 1, 1, 1), mode='reflect')` sebelum konvolusi agar gelombang memantul di tepi grid tanpa kehilangan energi keluar batas.
* **Persamaan Gerak CFL-Safe & Redaman Adaptif Kill-Switch:**
  * $S_{t+1} = \gamma_{\text{eff}} \odot (2 S_t - S_{t-1} + c^2 \nabla^2 S_t) + I_t$
  * Kunci kecepatan gelombang dengan $c = 0.65 \cdot \sigma(\theta_c)$ sehingga $c^2 < 0.4225 < 0.5$ (menjamin kestabilan numerik Courant–Friedrichs–Lewy pada grid 2D bahkan pada mode *checkerboard* $\mu = 8$).
  * **Redaman Adaptif (`γ_eff`):** Karena akar karakteristik gelombang teredam memenuhi $|\lambda| = \sqrt{\gamma}$ untuk seluruh $\gamma \in (0, 1)$, dalam 30 langkah amplitudo meluruh sebesar $\gamma^{15}$. Nilai $\gamma \ge 0.80$ hanya meluruhkan $0.80^{15} \approx 0.035$ (tidak cukup mencapai $< 10^{-4}$). Gunakan interpolasi kontinu berbasis saklar daya:
    * $\gamma_{\text{on}} = 0.80 + 0.19 \cdot \sigma(\theta_\gamma) \in (0.80, 0.99)$ saat sistem aktif.
    * $\gamma_{\text{off}} = 0.50$ (mode *Kill-Switch* saat daya mati, menghasilkan $0.50^{15} \approx 3.05 \times 10^{-5} < 10^{-4}$).
    * $\gamma_{\text{eff}} = \gamma_{\text{off}} + (\gamma_{\text{on}} - \gamma_{\text{off}}) \cdot P_t$ (mempertahankan osilasi memori pada zona aktif sementara sel dengan $P_t = 0$ meluruh eksponensial tanpa memutus gradien).
* **Gerbang Power & Input Bipolar (*Target-Pull*):**
  * $I_t = P_t \odot (U_t - S_t) \odot \alpha$, dengan parameter terikat $\alpha = \sigma(\theta_\alpha) \in (0, 1)$ (diinisialisasi pada `alpha_init = 0.85` agar energi gelombang di Gerbang 1 stabil di `[0.05, 0.75]` tanpa *overshoot* melewati $U_t$).
  * $P_t \in [0, 1]^{B \times C \times 16 \times 16}$ bertindak sebagai saklar kontinu, sedangkan $U_t \in [-1, 1]^{B \times C \times 16 \times 16}$ adalah sinyal target bipolar dari *Sensory Encoder* (mencegah bias DC pada uji SVD).
  * Saat $P_t = 0$, $I_t = 0$ dan $\gamma_{\text{eff}} = \gamma_{\text{off}} = 0.50$, memaksa amplitudo meluruh menuju `0.0`.
* **Fase Hidup Mandiri (*Pre-Data Warmup*):**
  * Sebelum injeksi data eksternal pada `t = t_start`, jalankan `t_warmup = 10` langkah awal dengan pola `P_idle` berenergi rendah (*sparsity* 5%) dan `U_idle` nol-rata-rata agar medan gelombang internal sudah berosilasi saat sinyal input tiba.
  * **Aturan Isolasi Uji:** Saat fase *Kill-Switch* (`P_t = 0`) pada Gerbang 1 maupun fase pasca-stimulus pada Gerbang 2, `P_idle` **wajib nonaktif sepenuhnya**. Pada Gerbang 2, kedua input `P^(1)` dan `P^(2)` harus berbagi state awal *warmup* yang identik.

---

## 5. Fase 2: Harness Protokol Seleksi 3 Tahap (`syla/eval_gates.py`)

Skrip ini berfungsi sebagai gerbang lolos otomatis sebelum masuk ke fase plastisitas dan training penuh. Semua metrik Gerbang dihitung langsung dari tensor `float32` (bukan dari snapshot `float16` visualisasi).

* **Gerbang 1 — Uji Fenomenologi & Kill-Switch:**
  * **Skenario:** Simulasi `t = 0..30` dengan `P_t` acak (15% sel aktif) dan `U_t ∈ [-1, 1]`, diikuti `t = 31..60` dengan `P_t = 0`.
  * **Kriteria Lulus:**
    1. Tidak ada `NaN`/`Inf`.
    2. Energi gelombang `mean(|S_t|)` bertahan stabil di rentang `[0.05, 0.75]` selama `t ∈ [10, 30]`.
    3. `max(|S_60|) < 10⁻⁴` setelah *Power* dimatikan.

* **Gerbang 2 — Uji Pemisahan Input (*Separation*) & *Fading Memory*:**
  * **Skenario:** Masukkan dua pola saklar `P^(1)` dan `P^(2)` yang identik kecuali pada 2 titik koordinat (dengan `U_t` di-*ramp* halus `0 → U_pat` pada `t = 0..15` dan identik di kedua titik tersebut agar tidak terjadi lonjakan awal di `t = 0`), lalu matikan input (`P_t = 0`) setelah `t = 15` hingga `t = 45`.
  * **Kriteria Lulus:** Gunakan **normalisasi skala tetap** terhadap energi puncak fase stimulasi:
    $$d(t) = \frac{\|S_t^{(1)} - S_t^{(2)}\|_2}{\max_{\tau \le 15} \|S_\tau^{(1)}\|_2 + \varepsilon}$$
    1. *Separation Property:* `d(t)` meningkat secara bersih selama fase stimulasi (`t ≤ 15`), dengan `d(15) > d(1)`.
    2. *Fading Memory:* Setelah `t > 15`, karena gelombang orde-2 bertukar antara energi potensial (`S_t`) dan kinetik (`S_t - S_{t-1}`), kurva `d(t)` boleh memiliki riak osilasi kecil lokal namun **amplop/rata-rata bergerak (*moving-window envelope*) wajib meluruh secara monotonik** menuju `0` tanpa divergensi (`max_{t > 15} d(t) ≤ d(15) · (1 + δ)` dengan toleransi kecil, dan `d(T_end) < 10⁻³`) serta tidak langsung kolaps ke nol pada `t = 16` (`d(16) > 0.1 · d(15)`).

* **Gerbang 3 — Vonis Matematis (*SVD Rank & Linear Probe*):**
  * **Skenario:** Bangkitkan `N = 1024` (di `colab_t4`; `N = 64` di `cpu_smoke`) sampel pola `P` dari 8 kelas spasial berbeda, bagi secara **stratified train/val split (75% latih / 25% validasi)**, jalankan hingga `t = 25`, lalu ekstrak matriks state akhir `M ∈ ℝ^{N × (C·256)}`.
  * **Kriteria Lulus:**
    1. **Mean-Centered SVD Effective Rank:** Hitung `M_centered = M_val - mean(M_val, dim=0)` (atau pada seluruh `M`) agar bias DC tidak mendominasi `σ₁`. Hitung $\text{EffRank}(M_{\text{centered}}) = \exp(-\sum_i p_i \ln p_i)$ dengan $p_i = \sigma_i / \sum_j \sigma_j$. Wajib `EffRank ≥ 12` (menandakan variasi spasial kaya dan bebas *state collapse*).
    2. **Linear Probe (Held-Out Validation):** Latih satu layer `nn.Linear(C * 256, 8)` dengan `weight_decay` ringan **hanya pada `M_train`**, lalu evaluasi pada **`M_val`**. Akurasi validasi wajib `> 90%`. *(Wajib split karena saat `C=4`, fitur `1024 > 512` sampel akan membuat probe menghafal noise jika diuji di data latih).*

---

## 6. Fase 3: Plastisitas Struktur Organik (`syla/plasticity.py`)

Menggantikan zona statis dan *hard threshold* `0.04` dengan mekanisme pertumbuhan sub-sel dan sinaps yang sepenuhnya *differentiable* serta terdefinisi tegas secara dimensi.

* **Pelacak Saturasi Lokal (`A_t`):**
  * $A_t = \gamma_a \cdot A_{t-1} + |S_t|$, dengan $\gamma_a \in [0.85, 0.95]$ (operasi *out-of-place* penuh agar aman untuk `torch.utils.checkpoint`).
  * Dimensi `[B, C, 16, 16]`.
* **Pre-allocated Sub-Cell Pool (`K` Slot, `D_sub` Dimensi) & Penyelarasan Multi-Kanal (`C`):**
  * Alokasikan `K = 8` (`4` di `cpu_smoke`) unit pemroses dengan dimensi input `D_flat = C × 256` (`256` saat `C = 1`, `1024` saat `C = 4`) dan dimensi tersembunyi `D_sub` (`32`–`64` di `colab_t4`, `16` di `cpu_smoke`).
  * **Rekrutmen Spasial (*Soft-Attention*) & Kompensasi Skala:**
    * Setiap slot `k` memiliki mask prior spasial `M_k ∈ ℝ^{16×16}` yang di-*broadcast* ke `C` kanal:
      $$\pi_k = \text{softmax}\left(\frac{\text{flatten}(A_t \odot M_k)}{\tau_{\text{loc}}}\right) \in \mathbb{R}^{B \times D_{\text{flat}}}$$
      dengan suhu `τ_loc` di-*anneal* dari `1.0 → 0.2`.
    * **Normalisasi Puncak Atensi (*Peak-Normalized Scaling*):** Karena elemen `π_k` berjumlah `1` (rata-rata `1 / D_flat`), perkalian langsung `π_k ⊙ flatten(S_t)` akan menyusutkan amplitudo sebesar `256×`–`1024×` sehingga `tanh` menjadi mati/linear. Gunakan normalisasi terhadap puncak atensi tiap slot:
      $$z_k = \frac{\pi_k}{\max(\pi_k) + \varepsilon} \odot \text{flatten}(S_t) \in \mathbb{R}^{B \times D_{\text{flat}}}$$
      *(sehingga $z_k$ selalu terjaga di rentang $[0, S_t]$ baik saat atensi menyebar maupun tajam untuk `C = 1` maupun `C = 4`).*
  * **Gerbang Aktivasi Halus (*Differentiable Threshold*):**
    $$g_k = \sigma\left(\beta_{\text{gate}} \cdot \left((\pi_k \cdot \text{flatten}(A_t)) - \theta_{\text{thresh},k}\right)\right) \in \mathbb{R}^{B \times 1}$$
    Inisialisasikan `θ_thresh,k` secara adaptif lewat `calibrate_thresholds` (rentang kuantil `weighted_A` aktual via `calibrate_from_batch` di awal Fase 4) agar seluruh `K` slot berada di zona transisi aktif sigmoid. Parameter ketajaman `β_gate` di-*anneal* dari `5.0 → 40.0`.
* **Sinaps Hebbian Dinamis, Proyeksi Efektif & Soft-Pruning:**
  * Parameter terdefinisi per slot `k`:
    * $W_{\text{sub},k} \in \mathbb{R}^{D_{\text{flat}} \times D_{\text{sub}}}$, $b_k \in \mathbb{R}^{D_{\text{sub}}}$
    * $W_{\text{base},k} \in \mathbb{R}^{D_{\text{sub}} \times D_{\text{flat}}}$, $b_{\text{eff},k} \in \mathbb{R}^{D_{\text{sub}}}$
  * Hitung representasi awal sub-sel $u_k = \tanh(z_k W_{\text{sub},k} + b_k) \in \mathbb{R}^{B \times D_{\text{sub}}}$.
  * **Pembaruan Hebbian Per-Sampel (*Fast Weights*):** Akumulasi korelasi Hebbian per sampel dalam batch via `einsum`:
    $$H_{t,k} = \gamma_h \cdot H_{t-1,k} + \eta \cdot \text{einsum}(\text{'bs,bd->bsd'}, u_k, \text{flatten}(A_t)) \in \mathbb{R}^{B \times D_{\text{sub}} \times D_{\text{flat}}}$$
    $$W_{\text{dyn},k} = W_{\text{base},k}[None, :, :] + H_{t,k}$$
    *(Default `hebbian_gamma = 0.96` agar jejak memori sinaptik bertahan melintasi fase delay 25 langkah dan `hebbian_eta = 0.50` agar modulasi `H_{t,k}` setara dengan skala `W_base,k`. $H_{0,k} = 0$ di-reset setiap awal episode/sekuens).*
  * **Soft-Pruning Kontinu:** Dengan *warm-up* pada `λ_prune` (mulai `10⁻³` lalu naik bertahap ke target):
    $$W_{\text{eff},k} = \text{sign}(W_{\text{dyn},k}) \odot \text{ReLU}(|W_{\text{dyn},k}| - \lambda_{\text{prune}}) \in \mathbb{R}^{B \times D_{\text{sub}} \times D_{\text{flat}}}$$
  * **Proyeksi Efektif ke Output Sub-Sel (`h_k`):** Gunakan `einsum` untuk kontraksi batched agar selaras dengan dimensi `[B, D_sub, D_flat]`:
    $$h_k = g_k \odot \tanh\left(\text{einsum}(\text{'bd,bsd->bs'}, z_k, W_{\text{eff},k}) + b_{\text{eff},k}\right) \in \mathbb{R}^{B \times D_{\text{sub}}}$$
    Dengan alur ini, `W_base,k` terhubung langsung ke output dan dijamin menerima gradien non-nol sejak langkah pertama.

---

## 7. Fase 4: Integrasi End-to-End & Optimasi T4 (`syla/model.py` & `syla/run_experiment.py`)

Menghubungkan sistem dinamis ke tugas pengenalan pola sekuensial (*Delayed Match-to-Sample* / *Sequential MNIST*) pada Colab T4 dengan dukungan *fallback* aman.

* **Sparse Sensory Encoder (Anti-Uniform Excitation + Silence Gate):**
  * Memetakan token/fitur input `x_t` ke saklar kontinu $P_t \in [0, 1]^{B \times C \times 16 \times 16}$ dan sinyal target bipolar $U_t \in [-1, 1]^{B \times C \times 16 \times 16}$.
  * **Gerbang Senyap (`sensory_drive`):** Mengalikan probabilitas `p_prob` dengan $\tanh(2 \cdot \text{mean}(|x_t|))$ agar saat `x_t = 0` (fase delay/hening), bias encoder tidak memompa *noise* ke grid gelombang maupun menimpa jejak sinaps Hebbian.
  * **Kombinasi Hard Top-K (STE) + Penalti L1:** Terapkan gerbang *Top-K* berbasis *Straight-Through Estimator* (`k_active = floor(0.15 × 256) = 38` sel per kanal) dipadukan dengan penalti L1 ($\mathcal{L}_{\text{sparse}} = \lambda_s \cdot \|P_t\|_1$), sehingga kepadatan sel aktif `≤ 15%` terjamin keras sejak iterasi pertama sambil tetap menjaga aliran gradien ke encoder.
* **Readout Gate & Dataset (*Shared Prototypes*):**
  * Menggabungkan vektor fitur dari grid utama (melalui *Adaptive Average & Max Pooling* `4×4`) dan vektor status seluruh slot sub-sel aktif `[h_1, ..., h_K]`, lalu memproyeksikannya lewat `LayerNorm → Dropout(0.25) → Linear` ke logit output.
  * Dataset sintetis *Delayed Match-to-Sample* (`make_delayed_match_dataset`) menggunakan `proto_seed` bersama antara *train* dan *val* (`colab_t4`: `train_samples = 1024`, `val_samples = 256`, `epochs = 20`, `weight_decay = 1e-3`).
* **Manajemen Memori & Stabilitas Gradien:**
  * Gunakan `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` setiap blok `10` langkah waktu bila `T > 40` atau `C ≥ 4` (dan setiap `5` langkah pada profil `local_gpu_light`). Seluruh pembaruan tensor di dalam blok wajib *out-of-place*.
  * Terapkan *gradient clipping* (`clip_grad_norm_(model.parameters(), max_norm=1.0)`) dan *Truncated BPTT* (`window = 25` langkah) bila eksperimen diperpanjang hingga `T > 100`.
  * Jalankan *Step-1 Gradient Audit* otomatis melalui `DebugMonitor` pada iterasi pertama untuk memverifikasi gradien non-nol pada `θ_c`, `θ_γ`, `θ_thresh,k`, `W_base,k`, `W_sub,k`, dan `encoder`.

---

## 8. Sistem Debug, Tracking Persisten & Sanity Tests (`debug_utils.py`, `tracker.py`, `tests/`)

Dirancang agar bug ditangkap di **CPU lokal** sebelum dikirim ke Colab T4, serta setiap run di T4 terekam rapi tanpa risiko hilang saat runtime terputus.

### 8.1 Mode & Flag CLI (`syla/run_experiment.py`)
* `--profile {cpu_smoke, colab_t4, local_gpu_light}`: Memilih skala komputasi (`cpu_smoke` selesai `< 5 detik` di CPU tanpa menyentuh GPU laptop).
* `--phase {1, 2, 3, 4, all}`: Eksekusi terisolasi per fase.
* `--device {auto, cpu, cuda}` & `--seed 42`: Kontrol perangkat eksplisit dan reprodusibilitas.
* `--out-dir <path>` & `--exp-name <nama>`: Mengarahkan seluruh artefak ke folder lokal (`./runs`) atau Google Drive (`/content/drive/MyDrive/SYLA_runs`).
* `--debug` & `--debug-level {off, basic, trace, anomaly}`:
  * `basic`: *Invariant assertions* + ringkasan metrik per fase + *Step-1 Gradient Audit*.
  * `trace`: Logging tensor per langkah waktu `t` ke `debug.log` & `trace.jsonl`, serta ekspor lengkap ke `telemetry.npz`.
  * `anomaly`: Mengaktifkan `torch.autograd.set_detect_anomaly(True)` (khusus pelacakan sumber `NaN` di backward pass).
* `--wandb` *(opsional)*: Mengirim metrik scalar secara live jika ingin memantau kurva training T4 langsung dari browser laptop.

### 8.2 Persistent Experiment Tracker (`syla/tracker.py`)
* Menyimpan `config.json` (lengkap dengan *git commit hash*, waktu mulai, info GPU/CPU), `metrics.json` (hasil Gate 1/2/3, Phase 3, dan riwayat per-epoch Phase 4), serta `run.log` di folder tiap run.
* Saat run selesai atau gagal, otomatis menambahkan 1 baris ke `<out_dir>/index.csv` (dengan auto-upgrade header bila skema kolom berubah):
  `timestamp | exp_name | git_commit | profile | device | channels | epochs | seed | gate1_pass | gate1_max_abs_off | gate2_pass | gate2_d_end | gate3_effrank | gate3_val_acc | phase3_pass | phase3_active_slots | dead_grads | final_loss | val_acc | vram_peak_mb | duration_sec | status | run_dir`
* Tersedia CLI `python -m syla.tracker --rebuild <out_dir>` untuk menyusun ulang `index.csv` secara otomatis dari folder run yang dipindahkan/diunduh ke lokal.

### 8.3 Runtime Invariant Guards & Fail-Fast Crash Dump (`syla/debug_utils.py`)
Pada setiap langkah waktu `t` saat `--debug` aktif, `DebugMonitor` memeriksa:
1. **Finite Guard:** `torch.isfinite(S_t).all()`, `torch.isfinite(A_t).all()`, `torch.isfinite(h_k).all()`. Jika gagal, langsung menyimpan **`<run_dir>/crash_dump_t{t}.npz`** (berisi `S_{t-1}`, `S_t`, `P_t`, `U_t`, `A_t`, dan parameter aktif), mencetak ringkasan statistik, lalu berhenti cepat agar tidak membuang kuota GPU Colab.
2. **Physics & Sparsity Invariants:**
   * $c^2 < 0.5$ (syarat CFL).
   * $0 \le P_t \le 1$ dan $-1 \le U_t \le 1$.
   * Kepadatan sel aktif `mean(P_t > 0) ≤ 0.15 + 1e-4` setelah *Top-K STE*.
   * `0 ≤ g_k ≤ 1` pada seluruh slot sub-sel.

### 8.4 Gradient Flow Audit & CLI ASCII Inspector
* **Step-1 & Periodic Gradient Audit:** Setelah `loss.backward()` pada iterasi ke-1 (dan setiap `N` epoch pada mode `trace`), mencatat `param_name`, `shape`, `grad_norm`, `param_norm`, `ratio`, dan status (`OK`, `NONE`, `ZERO_GRAD`, `NAN_INF`) ke terminal & `debug.log`.
* **CLI ASCII Grid Inspector:** Menjalankan `python -m syla.debug_utils --inspect <run_dir>/telemetry.npz --t 15 --channel 0` di laptop untuk memeriksa peta `16×16` (`S_t`, `P_t`, `A_t`) langsung di terminal.

### 8.5 Unit & Sanity Tests (`tests/` — Jalankan di Laptop via `unittest`)
Dijalankan sebelum `git push` ke Colab menggunakan `python -m unittest discover -s tests`:
* `tests/test_liquid_core.py`: Uji konservasi refleksi batas (`γ = 1.0, I_t = 0`), uji stabilitas CFL, dan uji *Kill-Switch* (`max(|S_60|) < 10⁻⁴`).
* `tests/test_plasticity.py`: Uji bentuk tensor untuk `C = 1` & `C = 4`, normalisasi puncak atensi $z_k$, *soft-pruning* `W_eff,k`, dan aliran gradien seluruh parameter (`θ_c`, `θ_γ`, `θ_thresh,k`, `W_base,k`, `W_sub,k`).
* `tests/test_encoder.py`: Uji *Top-K STE* (`sparsity ≤ 15%`), *crash dump* `DebugMonitor`, dan kelangsungan gradien ke encoder.
* `tests/test_tracker.py`: Uji `run.log`, `metrics.json`, upgrade skema `index.csv`, serta `rebuild_index_csv`.

---

## 9. Matriks Eksekusi & Kriteria Kelulusan

| Fase | Lingkungan | Modul Target | Langkah Uji (`T`) | Indikator Keberhasilan (*Pass Gate*) | Mitigasi Jika Gagal |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **0. Smoke & Sanity** | **Laptop (CPU)** | `tests/`, `debug_utils.py` | `T = 15` | Seluruh `unittest` lulus; `cpu_smoke` selesai tanpa `NONE`/`ZERO_GRAD`/`NaN`. | Cek dimensi `einsum`, jalankan `--debug-level anomaly`. |
| **1. Kalibrasi Fisika** | **CPU / Colab T4** | `liquid_core.py` | `T = 60` (`30` ON, `30` OFF) | Energi stabil saat ON (`mean(\|S_t\|) ∈ [0.05, 0.75]`); `max(\|S_60\|) < 10⁻⁴` saat OFF. | Kalibrasi `α` dan batas `θ_γ`; pastikan `P_idle` nonaktif saat fase OFF. |
| **2. Evaluasi 3 Gerbang** | **Colab T4** | `eval_gates.py` | `T = 25..45` | Peluruhan amplop `d(t)` di Gerbang 2; `EffRank(M_centered) ≥ 12` & akurasi validasi *Linear Probe* `> 90%` di Gerbang 3. | Naikkan `C` dari `1` ke `4`, perbaiki variasi proyeksi `P_t`/`U_t`, cek pemisahan *train/val*. |
| **3. Plastisitas Organik** | **Colab T4** | `plasticity.py` | `T = 30` | Minimal 2–5 slot sub-sel aktif selektif (`g_k > 0.5`); gradien non-nol di `W_base,k`, `W_sub,k`, `θ_thresh,k`. | Turunkan `β_gate` awal ke `2.0`, inisialisasi `θ_thresh` di persentil ke-70 `A_t`, mulai `λ_prune = 10⁻³`. |
| **4. Training End-to-End** | **Colab T4** | `model.py`, `run_experiment.py` | `T = 30..60` | Konvergensi *loss* pada tugas memori sekuensial; *sparsity* `P_t ≤ 15%`; tercatat lengkap di `index.csv`. | Aktifkan `checkpoint_every = 10`, naikkan `λ_s`, perketat *Top-K* (`k = 32`). |

---

## 10. Arsitektur & Prinsip Desain Visualisasi (`syla/viz/`)

Sistem visualisasi dipisahkan total dari *compute graph* PyTorch agar unroll dan `loss.backward()` di GPU T4 tidak terkena *CUDA sync bottleneck*. Seluruh keluaran ditulis ke file portabel di `<run_dir>/` sehingga bisa dibuka baik di Colab maupun di laptop setelah sinkronisasi Drive.

* **Decoupled Pipeline (GPU Buffer → Single Transfer):** Selama loop `t = 0..T`, rekam snapshot menggunakan `.detach()` ke *pre-allocated GPU buffer* `[T, ...]` tanpa memanggil `.cpu().numpy()` di dalam loop. Transfer `.cpu().numpy()` hanya **satu kali** setelah episode selesai, lalu simpan ke `telemetry.npz` + `telemetry_meta.json`.
* **Dual-Mode Rendering Portabel:**
  * **Interactive HTML5 Canvas Player (`viz/replay_player.py`):** Menghasilkan file mandiri `replay.html` (buffer biner `.tobytes()` di-encode ke **Base64** dan didekode di JavaScript dengan `Float32Array`/`Uint16Array`). Mendukung *timeline scrubber*, kontrol 60 FPS, *hover-to-inspect* koordinat `(r, c)`, dan *toggle* layer sinaps. Dapat langsung dibuka di browser laptop maupun di-embed opsional di Colab.
  * **Static Diagnostic Charts (`Matplotlib/PNG`):** Menghasilkan `gates_report.png` dan `plasticity_report.png` beresolusi tinggi di `<run_dir>/`.
* **Detail Modul (`syla/viz/`):**
  * `viz/telemetry.py`: Merekam sampel indeks `0`: `main_grid` (`[T, C, 16, 16]`, `float16` normal / `float32` saat `--debug`), `power_grid` (`[T, C, 16, 16]`), `activity_map` (`[T, C, 16, 16]`), `subcell_attn` (`[T, K, 16, 16]`), `subcell_gates` (`[T, K]`), dan `synapse_map` (`[T, K, 16, 16]` norma L2 per sel; ukuran penuh `~380–760 KB`).
  * `viz/replay_player.py`: 4 viewport sinkron (`S_t` *Cyan→Hitam→Amber*, `P_t` *Hitam→Hijau Neon* + indikator *sparsity* `15%`, `A_t` *Hitam→Ungu→Putih*, dan *Overlay* kontur sub-sel aktif + vektor sinaps).
  * `viz/gate_diagnostics.py`: Grafik energi `symlog` (Gerbang 1, data `float32`), kurva `d(t)` + amplop *Fading Memory* (Gerbang 2), serta spektrum SVD `M_centered` + *Confusion Matrix 8×8* pada data validasi (Gerbang 3).
  * `viz/plasticity_view.py`: *K × T Raster Plot* aktivasi `g_k` vs `β_gate`/`θ_thresh,k`, histogram distribusi `W_eff,k` + rasio *pruning*, dan *Gradient Flow Health Monitor* skala log.

---

## 11. Urutan Eksekusi Implementasi

| Tahap | File Target | Fitur yang Dibangun | Cara Verifikasi |
| :--- | :--- | :--- | :--- |
| **1. Pondasi, Debug & Fisika** | `config.py`, `debug_utils.py`, `tracker.py`, `liquid_core.py`, `tests/test_liquid_core.py` | Profil `cpu_smoke` / `colab_t4`, *invariant guards*, *crash dump*, `index.csv`, gelombang CFL-safe, dan unit test dasar. | Di laptop (CPU): `python -m unittest tests/test_liquid_core.py`; pastikan Gerbang 1 lulus `max(\|S_60\|) < 10⁻⁴`. |
| **2. Telemetry & Replay v1** | `viz/telemetry.py`, `viz/replay_player.py` | Buffer GPU/CPU tanpa sync dalam loop, ekspor `.npz`/`.json`, dan `replay.html` mandiri 3 viewport (`S_t`, `P_t`, `A_t`). | Uji impuls di `(r04, c01)` (`T = 60`), buka `replay.html` di browser laptop, verifikasi riak & *Kill-Switch* mulus 60 FPS. |
| **3. Evaluasi 3 Gerbang** | `eval_gates.py`, `viz/gate_diagnostics.py` | Gerbang 1, Gerbang 2 (*envelope check*), dan Gerbang 3 (*train/val split* + SVD + Probe) beserta `gates_report.png`. | Jalankan `cpu_smoke` di laptop lalu verifikasi penuh di Colab T4 (`--profile colab_t4`) dan cek `index.csv`. |
| **4. Plastisitas, Model & Colab Runner** | `plasticity.py`, `model.py`, `viz/plasticity_view.py`, `colab_runner.ipynb`, `tests/` | *Soft-attention* terskala, Hebbian `einsum`, *Top-K STE*, checkpointing, Viewport 4 overlay, dan notebook runner T4 3-sel. | `unittest` + `cpu_smoke` lulus di laptop → `git push` → eksekusi penuh di Colab T4 dengan seluruh artefak tersimpan otomatis ke Drive. |
