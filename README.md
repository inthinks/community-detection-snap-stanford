# 🕸️ Graph Community Detection

Aplikasi **Streamlit** interaktif untuk menjelajahi struktur komunitas pada
graf jaringan sosial / kolaborasi / web menggunakan algoritma **Louvain**,
**Label Propagation**, **Greedy Modularity**, dan **Girvan–Newman**.
Datang dengan **43 dataset SNAP** Stanford siap pakai dan dukungan
download otomatis dari `snap.stanford.edu/data/`.

---

## ✨ Fitur

- 🌐 **43 dataset bawaan** dari SNAP Stanford — Social, Communication,
  Citation, Collaboration, Web, Amazon co-purchasing, P2P, Road,
  Location-based, dan Ground-truth Communities (total ~2 GB).
- 🚀 **Auto-setup** — saat pertama dijalankan, aplikasi menampilkan
  *welcome screen* dengan tombol untuk mengunduh seluruh dataset.
- 🧠 **Adaptive UI** — semua label, judul, ikon, dan metrik berubah
  otomatis sesuai dataset (Facebook → "pengguna", DBLP → "peneliti",
  Amazon → "produk", web-Google → "halaman web", dst.).
- 📊 **5 visualisasi** sekaligus dalam tab: penjelasan otomatis, peta
  jaringan (statis matplotlib / interaktif PyVis), distribusi komunitas,
  top influencer, perbandingan algoritma, bridge node.
- 🌉 **Bridge node analysis** dengan betweenness centrality
  (eksak / sampling Brandes untuk graf besar).
- ⚖️ **Perbandingan multi-algoritma** — bandingkan Louvain vs
  Label Propagation vs Greedy Modularity vs Girvan–Newman
  pada graf yang sama dengan modularitas + waktu eksekusi.
- 📥 **Ekspor** hasil partisi (node→komunitas) sebagai CSV.
- ⬇️ **URL SNAP mode** — tempel URL apapun dari
  `snap.stanford.edu/data/` dan aplikasi otomatis download + parse + load.
- ⚙️ **Adaptive defaults** — slider max-node, sampling betweenness,
  layout, dan mode visual otomatis menyesuaikan ukuran graf.

---

## 📦 Instalasi

```bash
# 1. Clone / copy repo ini
cd kc/

# 2. (opsional tapi disarankan) buat virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependency
pip install -r requirements.txt

# 4. (opsional) pre-download semua dataset dari terminal
#    Jika dilewati, aplikasi akan menawarkan setup otomatis saat dibuka.
python3 download_datasets.py

# 5. Jalankan aplikasi
streamlit run main.py
```

Buka [http://localhost:8501](http://localhost:8501) di browser Anda.

### Dependency utama

| Paket            | Fungsi                                          |
|------------------|-------------------------------------------------|
| `streamlit`      | UI web interaktif                               |
| `networkx`       | Struktur graf & algoritma standar               |
| `python-louvain` | Implementasi Louvain (`community` package)      |
| `matplotlib`     | Visualisasi graf statis                         |
| `plotly`         | Chart interaktif (bar, distribusi komunitas)    |
| `pyvis`          | Visualisasi graf interaktif (zoom, drag, hover) |
| `pandas`         | Manipulasi tabel & ekspor CSV                   |

---

## 🚀 Quick Start

1. Buka aplikasi → jika `datasets/` kosong, akan muncul **Welcome screen**
   dengan tombol **⬇️ Download semua dataset**. Klik untuk pre-download
   semua 43 dataset (~2 GB, butuh ~5 menit di koneksi cepat).
2. Setelah setup selesai, klik **🔄 Reload aplikasi**.
3. Di sidebar, pilih sumber data:
   - **Dataset bawaan** — dropdown 43 dataset SNAP + 10 ego-network legacy.
   - **URL SNAP** — tempel URL halaman SNAP, app auto-download.
   - **Upload file** — unggah edgelist sendiri (.txt/.csv/.edges).
   - **Path manual** — ketik path absolut/relatif.
4. Eksplorasi tab:
   - 📖 **Penjelasan** — narasi otomatis + dataset card.
   - 🌐 **Visualisasi Graf** — peta jaringan (default: statis matplotlib).
   - 🏘️ **Komunitas** — distribusi & ukuran tiap komunitas.
   - 🏆 **Top Node** — node paling berpengaruh.
   - ⚖️ **Bandingkan Algoritma** — head-to-head 2–4 algoritma.
   - 🌉 **Bridge Node** — penghubung antar komunitas.
   - 📥 **Data** — unduh hasil sebagai CSV.

---

## 📚 Daftar dataset bawaan

| Kategori | Dataset | Nodes | Edges |
|----------|---------|-------|-------|
| **Social** | ego-Facebook | 4 039 | 88 234 |
| | ego-Twitter | 81 306 | 1 768 149 |
| | ego-Gplus | 107 614 | 13 673 453 |
| | soc-Epinions1 | 75 879 | 508 837 |
| | soc-Slashdot0811 | 77 360 | 905 468 |
| | soc-Slashdot0922 | 82 168 | 948 464 |
| | wiki-Vote | 7 115 | 103 689 |
| | soc-sign-bitcoin-otc | 5 881 | 35 592 |
| | soc-sign-bitcoin-alpha | 3 783 | 24 186 |
| **Ground-truth communities** | com-DBLP | 317 080 | 1 049 866 |
| | com-Amazon | 334 863 | 925 872 |
| | com-Youtube | 1 134 890 | 2 987 624 |
| | email-Eu-core | 1 005 | 25 571 |
| **Communication** | email-EuAll | 265 214 | 420 045 |
| | email-Enron | 36 692 | 183 831 |
| **Citation** | cit-HepPh | 34 546 | 421 578 |
| | cit-HepTh | 27 770 | 352 807 |
| **Collaboration** | ca-AstroPh | 18 772 | 198 110 |
| | ca-CondMat | 23 133 | 93 497 |
| | ca-GrQc | 5 242 | 14 496 |
| | ca-HepPh | 12 008 | 118 521 |
| | ca-HepTh | 9 877 | 25 998 |
| **Web** | web-BerkStan | 685 230 | 7 600 595 |
| | web-Google | 875 713 | 5 105 039 |
| | web-NotreDame | 325 729 | 1 497 134 |
| | web-Stanford | 281 903 | 2 312 497 |
| **Amazon co-purchase** | amazon0302 | 262 111 | 1 234 877 |
| | amazon0312 | 400 727 | 3 200 440 |
| | amazon0505 | 410 236 | 3 356 824 |
| | amazon0601 | 403 394 | 3 387 388 |
| **Internet P2P** | p2p-Gnutella04..31 | 6k–63k | 21k–148k |
| **Road** | roadNet-PA | 1 088 092 | 1 541 898 |
| | roadNet-TX | 1 379 917 | 1 921 660 |
| **Location** | loc-Gowalla | 196 591 | 950 327 |
| | loc-Brightkite | 58 228 | 214 078 |

Semua dataset bersumber dari [SNAP Stanford](https://snap.stanford.edu/data/).

---

## 🗂️ Struktur project

```
kc/
├── main.py                       # Entry point Streamlit app
├── utils.py                      # Loader, algoritma, SNAP fetcher, context
├── download_datasets.py          # Skrip standalone pre-download (stdlib-only)
├── requirements.txt              # Dependency Python
├── README.md                     # Dokumen ini
├── .gitignore                    # Mengabaikan datasets/ + cache + venv + OS
│
└── datasets/                     # Dataset SNAP siap pakai (di-ignore git)
    ├── registry.json             # Metadata 43 dataset (judul, stats, file)
    ├── ego-Facebook/
    │   ├── facebook_combined.txt # File edge utama
    │   └── facebook/             # Ego-network individual (0.edges, 107.edges, …)
    ├── loc-Gowalla/
    │   └── loc-gowalla_edges.txt
    └── …                         # 41 dataset lainnya
```

> **Catatan**: Folder `datasets/` **tidak di-commit** ke git. Saat pertama
> kali clone, gunakan tombol **⬇️ Download semua dataset** di welcome
> screen aplikasi, atau jalankan `python3 download_datasets.py` dari
> terminal untuk mengunduh seluruh 43 dataset (~2 GB).

---

## 🧠 Konsep utama

### Adaptive context (`utils.DATASET_CONTEXT`)

Tiap dataset punya **kamus terminologi** sendiri yang menyesuaikan UI:

```python
"ego-Facebook": {"node": "pengguna Facebook", "edge": "pertemanan",  ...},
"email-Enron":  {"node": "karyawan",           "edge": "email",       ...},
"ca-AstroPh":   {"node": "astrofisikawan",     "edge": "co-authorship", ...},
```

Untuk dataset tanpa entri eksplisit, ada **category-based fallback** yang
menyimpulkan domain dari prefix slug (`cit-*`, `web-*`, `p2p-*`, dst.) —
jadi label tetap masuk akal untuk dataset baru yang ditambahkan.

### Adaptive defaults (`utils.adaptive_defaults`)

Setiap kali user pindah dataset, slider visualisasi dan parameter
betweenness otomatis menyesuaikan:

| Ukuran     | Nodes        | Max nodes draw | Betweenness sample | Girvan–Newman | Default view |
|------------|--------------|----------------|--------------------|---------------|--------------|
| 🟢 kecil   | < 1 000      | 600            | eksak              | aktif         | statis       |
| 🟡 sedang  | < 20 000     | 800            | 400                | nonaktif      | statis       |
| 🟠 besar   | < 100 000    | 1 200          | 250                | nonaktif      | statis       |
| 🔴 raksasa | ≥ 100 000    | 1 500          | 150                | nonaktif      | statis       |

### Sampling cerdas (`utils.sample_graph`)

Graf besar tidak dirender penuh — sebagai gantinya:
1. Ambil komponen tersambung terbesar.
2. BFS dari node dengan derajat tertinggi sampai `max_nodes` tercapai.

Hasil: gambar yang lebih informatif daripada sampling acak.

---

## 🛠️ Skrip CLI

### Pre-download semua dataset

```bash
python3 download_datasets.py            # Idempotent — skip file yang sudah ada
python3 download_datasets.py --force    # Re-download
python3 download_datasets.py --only amazon p2p  # Filter substring
```

Skrip ini hanya membutuhkan **standard library Python** — bisa dijalankan
sebelum `pip install`.

### Re-build registry

Jika file `datasets/registry.json` rusak atau hilang:

```bash
python3 download_datasets.py            # Akan rebuild registry tanpa unduh ulang
```

---

## ➕ Menambahkan dataset baru

### Opsi A — lewat UI (sekali pakai)

Sidebar → **URL SNAP** → tempel URL halaman SNAP → klik **Download & muat**.
File akan disimpan ke `~/.cache/kc_snap/` (tidak masuk ke registry bawaan).

### Opsi B — tambah ke katalog permanen

1. Edit `utils.py`, tambahkan entri ke `SNAP_PRESETS`:
   ```python
   "[Social] my-new-dataset (Xk) — Deskripsi": "https://snap.stanford.edu/data/my-dataset.html",
   ```
2. Sinkronkan ke `download_datasets.py` (dictionary dengan nama yang sama).
3. (Opsional) Tambah context khusus di `DATASET_CONTEXT` agar UI memakai
   istilah domain-specific. Jika dilewati, fallback kategori akan dipakai.
4. Jalankan `python3 download_datasets.py` untuk mengunduh.
5. Restart Streamlit.

---

## 🔍 Algoritma yang tersedia

| Algoritma | Kelebihan | Batasan |
|-----------|-----------|---------|
| **Louvain** *(default)* | Cepat, modularitas tinggi, skalable | Heuristik — bisa berubah antar run |
| **Label Propagation** | Sangat cepat | Hasil tidak deterministik |
| **Greedy Modularity** (Clauset–Newman–Moore) | Deterministik | Lambat di graf besar |
| **Girvan–Newman** | Interpretasi cantik via edge-betweenness | O(m²n) — hanya graf ≤ 1 000 node |

---

## 🧪 Pengujian cepat

Smoke-test parser (tanpa networkx):

```bash
python3 -c "
import sys
class Stub:
    def __getattr__(self, n): return Stub()
    def __call__(self, *a, **k): return Stub()
for m in ('networkx', 'pandas', 'community'): sys.modules[m] = Stub()
import importlib.util
spec = importlib.util.spec_from_file_location('utils', 'utils.py')
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
print('Presets:', len(mod.SNAP_PRESETS))
print('Registry:', len(mod.load_local_registry()))
"
```

---

## 📝 Lisensi & sitasi

- **Aplikasi**: gunakan bebas untuk riset, pendidikan, atau eksplorasi.
- **Dataset SNAP**: ikuti aturan sitasi SNAP:
  ```bibtex
  @misc{snapnets,
    author       = {Jure Leskovec and Andrej Krevl},
    title        = {SNAP Datasets: Stanford Large Network Dataset Collection},
    howpublished = {\url{http://snap.stanford.edu/data}},
    year         = 2014
  }
  ```

---

## 🙏 Credits

- Dataset: [Stanford Network Analysis Project (SNAP)](https://snap.stanford.edu/data/) — Jure Leskovec & Andrej Krevl
- Algoritma Louvain: [Vincent D. Blondel et al.](https://arxiv.org/abs/0803.0476)
- Library: NetworkX, python-louvain, Streamlit, PyVis, Plotly, Matplotlib
