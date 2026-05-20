"""Interactive Streamlit dashboard for Facebook graph community detection."""

from __future__ import annotations

import os
import tempfile

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import plotly.express as px
import streamlit as st
from pyvis.network import Network

from utils import (
    DEFAULT_CONTEXT,
    LOCAL_DATASETS_DIR,
    SNAP_PRESETS,
    SnapError,
    adaptive_defaults,
    betweenness_centrality,
    bridge_nodes_table,
    clear_snap_cache,
    community_sizes,
    compare_algorithms,
    detect_community,
    download_missing_datasets,
    fetch_snap_page,
    find_data_files,
    get_dataset_context,
    graph_summary,
    list_missing_presets,
    load_graph,
    load_local_registry,
    load_snap_dataset,
    modularity_score,
    partition_to_dataframe,
    sample_graph,
    subgraph_by_communities,
    top_nodes_by_degree,
)

LOCAL_REGISTRY = load_local_registry()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_FILE = os.path.join("datasets", "ego-Facebook", "facebook_combined.txt")

_prev_ctx = st.session_state.get("dataset_ctx") or DEFAULT_CONTEXT
st.set_page_config(
    page_title=_prev_ctx.get("page_title", "Graph Community Detection"),
    page_icon=_prev_ctx.get("emoji", "🕸️"),
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Setup banner: trigger initial dataset download if registry is incomplete.
# ---------------------------------------------------------------------------


def _run_setup_download() -> None:
    """Stream-download every missing SNAP preset, with live UI feedback."""
    missing = list_missing_presets()
    if not missing:
        st.success("✅ Semua dataset sudah tersedia.")
        return

    overall = st.progress(0.0, text="Memulai…")
    file_progress = st.progress(0.0, text="")
    log = st.empty()
    total = len(missing)
    succeeded: list[str] = []
    failed: list[tuple[str, str]] = []

    def on_start(label: str, idx: int, n: int) -> None:
        overall.progress((idx - 1) / n, text=f"[{idx}/{n}] {label}")
        file_progress.progress(0.0, text="Mengunduh…")
        log.info(f"⬇️ {label}")

    def on_progress(downloaded: int, total_bytes: int) -> None:
        if total_bytes > 0:
            file_progress.progress(
                min(downloaded / total_bytes, 1.0),
                text=f"{downloaded/1e6:.1f}/{total_bytes/1e6:.1f} MB",
            )
        else:
            file_progress.progress(
                0.5, text=f"Mengunduh… {downloaded/1e6:.1f} MB"
            )

    def on_done(label: str, entry: dict, error: Exception | None) -> None:
        if error is None:
            succeeded.append(label)
            log.success(f"✓ {label} ({entry.get('size_bytes', 0)/1e6:.1f} MB)")
        else:
            failed.append((label, str(error)))
            log.error(f"✗ {label}: {error}")

    download_missing_datasets(
        on_dataset_start=on_start,
        on_progress=on_progress,
        on_dataset_done=on_done,
    )
    overall.progress(1.0, text=f"Selesai · {len(succeeded)} sukses, {len(failed)} gagal")

    st.success(
        f"🎉 Setup selesai! {len(succeeded)} dataset berhasil diunduh dari "
        f"{total}. Klik 'Rerun' atau tekan **R** untuk memuat ulang aplikasi."
    )
    if failed:
        with st.expander(f"⚠️ {len(failed)} dataset gagal"):
            for label, err in failed:
                st.write(f"- **{label}** — {err}")

    if st.button("🔄 Reload aplikasi", type="primary"):
        st.rerun()


_missing_presets = list_missing_presets()
if _missing_presets:
    n_missing = len(_missing_presets)
    n_total = len(SNAP_PRESETS)
    n_have = n_total - n_missing
    first_time = n_have == 0

    with st.container(border=True):
        if first_time:
            st.markdown("## 🚀 Selamat datang!")
            st.markdown(
                f"Aplikasi ini membutuhkan **{n_total} dataset SNAP** sebagai "
                "data bawaan. Belum ada yang terunduh — klik tombol di bawah "
                "untuk memulai setup otomatis."
            )
        else:
            st.markdown("### 📦 Setup dataset")
            st.markdown(
                f"**{n_have} dari {n_total}** dataset sudah ter-cache lokal. "
                f"Sisanya **{n_missing} dataset** belum tersedia."
            )

        with st.expander(f"📋 Lihat {n_missing} dataset yang akan diunduh"):
            for label in _missing_presets:
                st.write(f"- {label}")

        st.caption(
            "Total ukuran: ~2 GB (akan disimpan di folder `datasets/`). "
            "Anda juga bisa menjalankan `python3 download_datasets.py` "
            "dari terminal untuk hasil yang sama."
        )

        cols_setup = st.columns([2, 1, 1])
        with cols_setup[0]:
            run_setup = st.button(
                f"⬇️ Download {n_missing} dataset sekarang",
                type="primary",
                use_container_width=True,
            )
        with cols_setup[1]:
            skip_setup = st.button(
                "Lanjut tanpa setup",
                use_container_width=True,
                help=(
                    "Lanjut ke aplikasi memakai dataset yang sudah ada "
                    "(jika ada) atau mode Upload/URL SNAP."
                ),
            )

        if run_setup:
            _run_setup_download()
            st.stop()
        if first_time and not skip_setup:
            st.info(
                "Tombol setup di atas akan mengunduh semua dataset SNAP yang "
                "dibutuhkan. Atau gunakan tombol kanan untuk masuk aplikasi "
                "dan pakai upload/URL SNAP secara manual."
            )
            st.stop()


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner="Memuat graf...")
def cached_load_graph(path: str) -> nx.Graph:
    return load_graph(path)


@st.cache_data(show_spinner="Mendeteksi komunitas...")
def cached_detect(_G: nx.Graph, resolution: float, seed: int) -> dict:
    return detect_community(_G, resolution=resolution, seed=seed)


@st.cache_data(show_spinner="Menyiapkan sub-graf untuk visualisasi...")
def cached_sample(_G: nx.Graph, max_nodes: int) -> nx.Graph:
    return sample_graph(_G, max_nodes=max_nodes)


@st.cache_data(show_spinner="Membandingkan algoritma...")
def cached_compare(
    _G: nx.Graph,
    algorithms: tuple,
    resolution: float,
    seed: int,
    gn_k: int,
    graph_signature: tuple,
):
    return compare_algorithms(
        _G,
        list(algorithms),
        resolution=resolution,
        seed=seed,
        gn_k=gn_k,
    )


@st.cache_data(show_spinner="Menghitung betweenness centrality...")
def cached_betweenness(
    _G: nx.Graph, sample_size: int | None, seed: int, graph_signature: tuple
):
    return betweenness_centrality(_G, sample_size=sample_size, seed=seed)


# ---------------------------------------------------------------------------
# Sidebar - kontrol pengguna
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## ⚙️ Pengaturan")
    st.caption("Ubah parameter di sini lalu lihat hasilnya pada panel utama.")

    st.markdown("### 📁 Data graf")
    source_mode = st.radio(
        "Sumber data",
        ["Dataset bawaan", "URL SNAP", "Upload file", "Path manual"],
        index=0,
        help=(
            "Pilih cara memuat graf: dataset bawaan, unduh otomatis dari "
            "snap.stanford.edu, unggah file edgelist Anda, atau ketik path."
        ),
    )

    file_path: str | None = None
    uploaded_file = None

    if source_mode == "Dataset bawaan":
        builtin_options: dict[str, dict] = {}

        for key, entry in LOCAL_REGISTRY.items():
            stats = entry.get("stats", {}) or {}
            nodes = stats.get("Nodes")
            edges = stats.get("Edges")
            badge = ""
            if nodes and edges:
                badge = f" — {nodes} node · {edges} edge"
            label = f"🌐 {entry.get('title') or key}{badge}"
            builtin_options[label] = {
                "path": entry["abs_path"],
                "registry_key": key,
                "meta": {
                    "title": entry.get("title"),
                    "page_url": entry.get("page_url"),
                    "file_url": entry.get("file_url"),
                    "stats": stats,
                    "citation": entry.get("citation"),
                    "all_files": entry.get("all_files", []),
                    "local_path": entry["abs_path"],
                    "source": "local-registry",
                },
            }

        ego_dir = os.path.join("datasets", "ego-Facebook", "facebook")
        legacy_files = [
            ("📁 Ego network 0", os.path.join(ego_dir, "0.edges")),
            ("📁 Ego network 107", os.path.join(ego_dir, "107.edges")),
            ("📁 Ego network 348", os.path.join(ego_dir, "348.edges")),
            ("📁 Ego network 414", os.path.join(ego_dir, "414.edges")),
            ("📁 Ego network 686", os.path.join(ego_dir, "686.edges")),
            ("📁 Ego network 698", os.path.join(ego_dir, "698.edges")),
            ("📁 Ego network 1684", os.path.join(ego_dir, "1684.edges")),
            ("📁 Ego network 1912", os.path.join(ego_dir, "1912.edges")),
            ("📁 Ego network 3437", os.path.join(ego_dir, "3437.edges")),
            ("📁 Ego network 3980", os.path.join(ego_dir, "3980.edges")),
        ]
        for label, rel in legacy_files:
            abs_path = os.path.join(BASE_DIR, rel)
            if os.path.exists(abs_path):
                builtin_options[label] = {
                    "path": abs_path,
                    "registry_key": None,
                    "meta": None,
                }

        if not builtin_options:
            st.warning(
                "Belum ada dataset lokal. Jalankan `python3 download_datasets.py` "
                "atau pilih mode lain di atas."
            )
        else:
            choice = st.selectbox(
                "Pilih dataset",
                list(builtin_options.keys()),
                help=(
                    f"Dataset SNAP yang sudah diunduh di folder `datasets/`. "
                    f"Total: {len(LOCAL_REGISTRY)} dataset SNAP + "
                    f"{len(legacy_files)} ego-network."
                ),
            )
            selected = builtin_options[choice]
            file_path = selected["path"]
            st.session_state["builtin_meta"] = selected["meta"]
            st.session_state["active_registry_key"] = selected.get("registry_key")
            st.caption(f"📦 `{os.path.relpath(file_path, BASE_DIR)}`")

    elif source_mode == "URL SNAP":
        st.session_state.pop("active_registry_key", None)
        st.caption(
            "Tempelkan URL halaman dataset dari **snap.stanford.edu/data/** atau "
            "pilih dari preset di bawah. File edge akan diunduh & di-extract otomatis."
        )

        preset_label = st.selectbox(
            "Preset populer",
            ["— Pilih preset (opsional) —", *SNAP_PRESETS.keys()],
            index=0,
        )
        default_url = (
            SNAP_PRESETS[preset_label]
            if preset_label in SNAP_PRESETS
            else st.session_state.get(
                "snap_url_input", "https://snap.stanford.edu/data/ego-Facebook.html"
            )
        )
        snap_url = st.text_input(
            "URL halaman SNAP",
            value=default_url,
            key="snap_url_input",
            help=(
                "Contoh:\n"
                "- https://snap.stanford.edu/data/loc-Gowalla.html\n"
                "- https://snap.stanford.edu/data/email-Enron.html\n"
                "- https://snap.stanford.edu/data/ca-AstroPh.html"
            ),
        )

        advanced_file = None
        with st.expander("⚙️ Lanjutan: pilih file manual"):
            if st.button("🔍 Lihat daftar file di halaman ini"):
                try:
                    page_html = fetch_snap_page(snap_url)
                    files = find_data_files(page_html, snap_url)
                    st.session_state["snap_available_files"] = files
                    if not files:
                        st.warning("Tidak ada file data ditemukan.")
                except SnapError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Gagal memuat halaman: {exc}")

            files_listed = st.session_state.get("snap_available_files", [])
            if files_listed:
                advanced_file = st.selectbox(
                    "File yang akan diunduh",
                    ["— Otomatis (rekomendasi) —", *files_listed],
                )
                if advanced_file == "— Otomatis (rekomendasi) —":
                    advanced_file = None

        cols_dl = st.columns([3, 1])
        with cols_dl[0]:
            do_download = st.button(
                "⬇️ Download & muat", type="primary", use_container_width=True
            )
        with cols_dl[1]:
            if st.button("🗑️", help="Bersihkan cache SNAP", use_container_width=True):
                freed = clear_snap_cache()
                st.toast(f"Cache dibersihkan ({freed / 1e6:.1f} MB)")

        if do_download:
            try:
                progress_bar = st.progress(0.0, text="Memulai…")

                def _progress(downloaded: int, total: int) -> None:
                    if total > 0:
                        progress_bar.progress(
                            min(downloaded / total, 1.0),
                            text=f"Mengunduh… {downloaded/1e6:.1f}/{total/1e6:.1f} MB",
                        )
                    else:
                        progress_bar.progress(
                            0.5, text=f"Mengunduh… {downloaded/1e6:.1f} MB"
                        )

                local_path, meta = load_snap_dataset(
                    snap_url,
                    progress=_progress,
                    file_url_override=advanced_file,
                )
                progress_bar.progress(1.0, text="Selesai ✅")
                st.session_state["snap_path"] = str(local_path)
                st.session_state["snap_meta"] = meta
                st.success(
                    f"✅ **{meta.get('title') or 'Dataset SNAP'}** siap "
                    f"(`{os.path.basename(str(local_path))}`)."
                )
            except SnapError as exc:
                st.error(f"❌ {exc}")
            except Exception as exc:
                st.error(f"❌ Gagal mengunduh: {exc}")

        snap_path = st.session_state.get("snap_path")
        if snap_path and os.path.exists(snap_path):
            file_path = snap_path
            meta = st.session_state.get("snap_meta", {})
            st.caption(
                f"📦 Aktif: `{os.path.basename(snap_path)}` — "
                f"{meta.get('title', '')}"
            )

    elif source_mode == "Upload file":
        st.session_state.pop("active_registry_key", None)
        st.session_state.pop("builtin_meta", None)
        uploaded_file = st.file_uploader(
            "Unggah file edgelist (.txt / .edges / .csv)",
            type=["txt", "edges", "csv"],
            help=(
                "Format: setiap baris berisi dua node yang dipisah spasi, "
                "tab, atau koma. Contoh:\n\n`1 2`\n`1 3`\n`2 5`"
            ),
        )

    else:
        st.session_state.pop("active_registry_key", None)
        st.session_state.pop("builtin_meta", None)
        manual_path = st.text_input("Path file edgelist", DEFAULT_FILE)
        file_path = (
            manual_path
            if os.path.isabs(manual_path)
            else os.path.join(BASE_DIR, manual_path)
        )

    st.divider()
    _about_ctx = st.session_state.get("dataset_ctx") or DEFAULT_CONTEXT
    with st.expander("ℹ️ Tentang aplikasi"):
        st.markdown(
            f"""
            Aplikasi ini membaca graf (mis. dataset SNAP) lalu menemukan
            **{_about_ctx['community_plural']}** — kelompok yang saling
            terhubung erat — menggunakan algoritma **Louvain**.

            Untuk **dataset aktif**:
            - {_about_ctx['node_emoji']} **Node** = {_about_ctx['node']}
            - {_about_ctx['edge_emoji']} **Edge** = {_about_ctx['edge']}
            - 🎨 **Warna** = {_about_ctx['community']} hasil deteksi

            Aplikasi mendukung **10 dataset SNAP** (bawaan, instan),
            **upload file** sendiri, atau **download langsung** dari
            `snap.stanford.edu/data/`. Label, warna, dan deskripsi akan
            menyesuaikan otomatis dengan dataset yang Anda pilih.
            """
        )


# ---------------------------------------------------------------------------
# Handle uploaded file & resolve dataset context EARLY so the page header is
# already correct on the same render (no 1-rerun lag).
# ---------------------------------------------------------------------------

if uploaded_file is not None:
    upload_dir = os.path.join(tempfile.gettempdir(), "kc_uploads")
    os.makedirs(upload_dir, exist_ok=True)
    file_path = os.path.join(upload_dir, uploaded_file.name)
    raw = uploaded_file.getvalue()
    text = raw.decode("utf-8", errors="ignore").replace(",", " ").replace("\t", " ")
    with open(file_path, "w", encoding="utf-8") as fh:
        fh.write(text)

_registry_key = st.session_state.get("active_registry_key")
_snap_url = None
if source_mode == "URL SNAP":
    _snap_meta = st.session_state.get("snap_meta") or {}
    _snap_url = _snap_meta.get("page_url")
    if _snap_url:
        _registry_key = _snap_url.rstrip("/").rsplit("/", 1)[-1].replace(".html", "")
ctx = get_dataset_context(
    registry_key=_registry_key, file_path=file_path, snap_url=_snap_url
)
st.session_state["dataset_ctx"] = ctx


# ---------------------------------------------------------------------------
# Header (dynamic — reflects the currently-selected dataset)
# ---------------------------------------------------------------------------

st.title(f"{ctx['emoji']} {ctx['page_title']}")
st.markdown(
    f"Eksplorasi interaktif **{ctx['domain']}**: temukan "
    f"**{ctx['community_plural']}** secara otomatis dan lihat "
    f"{ctx['node_plural']} yang paling berpengaruh di tiap kelompok."
)

if not file_path or not os.path.exists(file_path):
    if source_mode == "Upload file":
        st.info("⬆️ Unggah file edgelist di sidebar untuk memulai.")
    elif source_mode == "URL SNAP":
        st.info(
            "⬇️ Tempelkan URL halaman SNAP di sidebar dan klik **Download & muat**."
        )
    else:
        st.error(f"❌ File tidak ditemukan: `{file_path}`")
        st.info(
            "Periksa kembali pilihan dataset atau path di sidebar. Path bisa "
            "relatif terhadap folder aplikasi atau path absolut."
        )
    st.stop()


# ---------------------------------------------------------------------------
# Muat graf & hitung adaptive defaults
# ---------------------------------------------------------------------------

G = cached_load_graph(file_path)
n_nodes = G.number_of_nodes()
n_edges = G.number_of_edges()
defaults = adaptive_defaults(n_nodes, n_edges)

if st.session_state.get("applied_defaults_for") != file_path:
    st.session_state["max_nodes_slider"] = int(defaults["max_nodes"])
    st.session_state["layout_choice"] = defaults["default_layout"]
    st.session_state["view_mode_radio"] = defaults["view_mode"]
    st.session_state["applied_defaults_for"] = file_path

with st.sidebar:
    st.markdown("### 🧪 Parameter algoritma")
    resolution = st.slider(
        "Resolusi Louvain",
        min_value=0.5,
        max_value=2.0,
        value=1.0,
        step=0.1,
        help="Nilai lebih kecil → komunitas besar. Nilai lebih besar → komunitas kecil.",
    )
    seed = st.number_input(
        "Random seed", min_value=0, max_value=9999, value=42, step=1
    )

    st.markdown("### 🎨 Visualisasi")
    max_slider_cap = max(2000, min(5000, n_nodes))
    max_nodes = st.slider(
        "Maksimum node yang digambar",
        min_value=50,
        max_value=int(max_slider_cap),
        step=50,
        key="max_nodes_slider",
        help="Graf besar disampel agar tetap enak dilihat.",
    )
    layout_choice = st.selectbox(
        "Tata letak (layout)",
        ["spring", "kamada_kawai", "circular", "random"],
        key="layout_choice",
    )

    size_class = defaults["size_class"]
    badge = {
        "kecil": "🟢 kecil",
        "sedang": "🟡 sedang",
        "besar": "🟠 besar",
        "raksasa": "🔴 raksasa",
    }[size_class]
    st.caption(
        f"Ukuran graf: **{badge}** — default visualisasi otomatis menyesuaikan."
    )


partition = cached_detect(G, resolution=float(resolution), seed=int(seed))
summary = graph_summary(G)
modularity = modularity_score(G, partition)
n_communities = len(set(partition.values()))


# ---------------------------------------------------------------------------
# KPI cards
# ---------------------------------------------------------------------------

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric(
    f"{ctx['node_emoji']} {ctx['node_plural'].capitalize()}",
    f"{summary['nodes']:,}",
    help=f"Jumlah {ctx['node_plural']} (node) dalam graf.",
)
c2.metric(
    f"{ctx['edge_emoji']} {ctx['edge_plural'].capitalize()}",
    f"{summary['edges']:,}",
    help=f"Jumlah {ctx['edge_plural']} (edge) dalam graf.",
)
c3.metric(
    "📊 Rata-rata derajat",
    f"{summary['avg_degree']:.2f}",
    help=f"Rata-rata jumlah {ctx['interaction']} {ctx['node_plural']} lain.",
)
c4.metric(f"🏘️ {ctx['community_plural'].capitalize()}", n_communities)
c5.metric(
    "🏆 Modularitas",
    f"{modularity:.3f}" if modularity == modularity else "—",
    help="0 = acak, mendekati 1 = struktur komunitas sangat jelas.",
)

st.caption(
    f"Density jaringan: **{summary['density']:.5f}** · Derajat maksimum: "
    f"**{summary['max_degree']}** {ctx['edge_plural']}."
)


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

(
    tab_overview,
    tab_graph,
    tab_communities,
    tab_top,
    tab_compare,
    tab_bridge,
    tab_data,
) = st.tabs(
    [
        "📖 Penjelasan",
        "🌐 Visualisasi Graf",
        f"🏘️ {ctx['community_plural'].capitalize()}",
        f"🏆 Top {ctx['node_plural'].capitalize()}",
        "⚖️ Bandingkan Algoritma",
        "🌉 Bridge Node",
        "📥 Data",
    ]
)


with tab_overview:
    snap_meta = None
    if source_mode == "URL SNAP":
        snap_meta = st.session_state.get("snap_meta")
    elif source_mode == "Dataset bawaan":
        snap_meta = st.session_state.get("builtin_meta")

    if snap_meta:
        with st.container(border=True):
            title = snap_meta.get("title") or "Dataset SNAP"
            page_url = snap_meta.get("page_url", "")
            file_url = snap_meta.get("file_url", "")
            st.markdown(f"### 📚 {title}")
            cols_card = st.columns([2, 1])
            with cols_card[0]:
                if page_url:
                    st.markdown(f"🔗 **Halaman SNAP:** [{page_url}]({page_url})")
                if file_url:
                    st.markdown(
                        f"📁 **File:** `{os.path.basename(file_url)}` "
                        f"([sumber]({file_url}))"
                    )
                citation = snap_meta.get("citation")
                if citation:
                    with st.expander("📝 Sitasi resmi"):
                        st.caption(citation)
            with cols_card[1]:
                stats = snap_meta.get("stats") or {}
                if stats:
                    df_stats = pd.DataFrame(
                        list(stats.items())[:12],
                        columns=["Metrik (SNAP)", "Nilai"],
                    )
                    st.dataframe(
                        df_stats, hide_index=True, use_container_width=True
                    )

    st.subheader("Apa yang sedang Anda lihat?")
    st.markdown(
        f"""
        {ctx['intro']}

        **Dataset** yang dimuat berisi **{summary['nodes']:,} {ctx['node_plural']}**
        dan **{summary['edges']:,} {ctx['edge_plural']}**. Setiap
        {ctx['node']} rata-rata {ctx['interaction']} **{summary['avg_degree']:.1f}**
        {ctx['node_plural']} lain.

        Aplikasi ini lalu menjalankan algoritma **Louvain** yang mencari
        {ctx['community_plural']} dengan interaksi internal lebih padat
        daripada ke luar. Hasilnya: **{n_communities} {ctx['community_plural']}**.

        ### Cara membaca metrik di atas
        - **Modularitas** mengukur seberapa "bersih" pemisahan {ctx['community_plural']}.
          Nilai **{modularity:.3f}** {"menunjukkan struktur yang kuat ✅" if modularity >= 0.3 else "menunjukkan struktur yang lemah ⚠️"}.
        - **Derajat maksimum {summary['max_degree']}** berarti ada satu
          {ctx['node']} super-terhubung — kandidat **{ctx['hub']}** dalam jaringan.

        ### Apa yang bisa Anda lakukan?
        1. Buka tab **🌐 Visualisasi Graf** untuk melihat jaringannya.
        2. Pilih {ctx['community']} tertentu di tab **🏘️ {ctx['community_plural'].capitalize()}** untuk fokus.
        3. Temukan **{ctx['hub']}** di tab **🏆 Top {ctx['node_plural'].capitalize()}**.
        4. Coba algoritma lain di tab **⚖️ Bandingkan Algoritma**.
        5. Temukan *penghubung antar {ctx['community_plural']}* di tab **🌉 Bridge Node**.
        6. Unduh hasil deteksi sebagai CSV di tab **📥 Data**.
        """
    )


with tab_graph:
    st.subheader(f"Peta {ctx['domain'].capitalize()}")
    colA, colB = st.columns([3, 1])
    with colB:
        view_mode = st.radio(
            "Mode tampilan",
            ["Interaktif (pyvis)", "Statis (matplotlib)"],
            key="view_mode_radio",
            help=(
                "Mode interaktif memungkinkan zoom, drag, dan hover. "
                "Mode statis lebih cepat untuk graf besar."
            ),
        )
        focus_communities = st.multiselect(
            f"Fokus pada {ctx['community']} tertentu (opsional)",
            options=sorted(set(partition.values())),
            default=[],
            help=f"Kosongkan untuk menampilkan seluruh {ctx['domain']}.",
        )

    if focus_communities:
        G_view, part_view = subgraph_by_communities(G, partition, focus_communities)
    else:
        G_view, part_view = G, partition

    G_draw = cached_sample(G_view, max_nodes=int(max_nodes))
    part_draw = {n: part_view.get(n, 0) for n in G_draw.nodes()}

    with colA:
        st.caption(
            f"Menampilkan **{G_draw.number_of_nodes():,} {ctx['node_plural']}** dan "
            f"**{G_draw.number_of_edges():,} {ctx['edge_plural']}** "
            f"(dari total {G_view.number_of_nodes():,} {ctx['node_plural']})."
        )

        if view_mode.startswith("Interaktif"):
            net = Network(
                height="620px",
                width="100%",
                bgcolor="#ffffff",
                font_color="#222",
                notebook=False,
                cdn_resources="in_line",
            )
            palette = px.colors.qualitative.Set3 + px.colors.qualitative.Pastel
            for node in G_draw.nodes():
                cid = part_draw[node]
                color = palette[cid % len(palette)]
                deg = G_draw.degree(node)
                net.add_node(
                    str(node),
                    label=str(node),
                    color=color,
                    size=8 + min(deg, 40),
                    title=(
                        f"{ctx['node'].capitalize()} {node}<br>"
                        f"{ctx['community'].capitalize()}: #{cid}<br>"
                        f"Derajat: {deg} {ctx['edge_plural']}"
                    ),
                )
            for u, v in G_draw.edges():
                net.add_edge(str(u), str(v), color="#cccccc")
            net.toggle_physics(True)
            net.set_options(
                '{"physics": {"barnesHut": {"gravitationalConstant": -8000,'
                ' "springLength": 120}, "stabilization": {"iterations": 150}},'
                ' "interaction": {"hover": true, "tooltipDelay": 100}}'
            )

            tmp_path = os.path.join(
                tempfile.gettempdir(), f"pyvis_graph_{os.getpid()}.html"
            )
            try:
                net.write_html(tmp_path, notebook=False, open_browser=False)
            except TypeError:
                net.save_graph(tmp_path)
            except AttributeError:
                net.save_graph(tmp_path)
            with open(tmp_path, "r", encoding="utf-8") as fh:
                html = fh.read()
            st.components.v1.html(html, height=640, scrolling=True)
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        else:
            layouts = {
                "spring": lambda g: nx.spring_layout(g, seed=int(seed)),
                "kamada_kawai": nx.kamada_kawai_layout,
                "circular": nx.circular_layout,
                "random": lambda g: nx.random_layout(g, seed=int(seed)),
            }
            pos = layouts[layout_choice](G_draw)
            fig, ax = plt.subplots(figsize=(11, 8))
            colors = [part_draw[n] for n in G_draw.nodes()]
            sizes = [20 + 4 * G_draw.degree(n) for n in G_draw.nodes()]
            nx.draw_networkx_edges(G_draw, pos, alpha=0.2, ax=ax, width=0.6)
            nx.draw_networkx_nodes(
                G_draw,
                pos,
                node_color=colors,
                node_size=sizes,
                cmap=plt.cm.Set3,
                ax=ax,
            )
            if G_draw.number_of_nodes() <= 80:
                nx.draw_networkx_labels(G_draw, pos, font_size=8, ax=ax)
            ax.set_axis_off()
            st.pyplot(fig, clear_figure=True)


with tab_communities:
    st.subheader(f"Distribusi {ctx['node_plural'].capitalize()} per {ctx['community'].capitalize()}")
    df_sizes = community_sizes(partition)
    fig_bar = px.bar(
        df_sizes.head(30),
        x="Komunitas",
        y="Jumlah Anggota",
        color="Jumlah Anggota",
        color_continuous_scale="Tealgrn",
        title=f"30 {ctx['community_plural']} terbesar",
        labels={"Jumlah Anggota": f"Jumlah {ctx['node_plural']}"},
    )
    fig_bar.update_layout(showlegend=False, height=420)
    st.plotly_chart(fig_bar, use_container_width=True)

    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown("#### Ringkasan")
        st.metric(f"Total {ctx['community_plural']}", n_communities)
        st.metric(
            f"{ctx['community'].capitalize()} terbesar",
            int(df_sizes["Jumlah Anggota"].max()),
        )
        st.metric(
            f"Rata-rata {ctx['node_plural']}",
            f"{df_sizes['Jumlah Anggota'].mean():.1f}",
        )
    with col2:
        st.markdown("#### Tabel lengkap")
        st.dataframe(df_sizes, use_container_width=True, height=420)


with tab_top:
    st.subheader(f"{ctx['node_plural'].capitalize()} Paling Berpengaruh")
    st.caption(
        f"Diurutkan berdasarkan **derajat** (jumlah {ctx['edge_plural']}). "
        f"{ctx['node_plural'].capitalize()} dengan derajat tinggi biasanya "
        f"berperan sebagai **{ctx['hub']}**."
    )
    top_n = st.slider(f"Tampilkan top-N {ctx['node_plural']}", 5, 50, 15)
    df_top = top_nodes_by_degree(G, partition, top_n=int(top_n))
    st.dataframe(df_top, use_container_width=True)

    fig_top = px.bar(
        df_top,
        x="Node",
        y="Derajat (koneksi)",
        color="Komunitas",
        title=f"Top {top_n} {ctx['node_plural']} berdasarkan derajat",
    )
    fig_top.update_layout(height=420)
    st.plotly_chart(fig_top, use_container_width=True)


with tab_compare:
    st.subheader(f"Perbandingan Algoritma Deteksi {ctx['community'].capitalize()}")
    st.markdown(
        f"""
        Algoritma berbeda dapat menghasilkan struktur {ctx['community_plural']}
        yang berbeda pada graf yang sama. Tab ini menjalankan beberapa
        algoritma populer lalu membandingkan **jumlah {ctx['community_plural']}**,
        **modularitas**, dan **waktu eksekusi**.

        - **Louvain** — heuristik cepat, modularitas tinggi *(default)*.
        - **Label Propagation** — sangat cepat, hasil acak.
        - **Greedy Modularity** *(Clauset–Newman–Moore)* — deterministik, lambat di graf besar.
        - **Girvan–Newman** — berbasis edge-betweenness; **hanya untuk graf kecil** (≤ ~500 node).
        """
    )

    algo_options = ["Louvain", "Label Propagation"]
    if n_nodes <= 5_000:
        algo_options.append("Greedy Modularity")
    if defaults["allow_girvan"]:
        algo_options.append("Girvan–Newman")

    default_algos = [a for a in ["Louvain", "Label Propagation"] if a in algo_options]
    if "Greedy Modularity" in algo_options and n_nodes <= 3_000:
        default_algos.append("Greedy Modularity")

    selected_algos = st.multiselect(
        "Pilih algoritma untuk dibandingkan",
        algo_options,
        default=default_algos,
    )

    if "Girvan–Newman" not in algo_options:
        st.caption(
            f"ℹ️ Girvan–Newman dinonaktifkan otomatis karena graf "
            f"berukuran {n_nodes:,} node (terlalu lambat)."
        )

    gn_k = 5
    if "Girvan–Newman" in selected_algos:
        gn_k = st.slider(
            "Jumlah komunitas target (Girvan–Newman)",
            min_value=2,
            max_value=20,
            value=5,
        )

    run_compare = st.button("▶️ Jalankan perbandingan", type="primary")

    if run_compare and selected_algos:
        graph_sig = (G.number_of_nodes(), G.number_of_edges())
        df_compare = cached_compare(
            G,
            tuple(selected_algos),
            float(resolution),
            int(seed),
            int(gn_k),
            graph_sig,
        )
        st.dataframe(df_compare, use_container_width=True)

        df_plot = df_compare.dropna(subset=["Modularitas"])
        if not df_plot.empty:
            colp1, colp2 = st.columns(2)
            with colp1:
                fig_mod = px.bar(
                    df_plot,
                    x="Algoritma",
                    y="Modularitas",
                    color="Algoritma",
                    title="Kualitas pemisahan (modularitas)",
                    text_auto=".3f",
                )
                fig_mod.update_layout(showlegend=False, height=380)
                st.plotly_chart(fig_mod, use_container_width=True)
            with colp2:
                fig_n = px.bar(
                    df_plot,
                    x="Algoritma",
                    y="Jumlah Komunitas",
                    color="Algoritma",
                    title="Jumlah komunitas terdeteksi",
                    text_auto=True,
                )
                fig_n.update_layout(showlegend=False, height=380)
                st.plotly_chart(fig_n, use_container_width=True)

            best = df_plot.loc[df_plot["Modularitas"].idxmax()]
            st.success(
                f"🏆 **{best['Algoritma']}** menghasilkan modularitas tertinggi "
                f"({best['Modularitas']:.3f}) dengan "
                f"{int(best['Jumlah Komunitas'])} komunitas dalam "
                f"{best['Waktu (detik)']:.2f} detik."
            )
    elif not selected_algos:
        st.info("Pilih setidaknya satu algoritma di atas.")
    else:
        st.caption("Klik tombol untuk memulai perbandingan.")


with tab_bridge:
    st.subheader(f"{ctx['node_plural'].capitalize()} Jembatan Antar-{ctx['community_plural'].capitalize()}")
    st.markdown(
        f"""
        **Betweenness centrality** mengukur seberapa sering seorang
        {ctx['node']} muncul di jalur terpendek antar {ctx['node_plural']}
        lain. Nilai tinggi → {ctx['node']} ini berperan sebagai **jembatan**
        yang menyatukan beberapa {ctx['community_plural']} berbeda.
        Menghapus *bridge node* sering kali memecah jaringan menjadi beberapa
        bagian.
        """
    )

    adaptive_sample = defaults["betweenness_sample"]
    use_sample_default = adaptive_sample is not None
    sample_default = int(adaptive_sample) if adaptive_sample else min(400, n_nodes)

    cbb1, cbb2 = st.columns(2)
    with cbb1:
        approx = st.checkbox(
            "Gunakan aproksimasi (sampling)",
            value=use_sample_default,
            help=(
                "Untuk graf besar, hitungan eksak bisa lambat. Sampling "
                "mempercepat tanpa banyak mengubah ranking node teratas."
            ),
        )
    with cbb2:
        sample_size = st.slider(
            "Ukuran sampel sumber",
            min_value=50,
            max_value=max(50, min(2000, n_nodes)),
            value=min(sample_default, max(50, min(2000, n_nodes))),
            step=50,
            disabled=not approx,
        )

    top_b = st.slider("Tampilkan top-N bridge", 5, 50, 15)
    run_bridge = st.button("🔎 Hitung bridge node", type="primary")

    if run_bridge:
        graph_sig = (G.number_of_nodes(), G.number_of_edges())
        centrality = cached_betweenness(
            G,
            int(sample_size) if approx else None,
            int(seed),
            graph_sig,
        )
        df_bridge = bridge_nodes_table(G, partition, centrality, top_n=int(top_b))
        st.dataframe(df_bridge, use_container_width=True)

        fig_bridge = px.bar(
            df_bridge,
            x="Node",
            y="Betweenness",
            color="Komunitas",
            hover_data=["Derajat", "Komunitas tetangga lain"],
            title=f"Top {top_b} bridge node",
        )
        fig_bridge.update_layout(height=420)
        st.plotly_chart(fig_bridge, use_container_width=True)

        st.markdown("#### 🌐 Sorot bridge node di graf")
        bridge_set = set(df_bridge["Node"].tolist())
        G_b = cached_sample(G, max_nodes=int(max_nodes))
        part_b = {n: partition.get(n, 0) for n in G_b.nodes()}

        net_b = Network(
            height="560px",
            width="100%",
            bgcolor="#ffffff",
            font_color="#222",
            notebook=False,
            cdn_resources="in_line",
        )
        palette = px.colors.qualitative.Set3 + px.colors.qualitative.Pastel
        for node in G_b.nodes():
            cid = part_b[node]
            is_bridge = node in bridge_set
            color = "#e63946" if is_bridge else palette[cid % len(palette)]
            deg = G_b.degree(node)
            size = (16 if is_bridge else 6) + min(deg, 40)
            net_b.add_node(
                str(node),
                label=str(node) if is_bridge else "",
                color=color,
                size=size,
                title=(
                    f"{ctx['node'].capitalize()} {node}<br>"
                    f"{ctx['community'].capitalize()}: #{cid}<br>"
                    f"Derajat: {deg}<br>Bridge: {'YA' if is_bridge else 'tidak'}"
                ),
            )
        for u, v in G_b.edges():
            edge_color = "#e63946" if (u in bridge_set or v in bridge_set) else "#dddddd"
            net_b.add_edge(str(u), str(v), color=edge_color)
        net_b.toggle_physics(True)

        tmp_path_b = os.path.join(
            tempfile.gettempdir(), f"pyvis_bridge_{os.getpid()}.html"
        )
        try:
            net_b.write_html(tmp_path_b, notebook=False, open_browser=False)
        except (TypeError, AttributeError):
            net_b.save_graph(tmp_path_b)
        with open(tmp_path_b, "r", encoding="utf-8") as fh:
            html_b = fh.read()
        st.components.v1.html(html_b, height=580, scrolling=True)
        try:
            os.unlink(tmp_path_b)
        except OSError:
            pass

        st.caption(
            "Node merah = *bridge node* dengan betweenness tertinggi. "
            "Edge merah = sisi yang menyentuh bridge node."
        )
    else:
        st.caption(
            "Klik tombol untuk menjalankan analisis. "
            f"Graf ini memiliki **{n_nodes:,} node** — "
            f"{'gunakan sampling untuk hasil cepat.' if n_nodes > 800 else 'hitungan eksak masih cepat.'}"
        )


with tab_data:
    st.subheader("Unduh Hasil")
    df_part = partition_to_dataframe(partition)
    st.dataframe(df_part.head(200), use_container_width=True, height=320)
    st.caption(f"Menampilkan 200 baris pertama dari {len(df_part):,} total.")

    csv_part = df_part.to_csv(index=False).encode("utf-8")
    csv_sizes = community_sizes(partition).to_csv(index=False).encode("utf-8")

    cdl1, cdl2 = st.columns(2)
    cdl1.download_button(
        "⬇️ Unduh node-komunitas (CSV)",
        data=csv_part,
        file_name="partition.csv",
        mime="text/csv",
        use_container_width=True,
    )
    cdl2.download_button(
        "⬇️ Unduh ringkasan komunitas (CSV)",
        data=csv_sizes,
        file_name="community_sizes.csv",
        mime="text/csv",
        use_container_width=True,
    )

st.divider()
st.caption(
    "Dibangun dengan Streamlit · NetworkX · python-louvain · PyVis · Plotly."
)
