"""Utility functions for loading the graph and analyzing communities."""

from __future__ import annotations

import gzip
import html as _html
import io
import itertools
import json
import os
import re
import shutil
import time
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import networkx as nx
import pandas as pd
import community as community_louvain

# Project paths
_PROJECT_DIR = Path(__file__).resolve().parent
LOCAL_DATASETS_DIR = _PROJECT_DIR / "datasets"
LOCAL_REGISTRY_PATH = LOCAL_DATASETS_DIR / "registry.json"


def load_graph(path: str) -> nx.Graph:
    """Load an edgelist file into an undirected NetworkX graph.

    Robust to:
    - SNAP-style headers (lines starting with ``#``)
    - Common separators (whitespace, tab, comma)
    - Extra columns after source/target (e.g. signed networks have
      ``src,dst,rating,time`` — only the first two are used).
    """
    sample_lines: List[str] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            sample_lines.append(stripped)
            if len(sample_lines) >= 5:
                break

    delimiter: Optional[str] = None
    if sample_lines:
        first = sample_lines[0]
        if "," in first:
            delimiter = ","
        elif "\t" in first:
            delimiter = "\t"

    G = nx.Graph()
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if delimiter is None:
                parts = stripped.split()
            else:
                parts = stripped.split(delimiter)
            if len(parts) < 2:
                continue
            u, v = parts[0].strip(), parts[1].strip()
            if not u or not v or u == v:
                continue
            G.add_edge(u, v)
    return G


def sample_graph(G: nx.Graph, max_nodes: int, seed: int = 42) -> nx.Graph:
    """Return the largest connected component capped to ``max_nodes`` nodes.

    Large social graphs are unreadable when drawn in full. We keep the densest
    connected component and, if it is still too big, take a BFS-based sample
    around a high-degree seed so the result remains visually meaningful.
    """
    if G.number_of_nodes() <= max_nodes:
        return G

    components = sorted(nx.connected_components(G), key=len, reverse=True)
    H = G.subgraph(components[0]).copy()

    if H.number_of_nodes() <= max_nodes:
        return H

    seed_node = max(H.degree, key=lambda x: x[1])[0]
    visited = {seed_node}
    frontier = [seed_node]
    while frontier and len(visited) < max_nodes:
        next_frontier: List[str] = []
        for node in frontier:
            for nbr in H.neighbors(node):
                if nbr not in visited:
                    visited.add(nbr)
                    next_frontier.append(nbr)
                    if len(visited) >= max_nodes:
                        break
            if len(visited) >= max_nodes:
                break
        frontier = next_frontier

    return H.subgraph(visited).copy()


def detect_community(G: nx.Graph, resolution: float = 1.0, seed: int = 42) -> Dict[str, int]:
    """Run the Louvain community detection algorithm."""
    return community_louvain.best_partition(G, resolution=resolution, random_state=seed)


def graph_summary(G: nx.Graph) -> Dict[str, float]:
    """Compute a compact set of summary statistics for the graph."""
    n = G.number_of_nodes()
    m = G.number_of_edges()
    degrees = [d for _, d in G.degree()]
    avg_degree = (sum(degrees) / n) if n else 0.0
    density = nx.density(G) if n > 1 else 0.0

    return {
        "nodes": n,
        "edges": m,
        "avg_degree": avg_degree,
        "max_degree": max(degrees) if degrees else 0,
        "density": density,
    }


def community_sizes(partition: Dict[str, int]) -> pd.DataFrame:
    """Return a DataFrame describing the size of every detected community."""
    counts = Counter(partition.values())
    rows = [
        {"Komunitas": f"#{cid}", "Jumlah Anggota": size}
        for cid, size in sorted(counts.items(), key=lambda x: -x[1])
    ]
    return pd.DataFrame(rows)


def modularity_score(G: nx.Graph, partition: Dict[str, int]) -> float:
    """Compute the modularity of the partition (higher = better separated)."""
    try:
        return community_louvain.modularity(partition, G)
    except Exception:
        return float("nan")


def top_nodes_by_degree(
    G: nx.Graph, partition: Dict[str, int], top_n: int = 10
) -> pd.DataFrame:
    """List the most-connected nodes alongside their community."""
    rows = [
        {"Node": node, "Derajat (koneksi)": deg, "Komunitas": f"#{partition.get(node, '-')}"}
        for node, deg in G.degree()
    ]
    df = pd.DataFrame(rows).sort_values("Derajat (koneksi)", ascending=False)
    return df.head(top_n).reset_index(drop=True)


def partition_to_dataframe(partition: Dict[str, int]) -> pd.DataFrame:
    """Flatten the partition mapping into a downloadable DataFrame."""
    return pd.DataFrame(
        [{"node": node, "community": cid} for node, cid in partition.items()]
    )


def subgraph_by_communities(
    G: nx.Graph, partition: Dict[str, int], community_ids: List[int]
) -> Tuple[nx.Graph, Dict[str, int]]:
    """Return the subgraph induced by the selected community IDs."""
    nodes = [n for n, c in partition.items() if c in community_ids]
    H = G.subgraph(nodes).copy()
    sub_partition = {n: partition[n] for n in nodes}
    return H, sub_partition


# ---------------------------------------------------------------------------
# Alternative community detection algorithms
# ---------------------------------------------------------------------------


def _communities_to_partition(communities) -> Dict[str, int]:
    """Convert an iterable of sets/lists of nodes into a node→community mapping."""
    partition: Dict[str, int] = {}
    for cid, nodes in enumerate(communities):
        for node in nodes:
            partition[node] = cid
    return partition


def detect_label_propagation(G: nx.Graph, seed: int = 42) -> Dict[str, int]:
    """Asynchronous Label Propagation — very fast, non-deterministic."""
    communities = nx.community.asyn_lpa_communities(G, seed=seed)
    return _communities_to_partition(communities)


def detect_greedy_modularity(G: nx.Graph) -> Dict[str, int]:
    """Clauset–Newman–Moore greedy modularity maximization."""
    communities = nx.community.greedy_modularity_communities(G)
    return _communities_to_partition(communities)


def detect_girvan_newman(G: nx.Graph, k: int = 5) -> Dict[str, int]:
    """Girvan–Newman edge-betweenness algorithm (slow — small graphs only).

    Returns the partition after ``k - 1`` splits, yielding up to ``k`` groups.
    """
    if G.number_of_nodes() == 0:
        return {}
    gen = nx.community.girvan_newman(G)
    last = None
    for communities in itertools.islice(gen, k - 1):
        last = communities
    if last is None:
        last = [set(G.nodes())]
    return _communities_to_partition(last)


def run_algorithm(
    name: str, G: nx.Graph, *, resolution: float = 1.0, seed: int = 42, gn_k: int = 5
) -> Tuple[Dict[str, int], float]:
    """Run a community detection algorithm and time it.

    Returns (partition, elapsed_seconds).
    """
    t0 = time.perf_counter()
    if name == "Louvain":
        part = detect_community(G, resolution=resolution, seed=seed)
    elif name == "Label Propagation":
        part = detect_label_propagation(G, seed=seed)
    elif name == "Greedy Modularity":
        part = detect_greedy_modularity(G)
    elif name == "Girvan–Newman":
        part = detect_girvan_newman(G, k=gn_k)
    else:
        raise ValueError(f"Unknown algorithm: {name}")
    elapsed = time.perf_counter() - t0
    return part, elapsed


def compare_algorithms(
    G: nx.Graph,
    names: List[str],
    *,
    resolution: float = 1.0,
    seed: int = 42,
    gn_k: int = 5,
) -> pd.DataFrame:
    """Run several algorithms on the same graph and return a comparison table."""
    rows = []
    for name in names:
        try:
            part, elapsed = run_algorithm(
                name, G, resolution=resolution, seed=seed, gn_k=gn_k
            )
            rows.append(
                {
                    "Algoritma": name,
                    "Jumlah Komunitas": len(set(part.values())),
                    "Modularitas": modularity_score(G, part),
                    "Waktu (detik)": round(elapsed, 3),
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "Algoritma": name,
                    "Jumlah Komunitas": None,
                    "Modularitas": None,
                    "Waktu (detik)": None,
                    "Error": str(exc),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Centrality / bridge node analysis
# ---------------------------------------------------------------------------


def betweenness_centrality(
    G: nx.Graph, sample_size: int | None = None, seed: int = 42
) -> Dict[str, float]:
    """Compute (approximate) betweenness centrality.

    For large graphs, pass ``sample_size`` (e.g. 200) to use the Brandes
    approximation by sampling source nodes.
    """
    if sample_size is not None and sample_size < G.number_of_nodes():
        return nx.betweenness_centrality(G, k=sample_size, seed=seed, normalized=True)
    return nx.betweenness_centrality(G, normalized=True)


def bridge_nodes_table(
    G: nx.Graph,
    partition: Dict[str, int],
    centrality: Dict[str, float],
    top_n: int = 15,
) -> pd.DataFrame:
    """Rank nodes by betweenness and count their external connections.

    A node with high betweenness *and* many neighbours in other communities
    typically acts as a *bridge* connecting different parts of the network.
    """
    rows = []
    for node, score in centrality.items():
        my_comm = partition.get(node)
        neighbour_comms = {partition.get(nb) for nb in G.neighbors(node)}
        external = len(neighbour_comms - {my_comm})
        rows.append(
            {
                "Node": node,
                "Betweenness": score,
                "Komunitas": f"#{my_comm}" if my_comm is not None else "-",
                "Derajat": G.degree(node),
                "Komunitas tetangga lain": external,
            }
        )
    df = pd.DataFrame(rows).sort_values("Betweenness", ascending=False)
    return df.head(top_n).reset_index(drop=True)


# ---------------------------------------------------------------------------
# SNAP dataset auto-loader
# ---------------------------------------------------------------------------

SNAP_CACHE_DIR = Path.home() / ".cache" / "kc_snap"
_SNAP_USER_AGENT = "Mozilla/5.0 (compatible; KC-Graph-App/1.0)"
_SNAP_ALLOWED_HOSTS = ("snap.stanford.edu",)


class SnapError(RuntimeError):
    """Raised when SNAP dataset download / parsing fails."""


def _http_get(url: str, timeout: int = 60, progress: Optional[Callable[[int, int], None]] = None) -> bytes:
    """HTTP GET with optional progress callback ``progress(downloaded, total)``."""
    req = urllib.request.Request(url, headers={"User-Agent": _SNAP_USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        buf = io.BytesIO()
        chunk = 64 * 1024
        downloaded = 0
        while True:
            data = resp.read(chunk)
            if not data:
                break
            buf.write(data)
            downloaded += len(data)
            if progress:
                try:
                    progress(downloaded, total)
                except Exception:
                    pass
        return buf.getvalue()


def _validate_snap_host(url: str) -> None:
    host = urllib.parse.urlparse(url).netloc.lower()
    if not any(host == h or host.endswith("." + h) for h in _SNAP_ALLOWED_HOSTS):
        raise SnapError(
            f"Host '{host}' tidak diizinkan. Gunakan URL dari snap.stanford.edu"
        )


def fetch_snap_page(url: str) -> str:
    """Download the HTML body of a SNAP dataset page."""
    _validate_snap_host(url)
    return _http_get(url, timeout=30).decode("utf-8", errors="ignore")


_DATA_LINK_RE = re.compile(
    r'href=["\']([^"\']+\.(?:txt|csv|tsv|edges|net|gml|mtx)(?:\.gz|\.bz2|\.zip)?)["\']',
    re.IGNORECASE,
)


def find_data_files(page_html: str, base_url: str) -> List[str]:
    """Return absolute URLs of all data files linked in the SNAP page."""
    raw = _DATA_LINK_RE.findall(page_html)
    out: List[str] = []
    seen: set = set()
    for u in raw:
        absolute = urllib.parse.urljoin(base_url, _html.unescape(u))
        if absolute not in seen:
            seen.add(absolute)
            out.append(absolute)
    return out


def pick_edge_file(urls: List[str]) -> str:
    """Pick the most likely edge/network file from a list of SNAP URLs.

    Priority: filenames containing ``edge``/``ungraph``/``network``/
    ``combined``. Avoids check-in / feature / circles / cmty / readme files.
    """
    if not urls:
        raise SnapError("Halaman SNAP tidak berisi file data yang dapat dikenali.")
    bad = ("checkin", "feat", "circles", "egofeat", "featnames", "readme",
           "license", "cmty", "tmtag")
    very_good = ("ungraph", "edges", "edge", "combined", "network")
    good = ("graph", "txt", "snap")
    scored: List[Tuple[int, str]] = []
    for u in urls:
        name = u.rsplit("/", 1)[-1].lower()
        if any(b in name for b in bad):
            continue
        score = sum((3 if g in name else 0) for g in very_good)
        score += sum((1 if g in name else 0) for g in good)
        scored.append((score, u))
    if not scored:
        return urls[0]
    scored.sort(key=lambda x: (-x[0], len(x[1])))
    return scored[0][1]


def parse_snap_stats(page_html: str) -> Dict[str, object]:
    """Extract page title, the 'Dataset statistics' table, and citation text."""
    title_m = re.search(r"<h1[^>]*>(.*?)</h1>", page_html, re.IGNORECASE | re.DOTALL)
    title = re.sub(r"<[^>]+>", "", title_m.group(1)).strip() if title_m else ""

    stats: Dict[str, str] = {}
    for label, value in re.findall(
        r"<tr>\s*<td[^>]*>(.*?)</td>\s*<td[^>]*>(.*?)</td>\s*</tr>",
        page_html,
        re.IGNORECASE | re.DOTALL,
    ):
        k = re.sub(r"<[^>]+>", "", label).strip()
        v = re.sub(r"<[^>]+>", "", value).strip()
        if k and v and len(k) < 80:
            stats[k] = v

    citation = ""
    cite_m = re.search(
        r"citation.*?<(?:ul|p)[^>]*>(.*?)</(?:ul|p)>",
        page_html,
        re.IGNORECASE | re.DOTALL,
    )
    if cite_m:
        citation = re.sub(r"<[^>]+>", " ", cite_m.group(1))
        citation = re.sub(r"\s+", " ", citation).strip()

    return {"title": title, "stats": stats, "citation": citation}


def download_and_extract(
    file_url: str,
    cache_dir: Path = SNAP_CACHE_DIR,
    progress: Optional[Callable[[int, int], None]] = None,
) -> Path:
    """Download a SNAP data file and transparently un-gzip / unzip it.

    Files are cached locally so re-runs are instant.
    """
    _validate_snap_host(file_url)
    cache_dir.mkdir(parents=True, exist_ok=True)

    name = file_url.rsplit("/", 1)[-1] or "snap_download"
    raw_path = cache_dir / name

    if not raw_path.exists() or raw_path.stat().st_size == 0:
        data = _http_get(file_url, timeout=600, progress=progress)
        raw_path.write_bytes(data)

    if raw_path.suffix == ".gz":
        out_path = raw_path.with_suffix("")
        if not out_path.exists():
            with gzip.open(raw_path, "rb") as gf, open(out_path, "wb") as out:
                shutil.copyfileobj(gf, out)
        return out_path

    if raw_path.suffix == ".zip":
        with zipfile.ZipFile(raw_path) as zf:
            members = [m for m in zf.namelist() if not m.endswith("/")]
            if not members:
                raise SnapError("Arsip ZIP kosong.")
            target = sorted(members, key=lambda m: (-("edge" in m.lower()), len(m)))[0]
            out_path = cache_dir / Path(target).name
            if not out_path.exists():
                with zf.open(target) as src, open(out_path, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            return out_path

    return raw_path


def load_snap_dataset(
    snap_url: str,
    progress: Optional[Callable[[int, int], None]] = None,
    file_url_override: Optional[str] = None,
) -> Tuple[Path, Dict[str, object]]:
    """Download a SNAP dataset from its page URL and return (path, metadata).

    Pass ``file_url_override`` to skip the heuristic and download a specific
    file listed on the page.
    """
    _validate_snap_host(snap_url)
    page = fetch_snap_page(snap_url)
    meta: Dict[str, object] = parse_snap_stats(page)
    files = find_data_files(page, snap_url)
    if not files:
        raise SnapError("Halaman SNAP tidak menyertakan link file data.")

    file_url = file_url_override or pick_edge_file(files)
    if file_url not in files:
        files.insert(0, file_url)

    local_path = download_and_extract(file_url, progress=progress)
    meta.update(
        {
            "page_url": snap_url,
            "file_url": file_url,
            "local_path": str(local_path),
            "all_files": files,
        }
    )
    return local_path, meta


def clear_snap_cache(cache_dir: Path = SNAP_CACHE_DIR) -> int:
    """Delete cached SNAP downloads. Returns number of bytes freed."""
    if not cache_dir.exists():
        return 0
    freed = 0
    for p in cache_dir.iterdir():
        try:
            freed += p.stat().st_size
            p.unlink()
        except OSError:
            pass
    return freed


# ---------------------------------------------------------------------------
# Adaptive UI defaults based on graph size
# ---------------------------------------------------------------------------


def adaptive_defaults(n_nodes: int, n_edges: int = 0) -> Dict[str, object]:
    """Compute sensible UI defaults for a graph of the given size.

    Returns keys: ``max_nodes``, ``betweenness_sample``, ``allow_girvan``,
    ``default_layout``, ``view_mode``, ``size_class``.

    The visualisation defaults to **static matplotlib** for stability and
    consistent performance across dataset sizes. Users can switch to the
    interactive PyVis renderer per-session.
    """
    if n_nodes < 1_000:
        return {
            "max_nodes": min(max(n_nodes, 50), 600),
            "betweenness_sample": None,
            "allow_girvan": True,
            "default_layout": "spring",
            "view_mode": "Statis (matplotlib)",
            "size_class": "kecil",
        }
    if n_nodes < 20_000:
        return {
            "max_nodes": 800,
            "betweenness_sample": 400,
            "allow_girvan": False,
            "default_layout": "spring",
            "view_mode": "Statis (matplotlib)",
            "size_class": "sedang",
        }
    if n_nodes < 100_000:
        return {
            "max_nodes": 1_200,
            "betweenness_sample": 250,
            "allow_girvan": False,
            "default_layout": "spring",
            "view_mode": "Statis (matplotlib)",
            "size_class": "besar",
        }
    return {
        "max_nodes": 1_500,
        "betweenness_sample": 150,
        "allow_girvan": False,
        "default_layout": "kamada_kawai",
        "view_mode": "Statis (matplotlib)",
        "size_class": "raksasa",
    }


def _key_from_url(snap_url: str) -> str:
    """Extract the canonical SNAP dataset slug from a page URL."""
    return snap_url.rstrip("/").rsplit("/", 1)[-1].replace(".html", "")


def _save_registry(registry: Dict[str, dict], path: Path = LOCAL_REGISTRY_PATH) -> None:
    """Persist the registry dict to disk as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8")


def list_missing_presets(
    presets: Dict[str, str] | None = None,
    registry: Dict[str, dict] | None = None,
) -> Dict[str, str]:
    """Return the subset of ``presets`` that aren't represented in the registry.

    A preset is considered "present" only when the referenced edge file
    actually exists on disk (not just listed in the JSON).
    """
    if presets is None:
        presets = SNAP_PRESETS
    if registry is None:
        registry = load_local_registry()
    missing: Dict[str, str] = {}
    for label, url in presets.items():
        key = _key_from_url(url)
        entry = registry.get(key)
        if not entry or not entry.get("abs_path") or not Path(entry["abs_path"]).exists():
            missing[label] = url
    return missing


def download_preset_to_local(
    label: str,
    snap_url: str,
    progress: Optional[Callable[[int, int], None]] = None,
    target_root: Path = LOCAL_DATASETS_DIR,
) -> Dict[str, object]:
    """Download a single SNAP preset to the local ``datasets/`` folder.

    The file is stored under ``datasets/<key>/<filename>`` so it matches the
    layout used by ``download_datasets.py`` and is picked up by
    :func:`load_local_registry`.
    Returns a registry entry compatible with ``registry.json``.
    """
    key = _key_from_url(snap_url)
    page = fetch_snap_page(snap_url)
    meta = parse_snap_stats(page)
    files = find_data_files(page, snap_url)
    if not files:
        raise SnapError("Halaman SNAP tidak menyertakan file data.")
    file_url = pick_edge_file(files)

    target_dir = target_root / key
    target_dir.mkdir(parents=True, exist_ok=True)
    archive_name = file_url.rsplit("/", 1)[-1]
    archive_path = target_dir / archive_name

    if not archive_path.exists() or archive_path.stat().st_size == 0:
        data = _http_get(file_url, timeout=600, progress=progress)
        archive_path.write_bytes(data)

    # Reuse the gz/zip-aware extractor; it stores into ``target_dir``.
    data_path = download_and_extract(file_url, cache_dir=target_dir, progress=None)

    project_root = target_root.parent
    return {
        "key": key,
        "label": label,
        "title": meta.get("title") or key,
        "page_url": snap_url,
        "file_url": file_url,
        "file": str(data_path.relative_to(project_root)),
        "archive": str(archive_path.relative_to(project_root)),
        "size_bytes": data_path.stat().st_size,
        "stats": meta.get("stats", {}),
        "citation": meta.get("citation", ""),
        "all_files": files,
    }


def download_missing_datasets(
    presets: Dict[str, str] | None = None,
    on_dataset_start: Optional[Callable[[str, int, int], None]] = None,
    on_progress: Optional[Callable[[int, int], None]] = None,
    on_dataset_done: Optional[Callable[[str, dict, Optional[Exception]], None]] = None,
) -> Tuple[int, int, Dict[str, dict]]:
    """Download every preset that isn't yet in the local registry.

    Callbacks let the caller (e.g. the Streamlit UI) render progress.
    Returns ``(succeeded, failed, registry)``.
    """
    if presets is None:
        presets = SNAP_PRESETS

    registry = load_local_registry()
    raw_registry: Dict[str, dict] = {}
    if LOCAL_REGISTRY_PATH.exists():
        try:
            raw_registry = json.loads(LOCAL_REGISTRY_PATH.read_text(encoding="utf-8"))
        except Exception:
            raw_registry = {}

    missing = list_missing_presets(presets, registry=registry)
    total = len(missing)
    succeeded = 0
    failed = 0

    for idx, (label, url) in enumerate(missing.items(), start=1):
        if on_dataset_start:
            on_dataset_start(label, idx, total)
        try:
            entry = download_preset_to_local(label, url, progress=on_progress)
            raw_registry[entry["key"]] = entry
            _save_registry(raw_registry)
            succeeded += 1
            if on_dataset_done:
                on_dataset_done(label, entry, None)
        except Exception as exc:
            failed += 1
            if on_dataset_done:
                on_dataset_done(label, {}, exc)

    return succeeded, failed, load_local_registry()


def load_local_registry(
    registry_path: Path = LOCAL_REGISTRY_PATH,
) -> Dict[str, dict]:
    """Read the pre-built dataset registry produced by ``download_datasets.py``.

    Returns an empty dict if the registry does not exist yet, so the app can
    still work as long as one of the legacy bundled files is available.
    """
    if not registry_path.exists():
        return {}
    try:
        raw = json.loads(registry_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}

    out: Dict[str, dict] = {}
    base_dir = registry_path.parent.parent
    for key, entry in raw.items():
        file_rel = entry.get("file")
        if not file_rel:
            continue
        abs_path = base_dir / file_rel
        if not abs_path.exists():
            continue
        merged = dict(entry)
        merged["abs_path"] = str(abs_path)
        out[key] = merged
    return out


# ---------------------------------------------------------------------------
# Dataset-aware labels & terminology
# ---------------------------------------------------------------------------

DEFAULT_CONTEXT: Dict[str, str] = {
    "domain": "jaringan",
    "subject": "Jaringan",
    "node": "node",
    "node_plural": "node",
    "node_emoji": "👥",
    "edge": "edge",
    "edge_plural": "edge",
    "edge_emoji": "🔗",
    "community": "komunitas",
    "community_plural": "komunitas",
    "hub": "node berpengaruh",
    "interaction": "terhubung dengan",
    "page_title": "Graph Community Detection",
    "emoji": "🕸️",
    "intro": (
        "Setiap **node** adalah entitas dan setiap **edge** menggambarkan "
        "hubungan di antara mereka."
    ),
}


DATASET_CONTEXT: Dict[str, Dict[str, str]] = {
    "ego-Facebook": {
        "domain": "jaringan pertemanan Facebook",
        "subject": "Facebook",
        "node": "pengguna Facebook",
        "node_plural": "pengguna",
        "node_emoji": "👥",
        "edge": "pertemanan",
        "edge_plural": "hubungan pertemanan",
        "edge_emoji": "🔗",
        "community": "lingkaran pertemanan",
        "community_plural": "lingkaran pertemanan",
        "hub": "pengguna paling berpengaruh (influencer)",
        "interaction": "berteman dengan",
        "page_title": "Facebook Community Detection",
        "emoji": "👥",
        "intro": (
            "Setiap node adalah **pengguna Facebook** dan setiap edge adalah "
            "**hubungan pertemanan**. Komunitas merepresentasikan lingkaran "
            "sosial seperti teman sekolah, keluarga, atau rekan kerja."
        ),
    },
    "email-Eu-core": {
        "domain": "jaringan email institusi Eropa",
        "subject": "Institusi Riset Eropa",
        "node": "anggota institusi",
        "node_plural": "anggota",
        "node_emoji": "📧",
        "edge": "email",
        "edge_plural": "korespondensi email",
        "edge_emoji": "✉️",
        "community": "departemen",
        "community_plural": "departemen",
        "hub": "anggota paling aktif",
        "interaction": "mengirim email ke",
        "page_title": "Email Network Community Detection",
        "emoji": "📧",
        "intro": (
            "Setiap node adalah **anggota institusi riset Eropa** dan setiap "
            "edge adalah **email** yang dikirim. Komunitas biasanya cocok "
            "dengan departemen ground-truth."
        ),
    },
    "wiki-Vote": {
        "domain": "jaringan voting admin Wikipedia",
        "subject": "Wikipedia",
        "node": "pengguna Wikipedia",
        "node_plural": "pengguna Wikipedia",
        "node_emoji": "🗳️",
        "edge": "vote",
        "edge_plural": "vote",
        "edge_emoji": "🗳️",
        "community": "klik pendukung",
        "community_plural": "klik pendukung",
        "hub": "kandidat admin populer",
        "interaction": "memilih",
        "page_title": "Wikipedia Vote Network",
        "emoji": "🗳️",
        "intro": (
            "Setiap node adalah **pengguna Wikipedia** dan setiap edge "
            "adalah **vote** untuk pengangkatan administrator."
        ),
    },
    "ca-GrQc": {
        "domain": "jaringan kolaborasi General Relativity & Quantum Cosmology",
        "subject": "Kolaborasi Fisika (GrQc)",
        "node": "peneliti",
        "node_plural": "peneliti",
        "node_emoji": "🧪",
        "edge": "co-authorship paper",
        "edge_plural": "kolaborasi paper",
        "edge_emoji": "📄",
        "community": "grup riset",
        "community_plural": "grup riset",
        "hub": "peneliti senior",
        "interaction": "menulis paper bersama",
        "page_title": "GrQc Collaboration Network",
        "emoji": "🧪",
        "intro": (
            "Setiap node adalah **peneliti** dan setiap edge berarti mereka "
            "**menulis paper bersama** di bidang General Relativity & "
            "Quantum Cosmology (arXiv)."
        ),
    },
    "ca-HepTh": {
        "domain": "jaringan kolaborasi High-Energy Physics — Theory",
        "subject": "Kolaborasi Fisika (HepTh)",
        "node": "peneliti",
        "node_plural": "peneliti",
        "node_emoji": "⚛️",
        "edge": "co-authorship paper",
        "edge_plural": "kolaborasi paper",
        "edge_emoji": "📄",
        "community": "grup riset",
        "community_plural": "grup riset",
        "hub": "peneliti senior",
        "interaction": "menulis paper bersama",
        "page_title": "HepTh Collaboration Network",
        "emoji": "⚛️",
        "intro": (
            "Setiap node adalah **peneliti** dan setiap edge adalah "
            "**co-authorship paper** di bidang High-Energy Physics – Theory."
        ),
    },
    "ca-AstroPh": {
        "domain": "jaringan kolaborasi astrofisika",
        "subject": "Kolaborasi Astrofisika",
        "node": "astrofisikawan",
        "node_plural": "astrofisikawan",
        "node_emoji": "🔭",
        "edge": "co-authorship paper",
        "edge_plural": "kolaborasi paper",
        "edge_emoji": "📄",
        "community": "grup riset",
        "community_plural": "grup riset",
        "hub": "peneliti senior",
        "interaction": "menulis paper bersama",
        "page_title": "AstroPh Collaboration Network",
        "emoji": "🔭",
        "intro": (
            "Setiap node adalah **astrofisikawan** dan setiap edge adalah "
            "**co-authorship paper** yang dipublikasikan di arXiv astrofisika."
        ),
    },
    "email-Enron": {
        "domain": "jaringan email internal Enron",
        "subject": "Enron",
        "node": "karyawan",
        "node_plural": "karyawan",
        "node_emoji": "📧",
        "edge": "email",
        "edge_plural": "korespondensi email",
        "edge_emoji": "✉️",
        "community": "tim / divisi",
        "community_plural": "tim",
        "hub": "manajer kunci",
        "interaction": "mengirim email ke",
        "page_title": "Enron Email Community Detection",
        "emoji": "📧",
        "intro": (
            "Setiap node adalah **karyawan Enron** dan setiap edge adalah "
            "**korespondensi email** yang dirilis publik selama investigasi."
        ),
    },
    "loc-Brightkite": {
        "domain": "jaringan sosial berbasis lokasi Brightkite",
        "subject": "Brightkite",
        "node": "pengguna Brightkite",
        "node_plural": "pengguna",
        "node_emoji": "📍",
        "edge": "pertemanan",
        "edge_plural": "hubungan pertemanan",
        "edge_emoji": "🔗",
        "community": "lingkaran sosial",
        "community_plural": "lingkaran sosial",
        "hub": "pengguna paling terhubung",
        "interaction": "berteman dengan",
        "page_title": "Brightkite Social Network",
        "emoji": "📍",
        "intro": (
            "Setiap node adalah **pengguna Brightkite** dan setiap edge "
            "adalah **pertemanan**. Pengguna juga melakukan check-in lokasi."
        ),
    },
    "loc-Gowalla": {
        "domain": "jaringan sosial berbasis lokasi Gowalla",
        "subject": "Gowalla",
        "node": "pengguna Gowalla",
        "node_plural": "pengguna",
        "node_emoji": "📍",
        "edge": "pertemanan",
        "edge_plural": "hubungan pertemanan",
        "edge_emoji": "🔗",
        "community": "lingkaran sosial",
        "community_plural": "lingkaran sosial",
        "hub": "pengguna paling terhubung",
        "interaction": "berteman dengan",
        "page_title": "Gowalla Social Network",
        "emoji": "📍",
        "intro": (
            "Setiap node adalah **pengguna Gowalla** dan setiap edge adalah "
            "**pertemanan**. Komunitas sering berkorelasi dengan lokasi geografis."
        ),
    },
    "com-DBLP": {
        "domain": "jaringan kolaborasi ilmuwan komputer (DBLP)",
        "subject": "DBLP",
        "node": "peneliti ilmu komputer",
        "node_plural": "peneliti",
        "node_emoji": "📚",
        "edge": "co-authorship paper",
        "edge_plural": "kolaborasi paper",
        "edge_emoji": "📄",
        "community": "grup riset / lab",
        "community_plural": "lab / komunitas riset",
        "hub": "peneliti senior",
        "interaction": "menulis paper bersama",
        "page_title": "DBLP Collaboration Network",
        "emoji": "📚",
        "intro": (
            "Setiap node adalah **peneliti ilmu komputer** dan setiap edge "
            "adalah **co-authorship paper** yang tercatat di database DBLP."
        ),
    },
}


# Category-based context — used as a fallback for datasets that don't have an
# explicit entry in ``DATASET_CONTEXT``. The category is inferred from the
# dataset key prefix (e.g. ``cit-*`` → citation network).
CATEGORY_CONTEXT: Dict[str, Dict[str, str]] = {
    "social": {
        "domain": "jaringan sosial online",
        "subject": "Jaringan Sosial",
        "node": "pengguna",
        "node_plural": "pengguna",
        "node_emoji": "👤",
        "edge": "interaksi sosial",
        "edge_plural": "interaksi sosial",
        "edge_emoji": "🔗",
        "community": "lingkaran sosial",
        "community_plural": "lingkaran sosial",
        "hub": "pengguna paling berpengaruh",
        "interaction": "berinteraksi dengan",
        "page_title": "Social Network Community Detection",
        "emoji": "👤",
        "intro": (
            "Setiap node adalah **pengguna platform sosial** dan setiap edge "
            "merepresentasikan **interaksi/kepercayaan** antar pengguna."
        ),
    },
    "citation": {
        "domain": "jaringan sitasi paper arXiv",
        "subject": "Jaringan Sitasi",
        "node": "paper",
        "node_plural": "paper",
        "node_emoji": "📄",
        "edge": "sitasi",
        "edge_plural": "sitasi",
        "edge_emoji": "🔗",
        "community": "topik riset",
        "community_plural": "topik riset",
        "hub": "paper landmark / sangat dikutip",
        "interaction": "mengutip",
        "page_title": "Citation Network Community Detection",
        "emoji": "📄",
        "intro": (
            "Setiap node adalah **paper arXiv** dan setiap edge berarti satu "
            "paper **mengutip** paper lain. Komunitas merepresentasikan "
            "topik riset yang berkembang bersama."
        ),
    },
    "web": {
        "domain": "graf web (hyperlink antar halaman)",
        "subject": "Web Graph",
        "node": "halaman web",
        "node_plural": "halaman web",
        "node_emoji": "🌐",
        "edge": "hyperlink",
        "edge_plural": "hyperlink",
        "edge_emoji": "🔗",
        "community": "klaster situs",
        "community_plural": "klaster situs",
        "hub": "halaman dengan PageRank tinggi",
        "interaction": "menautkan ke",
        "page_title": "Web Graph Community Detection",
        "emoji": "🌐",
        "intro": (
            "Setiap node adalah **halaman web** dan setiap edge adalah "
            "**hyperlink** dari satu halaman ke halaman lain."
        ),
    },
    "product": {
        "domain": "jaringan co-purchasing produk Amazon",
        "subject": "Amazon Co-purchasing",
        "node": "produk",
        "node_plural": "produk",
        "node_emoji": "📦",
        "edge": "co-purchase",
        "edge_plural": "co-purchase",
        "edge_emoji": "🛒",
        "community": "kategori produk",
        "community_plural": "kategori produk",
        "hub": "produk paling sering dibeli bersama",
        "interaction": "sering dibeli bersama",
        "page_title": "Amazon Co-purchasing Network",
        "emoji": "📦",
        "intro": (
            "Setiap node adalah **produk Amazon** dan setiap edge berarti "
            "dua produk **sering dibeli bersama**."
        ),
    },
    "p2p": {
        "domain": "jaringan peer-to-peer Gnutella",
        "subject": "Gnutella P2P",
        "node": "peer (komputer)",
        "node_plural": "peer",
        "node_emoji": "💻",
        "edge": "koneksi P2P",
        "edge_plural": "koneksi P2P",
        "edge_emoji": "🔌",
        "community": "klaster peer",
        "community_plural": "klaster peer",
        "hub": "super-peer",
        "interaction": "terhubung ke",
        "page_title": "Gnutella P2P Network",
        "emoji": "💻",
        "intro": (
            "Setiap node adalah **peer Gnutella** (komputer) dan setiap edge "
            "adalah **koneksi P2P** untuk pertukaran file."
        ),
    },
    "road": {
        "domain": "jaringan jalan raya",
        "subject": "Jaringan Jalan",
        "node": "persimpangan",
        "node_plural": "persimpangan",
        "node_emoji": "🛣️",
        "edge": "ruas jalan",
        "edge_plural": "ruas jalan",
        "edge_emoji": "🚗",
        "community": "wilayah geografis",
        "community_plural": "wilayah",
        "hub": "persimpangan utama",
        "interaction": "terhubung jalan ke",
        "page_title": "Road Network Community Detection",
        "emoji": "🛣️",
        "intro": (
            "Setiap node adalah **persimpangan jalan** dan setiap edge adalah "
            "**ruas jalan** yang menghubungkannya. Komunitas biasanya "
            "berkorespondensi dengan wilayah geografis."
        ),
    },
    "collaboration": {
        "domain": "jaringan kolaborasi ilmiah",
        "subject": "Kolaborasi Ilmiah",
        "node": "peneliti",
        "node_plural": "peneliti",
        "node_emoji": "🧪",
        "edge": "co-authorship paper",
        "edge_plural": "kolaborasi paper",
        "edge_emoji": "📄",
        "community": "grup riset",
        "community_plural": "grup riset",
        "hub": "peneliti senior",
        "interaction": "menulis paper bersama",
        "page_title": "Collaboration Network",
        "emoji": "🧪",
        "intro": (
            "Setiap node adalah **peneliti** dan setiap edge berarti mereka "
            "**menulis paper bersama**."
        ),
    },
    "communication": {
        "domain": "jaringan komunikasi email",
        "subject": "Jaringan Email",
        "node": "pengguna email",
        "node_plural": "pengguna",
        "node_emoji": "📧",
        "edge": "email",
        "edge_plural": "korespondensi email",
        "edge_emoji": "✉️",
        "community": "departemen / tim",
        "community_plural": "tim",
        "hub": "pengguna paling aktif",
        "interaction": "mengirim email ke",
        "page_title": "Email Communication Network",
        "emoji": "📧",
        "intro": (
            "Setiap node adalah **pengguna email** dan setiap edge adalah "
            "**email** yang dikirim antar mereka."
        ),
    },
    "communities": {
        "domain": "jaringan dengan ground-truth communities",
        "subject": "Ground-Truth Communities",
        "node": "anggota",
        "node_plural": "anggota",
        "node_emoji": "🏘️",
        "edge": "koneksi",
        "edge_plural": "koneksi",
        "edge_emoji": "🔗",
        "community": "komunitas",
        "community_plural": "komunitas",
        "hub": "anggota berpengaruh",
        "interaction": "terhubung dengan",
        "page_title": "Ground-Truth Community Detection",
        "emoji": "🏘️",
        "intro": (
            "Setiap node adalah **anggota** sebuah jaringan, dan SNAP "
            "menyertakan **ground-truth communities** untuk benchmark."
        ),
    },
}


def _infer_category(key: str) -> Optional[str]:
    """Infer the category of a SNAP dataset from its key prefix."""
    k = key.lower()
    if k.startswith("ego-") or k.startswith("soc-") or k.startswith("musae-"):
        return "social"
    if k.startswith("cit-"):
        return "citation"
    if k.startswith("web-"):
        return "web"
    if k.startswith("amazon"):
        return "product"
    if k.startswith("p2p-"):
        return "p2p"
    if k.startswith("road"):
        return "road"
    if k.startswith("ca-"):
        return "collaboration"
    if k.startswith("email"):
        return "communication"
    if k.startswith("com-"):
        return "communities"
    if k.startswith("loc-"):
        return "social"
    if k.startswith("wiki-"):
        return "social"
    return None


def get_dataset_context(
    registry_key: Optional[str] = None,
    file_path: Optional[str] = None,
    snap_url: Optional[str] = None,
) -> Dict[str, str]:
    """Return the labels/terminology dictionary for the active dataset.

    Lookup order:
    1. Explicit ``registry_key`` (most reliable).
    2. SNAP page URL — extract the slug from the URL.
    3. Category inferred from the slug prefix (``ca-``, ``web-``, ``cit-``, …).
    4. ``file_path`` — match against known dataset keys.
    5. Generic fallback (``DEFAULT_CONTEXT``).
    """
    if registry_key and registry_key in DATASET_CONTEXT:
        return DATASET_CONTEXT[registry_key]

    slug: Optional[str] = None
    if snap_url:
        slug = snap_url.rstrip("/").rsplit("/", 1)[-1].replace(".html", "")
        if slug in DATASET_CONTEXT:
            return DATASET_CONTEXT[slug]

    if registry_key:
        cat = _infer_category(registry_key)
        if cat and cat in CATEGORY_CONTEXT:
            return dict(CATEGORY_CONTEXT[cat])
    if slug:
        cat = _infer_category(slug)
        if cat and cat in CATEGORY_CONTEXT:
            return dict(CATEGORY_CONTEXT[cat])

    if file_path:
        lowered = str(file_path).lower()
        for key, ctx in DATASET_CONTEXT.items():
            if key.lower() in lowered:
                return ctx
        for cat_prefix, cat_key in [
            ("facebook", "ego-Facebook"),
            ("gowalla", "loc-Gowalla"),
            ("enron", "email-Enron"),
        ]:
            if cat_prefix in lowered:
                return DATASET_CONTEXT[cat_key]
        # Try category inference from path basename
        basename = os.path.basename(lowered) if "/" in lowered else lowered
        for prefix, cat in [
            ("cit-", "citation"),
            ("ca-", "collaboration"),
            ("web-", "web"),
            ("amazon", "product"),
            ("p2p-", "p2p"),
            ("road", "road"),
            ("soc-", "social"),
            ("ego-", "social"),
            ("email", "communication"),
            ("com-", "communities"),
            ("loc-", "social"),
        ]:
            if basename.startswith(prefix):
                return dict(CATEGORY_CONTEXT[cat])

    return dict(DEFAULT_CONTEXT)


# Comprehensive curated catalogue of SNAP datasets — every entry is a plain
# undirected/directed edgelist that this app can load and analyse for
# community structure. Multi-graph collections (as-733, Oregon-*, cisco, AS)
# and review/temporal text data are intentionally omitted.
SNAP_PRESETS: Dict[str, str] = {
    # ─── Social networks ────────────────────────────────────────────────
    "[Social] ego-Facebook (4k) — Facebook social circles":         "https://snap.stanford.edu/data/ego-Facebook.html",
    "[Social] ego-Twitter (81k) — Twitter social circles":          "https://snap.stanford.edu/data/ego-Twitter.html",
    "[Social] ego-Gplus (108k) — Google+ social circles":           "https://snap.stanford.edu/data/ego-Gplus.html",
    "[Social] soc-Epinions1 (76k) — Who-trusts-whom Epinions":      "https://snap.stanford.edu/data/soc-Epinions1.html",
    "[Social] soc-Slashdot0811 (77k) — Slashdot Nov 2008":          "https://snap.stanford.edu/data/soc-Slashdot0811.html",
    "[Social] soc-Slashdot0922 (82k) — Slashdot Feb 2009":          "https://snap.stanford.edu/data/soc-Slashdot0902.html",
    "[Social] wiki-Vote (7k) — Wikipedia who-votes-on-whom":        "https://snap.stanford.edu/data/wiki-Vote.html",
    "[Social] soc-sign-bitcoin-otc (6k) — Bitcoin OTC trust":       "https://snap.stanford.edu/data/soc-sign-bitcoin-otc.html",
    "[Social] soc-sign-bitcoin-alpha (4k) — Bitcoin Alpha trust":   "https://snap.stanford.edu/data/soc-sign-bitcoin-alpha.html",

    # ─── Ground-truth communities ────────────────────────────────────────
    "[Communities] com-DBLP (317k) — DBLP collaboration":           "https://snap.stanford.edu/data/com-DBLP.html",
    "[Communities] com-Amazon (334k) — Amazon product network":     "https://snap.stanford.edu/data/com-Amazon.html",
    "[Communities] com-Youtube (1.1M) — YouTube social network":    "https://snap.stanford.edu/data/com-Youtube.html",
    "[Communities] email-Eu-core (1k) — Email institution":         "https://snap.stanford.edu/data/email-Eu-core.html",

    # ─── Communication networks ──────────────────────────────────────────
    "[Comm] email-EuAll (265k) — EU research email":                "https://snap.stanford.edu/data/email-EuAll.html",
    "[Comm] email-Enron (36k) — Enron internal email":              "https://snap.stanford.edu/data/email-Enron.html",

    # ─── Citation networks ───────────────────────────────────────────────
    "[Citation] cit-HepPh (34k) — HEP-Phenomenology citations":     "https://snap.stanford.edu/data/cit-HepPh.html",
    "[Citation] cit-HepTh (28k) — HEP-Theory citations":            "https://snap.stanford.edu/data/cit-HepTh.html",

    # ─── Collaboration networks ──────────────────────────────────────────
    "[Collab] ca-AstroPh (19k) — Arxiv Astro Physics":              "https://snap.stanford.edu/data/ca-AstroPh.html",
    "[Collab] ca-CondMat (23k) — Arxiv Condensed Matter":           "https://snap.stanford.edu/data/ca-CondMat.html",
    "[Collab] ca-GrQc (5k) — Arxiv General Relativity":             "https://snap.stanford.edu/data/ca-GrQc.html",
    "[Collab] ca-HepPh (12k) — Arxiv HEP-Phenomenology":            "https://snap.stanford.edu/data/ca-HepPh.html",
    "[Collab] ca-HepTh (10k) — Arxiv HEP-Theory":                   "https://snap.stanford.edu/data/ca-HepTh.html",

    # ─── Web graphs ──────────────────────────────────────────────────────
    "[Web] web-BerkStan (685k) — Berkeley & Stanford web":          "https://snap.stanford.edu/data/web-BerkStan.html",
    "[Web] web-Google (876k) — Google web graph":                   "https://snap.stanford.edu/data/web-Google.html",
    "[Web] web-NotreDame (326k) — Notre Dame web":                  "https://snap.stanford.edu/data/web-NotreDame.html",
    "[Web] web-Stanford (282k) — Stanford.edu web":                 "https://snap.stanford.edu/data/web-Stanford.html",

    # ─── Amazon product co-purchasing ────────────────────────────────────
    "[Amazon] amazon0302 (262k) — Mar 2 2003":                      "https://snap.stanford.edu/data/amazon0302.html",
    "[Amazon] amazon0312 (401k) — Mar 12 2003":                     "https://snap.stanford.edu/data/amazon0312.html",
    "[Amazon] amazon0505 (410k) — May 5 2003":                      "https://snap.stanford.edu/data/amazon0505.html",
    "[Amazon] amazon0601 (403k) — Jun 1 2003":                      "https://snap.stanford.edu/data/amazon0601.html",

    # ─── Internet peer-to-peer ───────────────────────────────────────────
    "[P2P] p2p-Gnutella04 (11k) — 4 Aug 2002":                      "https://snap.stanford.edu/data/p2p-Gnutella04.html",
    "[P2P] p2p-Gnutella05 (9k) — 5 Aug 2002":                       "https://snap.stanford.edu/data/p2p-Gnutella05.html",
    "[P2P] p2p-Gnutella06 (9k) — 6 Aug 2002":                       "https://snap.stanford.edu/data/p2p-Gnutella06.html",
    "[P2P] p2p-Gnutella08 (6k) — 8 Aug 2002":                       "https://snap.stanford.edu/data/p2p-Gnutella08.html",
    "[P2P] p2p-Gnutella09 (8k) — 9 Aug 2002":                       "https://snap.stanford.edu/data/p2p-Gnutella09.html",
    "[P2P] p2p-Gnutella24 (27k) — 24 Aug 2002":                     "https://snap.stanford.edu/data/p2p-Gnutella24.html",
    "[P2P] p2p-Gnutella25 (23k) — 25 Aug 2002":                     "https://snap.stanford.edu/data/p2p-Gnutella25.html",
    "[P2P] p2p-Gnutella30 (37k) — 30 Aug 2002":                     "https://snap.stanford.edu/data/p2p-Gnutella30.html",
    "[P2P] p2p-Gnutella31 (63k) — 31 Aug 2002":                     "https://snap.stanford.edu/data/p2p-Gnutella31.html",

    # ─── Road networks ───────────────────────────────────────────────────
    "[Road] roadNet-PA (1.1M) — Pennsylvania":                      "https://snap.stanford.edu/data/roadNet-PA.html",
    "[Road] roadNet-TX (1.4M) — Texas":                             "https://snap.stanford.edu/data/roadNet-TX.html",

    # ─── Location-based social ───────────────────────────────────────────
    "[Location] loc-Gowalla (197k) — Gowalla":                      "https://snap.stanford.edu/data/loc-Gowalla.html",
    "[Location] loc-Brightkite (58k) — Brightkite":                 "https://snap.stanford.edu/data/loc-Brightkite.html",
}
