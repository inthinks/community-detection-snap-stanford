"""Pre-download all SNAP datasets and build a local registry.

Run once from the project root (uses only Python standard library):

    python3 download_datasets.py

Files are stored under ``./datasets/<key>/`` and a registry is written to
``./datasets/registry.json`` so the Streamlit app can list them instantly
without making any HTTP requests at runtime.

Re-running is safe — already-downloaded files are skipped (use --force to
re-download).
"""

from __future__ import annotations

import argparse
import gzip
import html as _html
import io
import json
import re
import shutil
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASETS_DIR = BASE_DIR / "datasets"
REGISTRY_PATH = DATASETS_DIR / "registry.json"

USER_AGENT = "Mozilla/5.0 (compatible; KC-Graph-App/1.0)"
ALLOWED_HOSTS = ("snap.stanford.edu",)

# Mirror of utils.SNAP_PRESETS — stays usable without runtime deps installed.
SNAP_PRESETS: dict[str, str] = {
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

_DATA_LINK_RE = re.compile(
    r'href=["\']([^"\']+\.(?:txt|csv|tsv|edges|net|gml|mtx)(?:\.gz|\.bz2|\.zip)?)["\']',
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Helpers (stdlib only)
# ---------------------------------------------------------------------------


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def validate_host(url: str) -> None:
    host = urllib.parse.urlparse(url).netloc.lower()
    if not any(host == h or host.endswith("." + h) for h in ALLOWED_HOSTS):
        raise RuntimeError(f"Host '{host}' tidak diizinkan.")


def http_get(url: str, timeout: int = 60) -> bytes:
    validate_host(url)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def stream_download(url: str, dest: Path) -> int:
    validate_host(url)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=600) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        chunk = 64 * 1024
        downloaded = 0
        last_log = 0.0
        with open(dest, "wb") as out:
            while True:
                data = resp.read(chunk)
                if not data:
                    break
                out.write(data)
                downloaded += len(data)
                now = time.time()
                if now - last_log > 0.4 or (total and downloaded == total):
                    if total > 0:
                        pct = downloaded / total * 100
                        sys.stdout.write(
                            f"\r    ↓ {human(downloaded)}/{human(total)} "
                            f"({pct:5.1f}%)"
                        )
                    else:
                        sys.stdout.write(f"\r    ↓ {human(downloaded)}")
                    sys.stdout.flush()
                    last_log = now
        sys.stdout.write("\n")
    return downloaded


def fetch_page(url: str) -> str:
    return http_get(url, timeout=30).decode("utf-8", errors="ignore")


def find_data_files(page_html: str, base_url: str) -> list[str]:
    raw = _DATA_LINK_RE.findall(page_html)
    out: list[str] = []
    seen: set[str] = set()
    for u in raw:
        absolute = urllib.parse.urljoin(base_url, _html.unescape(u))
        if absolute not in seen:
            seen.add(absolute)
            out.append(absolute)
    return out


def pick_edge_file(urls: list[str]) -> str:
    if not urls:
        raise RuntimeError("Tidak ada file data di halaman SNAP.")
    # Heavily penalize community-membership files, feature files, etc.
    bad = ("checkin", "feat", "circles", "egofeat", "featnames", "readme",
           "license", "cmty", "tmtag", "ungraph_text")
    very_good = ("ungraph", "edges", "edge", "combined", "network")
    good = ("graph", "txt", "snap")
    scored: list[tuple[int, str]] = []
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


def parse_snap_stats(page_html: str) -> dict:
    title_m = re.search(r"<h1[^>]*>(.*?)</h1>", page_html, re.IGNORECASE | re.DOTALL)
    title = re.sub(r"<[^>]+>", "", title_m.group(1)).strip() if title_m else ""

    stats: dict[str, str] = {}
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


def extract_archive(archive: Path, target_dir: Path) -> Path:
    if archive.suffix == ".gz":
        out_path = target_dir / archive.stem
        if not out_path.exists() or out_path.stat().st_size == 0:
            print(f"    ⇣ gunzip → {out_path.name}")
            with gzip.open(archive, "rb") as gf, open(out_path, "wb") as out:
                shutil.copyfileobj(gf, out)
        return out_path

    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as zf:
            members = [m for m in zf.namelist() if not m.endswith("/")]
            if not members:
                raise RuntimeError("Empty ZIP archive")
            target = sorted(
                members, key=lambda m: (-("edge" in m.lower()), len(m))
            )[0]
            out_path = target_dir / Path(target).name
            if not out_path.exists():
                print(f"    ⇣ unzip → {out_path.name} (from {target})")
                with zf.open(target) as src, open(out_path, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            return out_path

    return archive


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def download_one(label: str, page_url: str, force: bool = False) -> dict:
    key = page_url.rstrip("/").split("/")[-1].replace(".html", "")
    target_dir = DATASETS_DIR / key
    target_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n📦 {label}")
    print(f"    page: {page_url}")

    page = fetch_page(page_url)
    meta = parse_snap_stats(page)
    files = find_data_files(page, page_url)
    if not files:
        raise RuntimeError("Tidak ada file data di halaman.")
    file_url = pick_edge_file(files)
    print(f"    file: {file_url}")

    archive_name = file_url.rsplit("/", 1)[-1]
    archive_path = target_dir / archive_name

    if archive_path.exists() and archive_path.stat().st_size > 0 and not force:
        print(
            f"    ✓ archive sudah ada: {archive_path.name} "
            f"({human(archive_path.stat().st_size)})"
        )
    else:
        stream_download(file_url, archive_path)

    data_path = extract_archive(archive_path, target_dir)
    print(
        f"    ✓ siap pakai: {data_path.relative_to(BASE_DIR)} "
        f"({human(data_path.stat().st_size)})"
    )

    return {
        "key": key,
        "label": label,
        "title": meta.get("title") or key,
        "page_url": page_url,
        "file_url": file_url,
        "file": str(data_path.relative_to(BASE_DIR)),
        "archive": str(archive_path.relative_to(BASE_DIR)),
        "size_bytes": data_path.stat().st_size,
        "stats": meta.get("stats", {}),
        "citation": meta.get("citation", ""),
        "all_files": files,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Unduh ulang.")
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Filter substring untuk label/URL.",
    )
    args = parser.parse_args()

    DATASETS_DIR.mkdir(parents=True, exist_ok=True)

    registry: dict[str, dict] = {}
    if REGISTRY_PATH.exists():
        try:
            registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        except Exception:
            registry = {}

    targets = list(SNAP_PRESETS.items())
    if args.only:
        targets = [
            (lbl, url) for lbl, url in targets
            if any(sub.lower() in (lbl + url).lower() for sub in args.only)
        ]

    ok = 0
    failed: list[str] = []
    for label, url in targets:
        try:
            entry = download_one(label, url, force=args.force)
            registry[entry["key"]] = entry
            ok += 1
        except Exception as exc:
            print(f"    ✗ GAGAL: {exc}")
            failed.append(label)

        REGISTRY_PATH.write_text(
            json.dumps(registry, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    total_size = sum(p.stat().st_size for p in DATASETS_DIR.rglob("*") if p.is_file())
    print("\n" + "=" * 60)
    print(f"Selesai. Sukses {ok} / gagal {len(failed)}.")
    if failed:
        print("Gagal:")
        for name in failed:
            print(f"  - {name}")
    print(f"Registry: {REGISTRY_PATH.relative_to(BASE_DIR)}")
    print(f"Total ukuran datasets/: {human(total_size)}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
