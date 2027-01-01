"""Scraper UMKM Google Maps untuk Kelurahan Sarijadi dan Sukarasa, Bandung.

Mengadaptasi metode scraping Playwright async dari proyek Local_Google_Maps_Scraper:
- Navigasi langsung ke URL pencarian Google Maps dengan locale 'id-ID'
- Dynamic scrolling pada panel feed (div[role="feed"]) hingga akhir daftar
- Ekstraksi atribut bisnis dan koordinat presisi (!3d...!4d...) dari tautan kartu
- Validasi batas poligon administratif Sarijadi/Sukarasa & deduplication (nama + koordinat)
- Autosave berkala dan fitur resume ke satu file CSV utama
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import time
import urllib.parse
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from playwright.async_api import Page, TimeoutError as PlaywrightTimeoutError, async_playwright

from src.cleaning import clean_place_name
from src.geo_utils import classify_wilayah, load_region_boundaries
from src.umkm_config import broaden_umkm_category, build_target_queries

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DEFAULT_OUTPUT_CSV = DATA_DIR / "legacy" / "umkm_sarijadi_sukarasa.csv"
DEFAULT_PROGRESS_FILE = DATA_DIR / "legacy" / ".scrape_progress.json"

CSV_COLUMNS = [
    "nama_tempat",
    "kategori_umkm",
    "wilayah",
    "jumlah_ulasan",
    "rating",
    "latitude",
    "longitude",
]

DESKTOP_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

ADDRESS_OR_NOISE_HINTS = (
    "jl.",
    "jalan ",
    "gg.",
    "gang ",
    "blok",
    "blk",
    "no.",
    "rt.",
    "rw.",
    "komplek",
    "ruko",
    "lantai",
    "lt.",
    "buka",
    "tutup",
    "jam ",
    "pukul ",
    "open",
    "closed",
    "pesan online",
    "pesan antar",
    "ambil di toko",
    "layanan di tempat",
    "bandung barat",
    "kota bandung",
    "kel. sarijadi",
    "kel. sukarasa",
    "kec. sukasari",
    "kecamatan sukasari",
    "jawa barat",
    "parkir gratis",
    "sarapan gratis",
    "rp ",
    "rp\xa0",
)


def _clean_icon_glyphs(text: str) -> str:
    """Menghapus karakter ikon Material Private Use Area dan merapikan spasi."""
    cleaned = "".join(ch for ch in text if not (0xE000 <= ord(ch) <= 0xF8FF))
    return " ".join(cleaned.replace("\xa0", " ").split()).strip()


def extract_coords_from_url(url: Optional[str]) -> tuple[Optional[float], Optional[float]]:
    """Mengekstrak latitude dan longitude dari URL Google Maps (!3d...!4d... atau @lat,lng)."""
    if not url:
        return None, None

    exact_match = re.search(r"!3d([-0-9.]+)!4d([-0-9.]+)", url)
    if exact_match:
        return float(exact_match.group(1)), float(exact_match.group(2))

    viewport_match = re.search(r"@([-0-9.]+),([-0-9.]+)", url)
    if viewport_match:
        return float(viewport_match.group(1)), float(viewport_match.group(2))

    return None, None


def _is_valid_category_token(token: str) -> bool:
    """Memeriksa apakah token teks merepresentasikan nama kategori tempat (bukan alamat/jam/harga)."""
    cleaned = _clean_icon_glyphs(token)
    if not cleaned or len(cleaned) < 2 or len(cleaned) > 60:
        return False

    low = cleaned.lower()
    if "+" in cleaned or "$" in cleaned or any(ch.isdigit() for ch in cleaned):
        return False
    if any(hint in low for hint in ADDRESS_OR_NOISE_HINTS):
        return False
    if low in {"rute", "situs web", "telepon", "simpan", "bagikan"}:
        return False
    return True


def _parse_rating_and_reviews(lines: list[str]) -> tuple[Optional[float], int, int]:
    """Mengambil (rating, jumlah_ulasan, index_baris_rating) dari baris kartu Google Maps."""
    for idx, line in enumerate(lines):
        low = line.lower()
        if "tidak ada ulasan" in low or "no reviews" in low:
            return None, 0, idx

        match = re.search(r"(\d[.,]\d)\s*\(([\d.,]+)\)", line)
        if match:
            rating = float(match.group(1).replace(",", "."))
            reviews_str = match.group(2).replace(".", "").replace(",", "")
            reviews_count = int(reviews_str) if reviews_str.isdigit() else 0
            return rating, reviews_count, idx

    return None, 0, -1


def parse_card_data(
    name_attr: Optional[str],
    card_text: str,
    href: Optional[str],
    query: str = "",
) -> Optional[dict[str, Any]]:
    """Mem-parsing satu kartu hasil pencarian Google Maps menjadi kamus atribut UMKM."""
    lines = [_clean_icon_glyphs(line) for line in card_text.splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        return None

    # Abaikan kartu iklan sponsor
    if any(line.lower() in {"disponsori", "sponsored"} for line in lines[:2]):
        return None

    nama_tempat = clean_place_name(_clean_icon_glyphs(name_attr or "") or lines[0])
    if not nama_tempat or "google" in nama_tempat.lower():
        return None

    rating, jumlah_ulasan, rating_idx = _parse_rating_and_reviews(lines)

    # Cari kategori mulai dari baris tepat setelah rating (atau baris ke-1..4 jika tanpa baris rating)
    start_idx = rating_idx + 1 if rating_idx >= 0 else 1
    kategori_raw = ""
    for line in lines[start_idx : start_idx + 3]:
        for part in line.split("·"):
            if _is_valid_category_token(part):
                kategori_raw = _clean_icon_glyphs(part)
                break
        if kategori_raw:
            break

    kategori_umkm = broaden_umkm_category(kategori_raw, nama_tempat=nama_tempat, query=query)
    lat, lng = extract_coords_from_url(href)

    return {
        "nama_tempat": nama_tempat,
        "kategori_umkm": kategori_umkm,
        "wilayah": None,
        "jumlah_ulasan": jumlah_ulasan,
        "rating": rating,
        "latitude": lat,
        "longitude": lng,
    }


def _normalize_place_name(name: str) -> str:
    """Menormalkan nama tempat untuk kunci deduplication."""
    cleaned = re.sub(r"[^\w\s]", " ", (name or "").lower())
    return " ".join(cleaned.split())


def make_dedup_key(record: dict[str, Any]) -> tuple[Any, ...]:
    """Membuat kunci unik deduplication berbasis nama tempat dan koordinat (~1 meter)."""
    norm_name = _normalize_place_name(str(record.get("nama_tempat", "")))
    lat = record.get("latitude")
    lng = record.get("longitude")
    if lat is not None and lng is not None and pd.notna(lat) and pd.notna(lng):
        return (norm_name, round(float(lat), 5), round(float(lng), 5))
    return (norm_name, None, None)


def _record_quality_score(record: dict[str, Any]) -> tuple[int, int, int]:
    """Menentukan prioritas saat memilih rekaman terbaik di antara entri duplikat."""
    has_rating = 1 if record.get("rating") is not None and pd.notna(record.get("rating")) else 0
    reviews = int(record.get("jumlah_ulasan") or 0)
    is_specific_cat = 0 if record.get("kategori_umkm") in {"", "UMKM Lainnya", "Lainnya"} else 1
    return (is_specific_cat, has_rating, reviews)


def deduplicate_places(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Menghapus duplikat berdasarkan nama tempat dan koordinat, mempertahankan entri terlengkap."""
    unique: dict[tuple[Any, ...], dict[str, Any]] = {}
    duplicates_removed = 0

    for rec in records:
        key = make_dedup_key(rec)
        if key not in unique:
            unique[key] = rec
            continue

        duplicates_removed += 1
        if _record_quality_score(rec) > _record_quality_score(unique[key]):
            unique[key] = rec

    return list(unique.values()), duplicates_removed


async def _dismiss_consent_if_present(page: Page) -> None:
    """Menutup dialog persetujuan cookie Google jika muncul."""
    for label in ("Terima semua", "Accept all", "Setuju"):
        btn = page.locator(f'button:has-text("{label}")').first
        try:
            if await btn.count() > 0 and await btn.is_visible():
                await btn.click(timeout=2000)
                await page.wait_for_timeout(1000)
                return
        except Exception:
            pass


async def _parse_single_place_page(page: Page, query: str) -> list[dict[str, Any]]:
    """Menangani halaman detail Google Maps jika pencarian langsung redirect ke /place/."""
    try:
        name_el = page.locator("h1.DUwDvf").first
        if await name_el.count() == 0:
            return []
        nama_tempat = clean_place_name(_clean_icon_glyphs(await name_el.inner_text()))
        if not nama_tempat:
            return []

        kategori_raw = ""
        cat_btn = page.locator("button.DkEaL").first
        if await cat_btn.count() > 0:
            kategori_raw = _clean_icon_glyphs(await cat_btn.inner_text())

        rating: Optional[float] = None
        jumlah_ulasan = 0
        rating_el = page.locator("div.F7nice").first
        if await rating_el.count() > 0:
            r_text = await rating_el.inner_text()
            r_match = re.search(r"(\d[.,]\d)", r_text)
            if r_match:
                rating = float(r_match.group(1).replace(",", "."))
            c_match = re.search(r"\(([\d.,]+)\)", r_text)
            if c_match:
                val = c_match.group(1).replace(".", "").replace(",", "")
                if val.isdigit():
                    jumlah_ulasan = int(val)

        lat, lng = extract_coords_from_url(page.url)
        kategori_umkm = broaden_umkm_category(kategori_raw, nama_tempat=nama_tempat, query=query)
        return [
            {
                "nama_tempat": nama_tempat,
                "kategori_umkm": kategori_umkm,
                "wilayah": None,
                "jumlah_ulasan": jumlah_ulasan,
                "rating": rating,
                "latitude": lat,
                "longitude": lng,
            }
        ]
    except Exception:
        return []


async def _scroll_feed_to_end(page: Page, max_scroll_steps: int = 25) -> None:
    """Melakukan scroll dinamis pada panel div[role='feed'] sampai akhir daftar atau mentok."""
    feed = page.locator('div[role="feed"]').first
    previous_count = 0
    stalled_attempts = 0

    for _ in range(max_scroll_steps):
        try:
            await feed.evaluate("(el) => { el.scrollTop = el.scrollHeight; }")
        except Exception:
            await page.mouse.wheel(0, 5000)

        await page.wait_for_timeout(1000)
        if await page.locator("span.HlvSq").count() > 0:
            break

        current_count = await page.locator('div[role="feed"] a.hfpxzc').count()
        if current_count == previous_count:
            stalled_attempts += 1
            if stalled_attempts >= 4:
                break
        else:
            stalled_attempts = 0
            previous_count = current_count


def build_search_url(query: str) -> tuple[str, str]:
    """Membangun URL pencarian Google Maps dan label query bersih (mendukung format grid @lat,lng,zoom)."""
    grid_match = re.match(r"^(.*?)\s+@([-0-9.]+,[-0-9.]+,\d+z)$", query.strip())
    if grid_match:
        term = grid_match.group(1).strip()
        viewport = grid_match.group(2).strip()
        return f"https://www.google.com/maps/search/{urllib.parse.quote(term)}/@{viewport}", term
    return f"https://www.google.com/maps/search/{urllib.parse.quote(query)}", query


async def scrape_query_on_page(
    page: Page,
    query: str,
    max_scroll_steps: int = 25,
) -> list[dict[str, Any]]:
    """Menjalankan satu kueri pencarian Google Maps dan mengembalikan daftar kartu hasil."""
    url, clean_term = build_search_url(query)
    await page.goto(url, timeout=35000)
    await _dismiss_consent_if_present(page)

    try:
        await page.wait_for_selector('div[role="feed"], h1.DUwDvf', timeout=18000)
    except PlaywrightTimeoutError:
        return []

    if await page.locator('div[role="feed"]').count() == 0 and "/place/" in page.url:
        await page.wait_for_timeout(1500)
        return await _parse_single_place_page(page, clean_term)

    await page.wait_for_timeout(1200)
    await _scroll_feed_to_end(page, max_scroll_steps=max_scroll_steps)

    cards = await page.locator('div[role="feed"] > div').all()
    parsed: list[dict[str, Any]] = []
    for card in cards:
        anchor = card.locator("a.hfpxzc").first
        if await anchor.count() == 0:
            continue
        try:
            name_attr = await anchor.get_attribute("aria-label")
            href = await anchor.get_attribute("href")
            card_text = await card.inner_text()
        except Exception:
            continue

        item = parse_card_data(name_attr, card_text, href, query=clean_term)
        if item is not None:
            parsed.append(item)

    return parsed


def _save_records_csv(records: list[dict[str, Any]], output_csv: Path) -> Path:
    """Menyimpan hasil ke file CSV secara aman dengan fallback bila file sedang dibuka di Excel."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records, columns=CSV_COLUMNS)
    tmp_path = output_csv.with_suffix(".csv.tmp")
    fallback_csv = output_csv.with_name(f"{output_csv.stem}_terbaru.csv")
    df.to_csv(tmp_path, index=False, encoding="utf-8-sig")

    for attempt in range(4):
        try:
            os.replace(tmp_path, output_csv)
            if fallback_csv.exists():
                try:
                    fallback_csv.unlink()
                except OSError:
                    pass
            return output_csv
        except PermissionError:
            if attempt < 3:
                time.sleep(0.25)

    os.replace(tmp_path, fallback_csv)
    print(
        f"  [!] File {output_csv.name} sedang terkunci/dibuka di program lain (misal Excel). "
        f"Sementara disimpan ke {fallback_csv.name}."
    )
    return fallback_csv


def _read_records_from_csv(path: Path) -> list[dict[str, Any]]:
    """Membaca baris CSV dan menormalkan tipe kolomnya."""
    if not path.exists():
        return []
    df_old = pd.read_csv(path)
    for col in CSV_COLUMNS:
        if col not in df_old.columns:
            df_old[col] = None
    df_old = df_old[CSV_COLUMNS]
    rows: list[dict[str, Any]] = []
    for rec in df_old.to_dict("records"):
        if pd.isna(rec.get("rating")):
            rec["rating"] = None
        else:
            rec["rating"] = float(rec["rating"])
        rec["jumlah_ulasan"] = int(rec.get("jumlah_ulasan") or 0)
        rows.append(rec)
    return rows


def _load_existing_state(
    output_csv: Path,
    progress_file: Path,
    resume: bool,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Memuat data CSV dan daftar kueri selesai sebelumnya bila mode resume aktif."""
    if not resume:
        if progress_file.exists():
            progress_file.unlink()
        return [], set()

    fallback_csv = output_csv.with_name(f"{output_csv.stem}_terbaru.csv")
    tmp_path = output_csv.with_suffix(".csv.tmp")
    combined_rows: list[dict[str, Any]] = []
    for candidate in (output_csv, fallback_csv, tmp_path):
        combined_rows.extend(_read_records_from_csv(candidate))
    existing_records, _ = deduplicate_places(combined_rows)

    completed_queries: set[str] = set()
    if progress_file.exists():
        try:
            state = json.loads(progress_file.read_text(encoding="utf-8"))
            completed_queries = set(state.get("completed_queries", []))
        except Exception:
            completed_queries = set()

    return existing_records, completed_queries


def _save_progress(progress_file: Path, completed_queries: set[str]) -> None:
    """Menyimpan daftar kueri yang sudah selesai ke file progress."""
    progress_file.parent.mkdir(parents=True, exist_ok=True)
    progress_file.write_text(
        json.dumps({"completed_queries": sorted(completed_queries)}, indent=2),
        encoding="utf-8",
    )


async def scrape_umkm_sarijadi_sukarasa(
    output_csv: Path = DEFAULT_OUTPUT_CSV,
    progress_file: Path = DEFAULT_PROGRESS_FILE,
    headless: bool = True,
    concurrency: int = 2,
    max_scroll_steps: int = 25,
    max_queries: Optional[int] = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Menjalankan pipeline scraping UMKM Sarijadi dan Sukarasa hingga tersimpan ke satu file CSV."""
    boundaries = load_region_boundaries()
    all_queries = build_target_queries()
    if max_queries is not None:
        all_queries = all_queries[:max_queries]

    records, completed_queries = _load_existing_state(output_csv, progress_file, resume=resume)
    pending = [(idx, w, q) for idx, (w, q) in enumerate(all_queries, 1) if q not in completed_queries]

    stats = {
        "total_queries": len(all_queries),
        "queries_executed": 0,
        "raw_cards_found": 0,
        "outside_boundary_skipped": 0,
        "duplicates_removed": 0,
        "final_saved": len(records),
    }

    if not pending:
        records, deduped = deduplicate_places(records)
        stats["duplicates_removed"] = deduped
        stats["final_saved"] = len(records)
        _save_records_csv(records, output_csv)
        print(f"Semua {len(all_queries)} kueri sudah selesai. Total data unik: {len(records)}")
        return stats

    lock = asyncio.Lock()
    sem = asyncio.Semaphore(max(1, concurrency))

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=headless)
        context = await browser.new_context(locale="id-ID", user_agent=DESKTOP_USER_AGENT)

        async def worker(idx: int, target_wilayah: str, query: str) -> None:
            nonlocal records
            async with sem:
                page = await context.new_page()
                try:
                    scraped = await scrape_query_on_page(
                        page, query=query, max_scroll_steps=max_scroll_steps
                    )
                except Exception as exc:
                    print(f"[{idx}/{len(all_queries)}] Error pada '{query}': {exc}")
                    scraped = []
                finally:
                    await page.close()

                inside_items: list[dict[str, Any]] = []
                outside_count = 0
                for item in scraped:
                    detected_wilayah = classify_wilayah(
                        item.get("latitude"),
                        item.get("longitude"),
                        boundaries=boundaries,
                    )
                    if detected_wilayah is None:
                        outside_count += 1
                        continue
                    item["wilayah"] = detected_wilayah
                    inside_items.append(item)

                async with lock:
                    stats["queries_executed"] += 1
                    stats["raw_cards_found"] += len(scraped)
                    stats["outside_boundary_skipped"] += outside_count

                    merged, dup_count = deduplicate_places(records + inside_items)
                    records = merged
                    stats["duplicates_removed"] += dup_count
                    stats["final_saved"] = len(records)

                    completed_queries.add(query)
                    if stats["queries_executed"] % 5 == 0:
                        _save_records_csv(records, output_csv)
                    _save_progress(progress_file, completed_queries)

                    print(
                        f"[{idx}/{len(all_queries)}] ({target_wilayah}) '{query}' -> "
                        f"kartu={len(scraped)}, masuk_wilayah={len(inside_items)}, "
                        f"luar_wilayah={outside_count}, total_unik={len(records)}"
                    )
                await asyncio.sleep(0.8)

        await asyncio.gather(*(worker(idx, w, q) for idx, w, q in pending))
        await browser.close()

    final_path = _save_records_csv(records, output_csv)
    _save_progress(progress_file, completed_queries)
    stats["output_path"] = str(final_path)

    # Ringkasan akhir per wilayah
    sarijadi_cnt = sum(1 for r in records if r.get("wilayah") == "Sarijadi")
    sukarasa_cnt = sum(1 for r in records if r.get("wilayah") == "Sukarasa")
    print(
        f"\nScraping selesai! Total unik tersimpan ke {final_path}: {len(records)} "
        f"(Sarijadi={sarijadi_cnt}, Sukarasa={sukarasa_cnt}, "
        f"luar_batas_dibuang={stats['outside_boundary_skipped']}, "
        f"duplikat_dihapus={stats['duplicates_removed']})"
    )
    return stats


def main() -> None:
    """Entrypoint CLI untuk menjalankan scraping UMKM Sarijadi dan Sukarasa."""
    parser = argparse.ArgumentParser(
        description="Scraper UMKM Google Maps untuk wilayah Kelurahan Sarijadi dan Sukarasa, Bandung."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help="Path file CSV output utama.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Mulai scraping dari awal dan timpa progres/CSV sebelumnya.",
    )
    parser.add_argument(
        "--headed",
        action="store_true",
        help="Tampilkan jendela browser Chromium saat scraping.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=2,
        help="Jumlah tab paralel untuk scraping (default: 2).",
    )
    parser.add_argument(
        "--max-scroll",
        type=int,
        default=25,
        help="Maksimum langkah scroll per kueri (default: 25).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Batasi jumlah kueri (opsional, untuk uji cepat).",
    )
    args = parser.parse_args()

    asyncio.run(
        scrape_umkm_sarijadi_sukarasa(
            output_csv=args.output,
            headless=not args.headed,
            concurrency=args.concurrency,
            max_scroll_steps=args.max_scroll,
            max_queries=args.limit,
            resume=not args.fresh,
        )
    )


if __name__ == "__main__":
    main()
