"""Scraper modular Google Maps untuk lokasi, metadata, status operasional, dan ulasan UMKM.

Mengadaptasi metode Playwright async dari proyek Local_Google_Maps_Scraper:
- Pencarian & scrolling daftar tempat pada Google Maps (locale id-ID)
- Ekstraksi halaman detail tempat: id_tempat, kategori_asli, alamat, rating, jumlah_ulasan,
  status_operasional (Aktif / Tutup Permanen), serta koordinat WGS84 + UTM Zona 48S
- Ekstraksi tab Ulasan (diurutkan Terbaru) untuk mengambil teks_ulasan, rating_bintang (1-5),
  dan waktu_ulasan (YYYY-MM-DD) tanpa menyimpan nama maupun foto profil pengulas
- Penyimpanan relasional ke CSV dan Parquet dengan dukungan resume/checkpoint
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import urllib.parse
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from playwright.async_api import Page, async_playwright

from src.cleaning import clean_place_name
from src.geo_utils import classify_wilayah
from src.umkm_config import broaden_umkm_category

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
DEFAULT_PROFILE_DIR = BASE_DIR / ".chrome_profile"
LEGACY_CSV = BASE_DIR / "data" / "legacy" / "umkm_sarijadi_sukarasa.csv"

LOKASI_RAW_CSV = RAW_DIR / "umkm_lokasi_raw.csv"
LOKASI_RAW_PARQUET = RAW_DIR / "umkm_lokasi_raw.parquet"
REVIEWS_RAW_CSV = RAW_DIR / "umkm_reviews_raw.csv"
REVIEWS_RAW_PARQUET = RAW_DIR / "umkm_reviews_raw.parquet"
ENRICH_PROGRESS_JSON = RAW_DIR / ".enrich_progress.json"

DESKTOP_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

LOKASI_COLUMNS = [
    "id_tempat",
    "nama_usaha",
    "kategori_asli",
    "kategori",
    "alamat",
    "latitude",
    "longitude",
    "utm_x",
    "utm_y",
    "kelurahan",
    "rating_rata",
    "jumlah_rating",
    "jumlah_ulasan",
    "status_operasional",
    "tanggal_ulasan_terakhir",
]

REVIEWS_COLUMNS = [
    "id_ulasan",
    "id_tempat",
    "nama_usaha",
    "kelurahan",
    "kategori",
    "teks_ulasan",
    "rating_bintang",
    "waktu_ulasan",
]


def latlng_to_utm48s(lat: Optional[float], lng: Optional[float]) -> tuple[Optional[float], Optional[float]]:
    """Mengonversi koordinat WGS84 (lat, lng) ke proyeksi UTM Zona 48S (EPSG:32748, meter)."""
    if lat is None or lng is None or pd.isna(lat) or pd.isna(lng):
        return None, None
    try:
        from pyproj import Transformer

        transformer = Transformer.from_crs("EPSG:4326", "EPSG:32748", always_xy=True)
        x, y = transformer.transform(float(lng), float(lat))
        return round(float(x), 2), round(float(y), 2)
    except Exception:
        return None, None


def extract_place_id(url: Optional[str], nama_usaha: str, lat: Optional[float], lng: Optional[float]) -> str:
    """Mengekstrak ID unik Google Maps (!1s0x...:0x...) atau membuat ID deterministik."""
    if url:
        m = re.search(r"!1s(0x[0-9a-fA-F]+:0x[0-9a-fA-F]+)", url)
        if m:
            return f"gm_{m.group(1)}"
        m_cid = re.search(r"!1s([A-Za-z0-9_-]{10,})", url)
        if m_cid:
            return f"gm_{m_cid.group(1)}"
    seed = f"{nama_usaha.lower().strip()}|{round(float(lat or 0), 5)}|{round(float(lng or 0), 5)}"
    digest = hashlib.sha1(seed.encode("utf-8")).hexdigest()[:16]
    return f"umkm_{digest}"


def parse_relative_date(text: Optional[str], ref_date: Optional[date] = None) -> Optional[str]:
    """Mengonversi string waktu relatif Google Maps ('2 bulan lalu', 'setahun lalu') ke YYYY-MM-DD."""
    if not text:
        return None
    ref = ref_date or datetime.now().date()
    s = " ".join(str(text).lower().strip().split())
    s = re.sub(r"^diedit\s+", "", s)
    s = re.sub(r"^edited\s+", "", s)

    # Jika sudah format tanggal ISO
    iso_m = re.search(r"(\d{4}-\d{2}-\d{2})", s)
    if iso_m:
        return iso_m.group(1)

    if any(k in s for k in ("baru saja", "just now", "hari ini", "today")):
        return ref.isoformat()
    if any(k in s for k in ("kemarin", "yesterday")):
        return (ref - timedelta(days=1)).isoformat()

    # Angka kata tunggal dalam Bahasa Indonesia/Inggris
    s = re.sub(r"\bse(hari|minggu|bulan|tahun)\b", r"1 \1", s)
    s = re.sub(r"\b(?:a|an)\s+(day|week|month|year)\b", r"1 \1", s)

    m = re.search(r"(\d+)\s*(detik|menit|jam|hari|minggu|bulan|tahun|second|minute|hour|day|week|month|year)", s)
    if not m:
        return None

    qty = int(m.group(1))
    unit = m.group(2)
    if unit in {"detik", "menit", "jam", "second", "minute", "hour"}:
        return ref.isoformat()
    if unit in {"hari", "day"}:
        return (ref - timedelta(days=qty)).isoformat()
    if unit in {"minggu", "week"}:
        return (ref - timedelta(weeks=qty)).isoformat()
    if unit in {"bulan", "month"}:
        return (ref - timedelta(days=qty * 30)).isoformat()
    if unit in {"tahun", "year"}:
        return (ref - timedelta(days=qty * 365)).isoformat()
    return None


def _parse_star_rating(aria_label: Optional[str]) -> Optional[int]:
    """Mengambil rating bintang (1-5) dari aria-label elemen bintang ulasan Google Maps."""
    if not aria_label:
        return None
    m = re.search(r"(\d)\s*(?:dari\s*5|out of 5|bintang|stars?)", aria_label.lower())
    if m:
        val = int(m.group(1))
        if 1 <= val <= 5:
            return val
    m2 = re.search(r"^(\d)\b", aria_label.strip())
    if m2:
        val = int(m2.group(1))
        if 1 <= val <= 5:
            return val
    return None


def _clean_text(text: str) -> str:
    """Membersihkan ikon PUA dan spasi berlebih pada teks DOM."""
    cleaned = "".join(ch for ch in (text or "") if not (0xE000 <= ord(ch) <= 0xF8FF))
    return " ".join(cleaned.replace("\xa0", " ").split()).strip()


def _detect_operational_status(main_text: str) -> str:
    """Mendeteksi apakah toko berstatus Aktif atau Tutup Permanen."""
    low = (main_text or "").lower()
    if "tutup permanen" in low or "permanently closed" in low:
        return "Tutup Permanen"
    return "Aktif"


class RateLimitError(RuntimeError):
    """Dilempar saat Google Maps mengarahkan ke halaman verifikasi /sorry/."""


async def _navigate_to_place(page: Page, nama_usaha: str, lat: float, lng: float) -> Optional[str]:
    """Membuka halaman detail tempat pada Google Maps berdasarkan nama dan koordinat."""
    url = f"https://www.google.com/maps/search/{urllib.parse.quote(nama_usaha)}/@{lat:.6f},{lng:.6f},18z"
    await page.goto(url, timeout=25000)
    if "/sorry/" in page.url:
        raise RateLimitError("Google mengarahkan ke halaman verifikasi /sorry/index.")
    try:
        await page.wait_for_selector('h1.DUwDvf, div[role="feed"] a.hfpxzc', timeout=10000)
    except Exception:
        return None

    if "/place/" not in page.url:
        feed_links = await page.locator('div[role="feed"] a.hfpxzc').all()
        if feed_links:
            best_link = feed_links[0]
            best_score = -1
            target_words = set(re.sub(r"[^\w\s]", " ", nama_usaha.lower()).split())
            for link in feed_links[:6]:
                aria = await link.get_attribute("aria-label")
                if aria:
                    aria_words = set(re.sub(r"[^\w\s]", " ", aria.lower()).split())
                    score = len(target_words.intersection(aria_words))
                    if score > best_score:
                        best_score = score
                        best_link = link
            try:
                await best_link.click(timeout=5000)
                await page.wait_for_selector("h1.DUwDvf", timeout=8000)
            except Exception:
                return None

    return page.url if await page.locator("h1.DUwDvf").count() > 0 else None


async def _sort_reviews_newest(page: Page) -> None:
    """Mengurutkan ulasan berdasarkan Terbaru agar tanggal_ulasan_terakhir akurat."""
    for sel in ('button[aria-label*="Urutkan"]', 'button[aria-label*="Sort"]', 'button:has-text("Urutkan")'):
        btn = page.locator(sel).first
        try:
            if await btn.count() > 0 and await btn.is_visible():
                await btn.click(timeout=2000)
                await page.wait_for_timeout(800)
                for opt in ('div[role="menuitemradio"]:has-text("Terbaru")', 'div[role="menuitemradio"]:has-text("Newest")'):
                    opt_el = page.locator(opt).first
                    if await opt_el.count() > 0 and await opt_el.is_visible():
                        await opt_el.click(timeout=2000)
                        await page.wait_for_timeout(1500)
                        return
        except Exception:
            pass


async def scrape_place_detail_and_reviews(
    page: Page,
    place_row: dict[str, Any],
    max_reviews: int = 25,
    skip_reviews: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Mengekstrak metadata detail tempat dan daftar ulasan pelanggan (tanpa identitas pengulas)."""
    nama = str(place_row.get("nama_usaha", place_row.get("nama_tempat", "")))
    lat = float(place_row["latitude"])
    lng = float(place_row["longitude"])
    kelurahan = str(place_row.get("kelurahan", place_row.get("wilayah", ""))) or (classify_wilayah(lat, lng) or "")
    kategori = str(place_row.get("kategori", place_row.get("kategori_umkm", "")))

    utm_x, utm_y = latlng_to_utm48s(lat, lng)
    place_url = await _navigate_to_place(page, nama, lat, lng)
    id_tempat = extract_place_id(place_url, nama, lat, lng)

    alamat = ""
    kategori_asli = kategori
    status_operasional = "Aktif"
    rating_rata = place_row.get("rating_rata", place_row.get("rating"))
    rating_rata = float(rating_rata) if rating_rata is not None and pd.notna(rating_rata) else None
    jumlah_rating = int(place_row.get("jumlah_rating", place_row.get("jumlah_ulasan", 0)) or 0)
    jumlah_ulasan = jumlah_rating
    tanggal_terakhir: Optional[str] = None
    reviews_out: list[dict[str, Any]] = []

    if place_url is None:
        meta = {
            "id_tempat": id_tempat,
            "nama_usaha": clean_place_name(nama),
            "kategori_asli": kategori_asli,
            "kategori": broaden_umkm_category(kategori_asli, nama),
            "alamat": alamat,
            "latitude": round(lat, 6),
            "longitude": round(lng, 6),
            "utm_x": utm_x,
            "utm_y": utm_y,
            "kelurahan": kelurahan,
            "rating_rata": rating_rata,
            "jumlah_rating": jumlah_rating,
            "jumlah_ulasan": jumlah_ulasan,
            "status_operasional": status_operasional,
            "tanggal_ulasan_terakhir": tanggal_terakhir,
        }
        return meta, reviews_out

    try:
        main_panel = page.locator('div[role="main"]').first
        main_text = await main_panel.inner_text() if await main_panel.count() > 0 else ""
        status_operasional = _detect_operational_status(main_text)

        addr_btn = page.locator('button[data-item-id="address"]').first
        if await addr_btn.count() > 0:
            alamat = _clean_text(await addr_btn.inner_text())

        cat_btn = page.locator("button.DkEaL").first
        if await cat_btn.count() > 0:
            raw_cat = _clean_text(await cat_btn.inner_text())
            if raw_cat:
                kategori_asli = raw_cat

        rating_el = page.locator("div.F7nice").first
        if await rating_el.count() > 0:
            r_text = await rating_el.inner_text()
            r_m = re.search(r"(\d[.,]\d)", r_text)
            if r_m:
                rating_rata = round(float(r_m.group(1).replace(",", ".")), 1)
            c_m = re.search(r"\(([\d.,]+)\)", r_text)
            if c_m:
                val = c_m.group(1).replace(".", "").replace(",", "")
                if val.isdigit():
                    jumlah_rating = int(val)
                    jumlah_ulasan = int(val)
    except Exception:
        pass

    # Buka tab Ulasan jika tempat berstatus Aktif dan memiliki ulasan
    # max_reviews <= 0 berarti ambil SEMUA ulasan yang tersedia di Google Maps
    limit: Optional[int] = None if max_reviews <= 0 else max_reviews
    if jumlah_rating > 0 and not skip_reviews:
        tab_clicked = False
        for selector in (
            'button[role="tab"]:has-text("Ulasan")',
            'button[role="tab"]:has-text("Reviews")',
            'button[role="tab"][aria-label*="Ulasan"]',
            'button[role="tab"][aria-label*="Reviews"]',
        ):
            el = page.locator(selector).first
            try:
                if await el.count() > 0 and await el.is_visible():
                    await el.click(force=True, timeout=2500)
                    tab_clicked = True
                    await page.wait_for_timeout(1800)
                    break
            except Exception:
                pass

        if tab_clicked:
            await _sort_reviews_newest(page)
            # Scroll kontainer ulasan (mendukung scroll penuh saat limit=None)
            review_cards_loc = page.locator("div[data-review-id].jftiEf, div[data-review-id]")
            max_scrolls = 600 if limit is None else max(10, (limit // 5) + 4)
            stall_limit = 5 if limit is None else 3
            prev_cnt = 0
            stalled = 0
            for _ in range(max_scrolls):
                cnt = await review_cards_loc.count()
                if limit is not None and cnt >= limit:
                    break
                if cnt == prev_cnt:
                    stalled += 1
                    if stalled >= stall_limit:
                        break
                else:
                    stalled = 0
                    prev_cnt = cnt
                try:
                    scrolled = await page.evaluate("""() => {
                        const card = document.querySelector("div[data-review-id]");
                        if (!card) return false;
                        let cur = card.parentElement;
                        while (cur && cur.scrollHeight <= cur.clientHeight + 20) {
                            cur = cur.parentElement;
                        }
                        if (cur) {
                            cur.scrollTop = cur.scrollHeight;
                            return true;
                        }
                        return false;
                    }""")
                    if not scrolled:
                        if cnt > 0:
                            await review_cards_loc.nth(cnt - 1).scroll_into_view_if_needed(timeout=1500)
                        await page.keyboard.press("PageDown")
                except Exception:
                    await page.keyboard.press("PageDown")
                await page.wait_for_timeout(900)

            # Ekspansi ulasan panjang ("Lainnya" / "More")
            try:
                more_btns = await page.locator("button.w8nwRe").all()
                target_more = more_btns if limit is None else more_btns[:limit]
                for btn in target_more:
                    if await btn.is_visible():
                        await btn.click(force=True, timeout=800)
            except Exception:
                pass

            cards = await page.locator("div[data-review-id].jftiEf").all()
            if not cards:
                cards = await page.locator("div[data-review-id]").all()

            seen_rev_ids: set[str] = set()
            target_cards = cards if limit is None else cards[:limit]
            for idx, card in enumerate(target_cards):
                try:
                    rev_id = await card.get_attribute("data-review-id")
                    if not rev_id or rev_id in seen_rev_ids:
                        continue
                    seen_rev_ids.add(rev_id)

                    star_el = card.locator("span.kvMYJc").first
                    star_aria = await star_el.get_attribute("aria-label") if await star_el.count() > 0 else None
                    rating_bintang = _parse_star_rating(star_aria)

                    date_el = card.locator("span.rsqaWe").first
                    date_txt = await date_el.inner_text() if await date_el.count() > 0 else ""
                    waktu_ulasan = parse_relative_date(date_txt)

                    text_el = card.locator("span.wiI7pd").first
                    teks_ulasan = _clean_text(await text_el.inner_text()) if await text_el.count() > 0 else ""

                    if waktu_ulasan and (tanggal_terakhir is None or waktu_ulasan > tanggal_terakhir):
                        tanggal_terakhir = waktu_ulasan

                    reviews_out.append(
                        {
                            "id_ulasan": rev_id,
                            "id_tempat": id_tempat,
                            "nama_usaha": clean_place_name(nama),
                            "kelurahan": kelurahan,
                            "kategori": broaden_umkm_category(kategori_asli, nama),
                            "teks_ulasan": teks_ulasan,
                            "rating_bintang": rating_bintang,
                            "waktu_ulasan": waktu_ulasan or "",
                        }
                    )
                except Exception:
                    continue

    meta = {
        "id_tempat": id_tempat,
        "nama_usaha": clean_place_name(nama),
        "kategori_asli": kategori_asli,
        "kategori": broaden_umkm_category(kategori_asli, nama),
        "alamat": alamat,
        "latitude": round(lat, 6),
        "longitude": round(lng, 6),
        "utm_x": utm_x,
        "utm_y": utm_y,
        "kelurahan": kelurahan,
        "rating_rata": rating_rata,
        "jumlah_rating": jumlah_rating,
        "jumlah_ulasan": jumlah_ulasan,
        "status_operasional": status_operasional,
        "tanggal_ulasan_terakhir": tanggal_terakhir or "",
    }
    return meta, reviews_out


def save_relational_datasets(
    lokasi_rows: list[dict[str, Any]],
    review_rows: list[dict[str, Any]],
    lokasi_csv: Path = LOKASI_RAW_CSV,
    lokasi_parquet: Path = LOKASI_RAW_PARQUET,
    reviews_csv: Path = REVIEWS_RAW_CSV,
    reviews_parquet: Path = REVIEWS_RAW_PARQUET,
) -> None:
    """Menyimpan dataset relasional lokasi dan ulasan ke CSV dan Parquet."""
    lokasi_csv.parent.mkdir(parents=True, exist_ok=True)
    reviews_csv.parent.mkdir(parents=True, exist_ok=True)

    df_loc = pd.DataFrame(lokasi_rows, columns=LOKASI_COLUMNS)
    if not df_loc.empty:
        df_loc = df_loc.drop_duplicates(subset=["id_tempat"], keep="last").reset_index(drop=True)
    df_loc.to_csv(lokasi_csv, index=False, encoding="utf-8-sig")
    df_loc.to_parquet(lokasi_parquet, index=False)

    df_rev = pd.DataFrame(review_rows, columns=REVIEWS_COLUMNS)
    if not df_rev.empty:
        df_rev = df_rev.drop_duplicates(subset=["id_ulasan"], keep="last").reset_index(drop=True)
    df_rev.to_csv(reviews_csv, index=False, encoding="utf-8-sig")
    df_rev.to_parquet(reviews_parquet, index=False)


async def interactive_google_login(user_data_dir: Path = DEFAULT_PROFILE_DIR) -> None:
    """Membuka Chrome persisten agar pengguna dapat login ke Google Maps secara manual."""
    user_data_dir.mkdir(parents=True, exist_ok=True)
    print(f"Membuka browser dengan profil: {user_data_dir}")
    print("Silakan login ke akun Google Anda di jendela Chrome yang terbuka, lalu buka Google Maps.")
    print("Setelah selesai login dan memastikan ulasan tampil penuh, TUTUP jendela Chrome untuk menyimpan sesi.")
    async with async_playwright() as p:
        context = await p.chromium.launch_persistent_context(
            user_data_dir=str(user_data_dir),
            headless=False,
            locale="id-ID",
            user_agent=DESKTOP_USER_AGENT,
            args=["--disable-blink-features=AutomationControlled"],
        )
        page = context.pages[0] if context.pages else await context.new_page()
        await page.goto("https://www.google.com/maps", timeout=45000)
        try:
            while context.pages:
                await asyncio.sleep(1.0)
        except Exception:
            pass
        await context.close()
    print(f"Sesi login tersimpan di {user_data_dir}.")


async def enrich_locations_and_reviews(
    source_csv: Path = LEGACY_CSV,
    max_places: Optional[int] = None,
    max_reviews_per_place: int = 20,
    concurrency: int = 4,
    resume: bool = True,
    output_dir: Optional[Path] = None,
    skip_reviews: bool = False,
    user_data_dir: Optional[Path] = None,
    headless: bool = True,
) -> dict[str, int]:
    """Memperkaya dataset lokasi UMKM dengan metadata detail, status aktif, dan ulasan pelanggan."""
    target_dir = output_dir or RAW_DIR
    lokasi_csv = target_dir / "umkm_lokasi_raw.csv"
    lokasi_parquet = target_dir / "umkm_lokasi_raw.parquet"
    reviews_csv = target_dir / "umkm_reviews_raw.csv"
    reviews_parquet = target_dir / "umkm_reviews_raw.parquet"
    progress_json = target_dir / ".enrich_progress.json"

    df_src = pd.read_csv(source_csv)
    if max_places is not None:
        df_src = df_src.head(max_places)

    lokasi_rows: list[dict[str, Any]] = []
    review_rows: list[dict[str, Any]] = []
    done_keys: set[str] = set()

    if resume and progress_json.exists():
        try:
            done_keys = set(json.loads(progress_json.read_text(encoding="utf-8")).get("done_keys", []))
        except Exception:
            done_keys = set()
    if resume and lokasi_parquet.exists():
        lokasi_rows = pd.read_parquet(lokasi_parquet).to_dict("records")
    if resume and reviews_parquet.exists():
        review_rows = pd.read_parquet(reviews_parquet).to_dict("records")

    def row_key(r: dict[str, Any]) -> str:
        return f"{r['nama_tempat']}|{round(float(r['latitude']), 5)}|{round(float(r['longitude']), 5)}"

    pending = [r for r in df_src.to_dict("records") if row_key(r) not in done_keys]
    total = len(df_src)
    mode_label = "SEMUA ULASAN" if max_reviews_per_place <= 0 else f"maks {max_reviews_per_place}/tempat"
    print(f"Target dir: {target_dir} | Mode ulasan: {mode_label}")
    print(f"Total target: {total} | Sudah selesai: {len(done_keys)} | Tersisa: {len(pending)}")

    if not pending:
        save_relational_datasets(
            lokasi_rows, review_rows,
            lokasi_csv=lokasi_csv, lokasi_parquet=lokasi_parquet,
            reviews_csv=reviews_csv, reviews_parquet=reviews_parquet,
        )
        return {"lokasi": len(lokasi_rows), "reviews": len(review_rows)}

    lock = asyncio.Lock()
    sem = asyncio.Semaphore(max(1, concurrency))
    stop_event = asyncio.Event()
    processed_now = 0

    async with async_playwright() as p:
        browser = None
        if user_data_dir is not None:
            user_data_dir.mkdir(parents=True, exist_ok=True)
            context = await p.chromium.launch_persistent_context(
                user_data_dir=str(user_data_dir),
                headless=headless,
                locale="id-ID",
                user_agent=DESKTOP_USER_AGENT,
                args=["--disable-blink-features=AutomationControlled"],
            )
        else:
            browser = await p.chromium.launch(headless=headless)
            context = await browser.new_context(locale="id-ID", user_agent=DESKTOP_USER_AGENT)

        async def worker(row: dict[str, Any]) -> None:
            nonlocal processed_now
            if stop_event.is_set():
                return
            async with sem:
                if stop_event.is_set():
                    return
                page = await context.new_page()
                try:
                    meta, revs = await scrape_place_detail_and_reviews(
                        page, row, max_reviews=max_reviews_per_place, skip_reviews=skip_reviews
                    )
                except RateLimitError as exc:
                    if not stop_event.is_set():
                        print(f"[RATE LIMIT] {exc} — menghentikan batch secara aman tanpa menandai gagal sebagai selesai.")
                        stop_event.set()
                    return
                except Exception:
                    meta = {
                        "id_tempat": extract_place_id(None, str(row["nama_tempat"]), row["latitude"], row["longitude"]),
                        "nama_usaha": str(row["nama_tempat"]),
                        "kategori_asli": str(row["kategori_umkm"]),
                        "kategori": str(row["kategori_umkm"]),
                        "alamat": "",
                        "latitude": round(float(row["latitude"]), 6),
                        "longitude": round(float(row["longitude"]), 6),
                        "utm_x": latlng_to_utm48s(row["latitude"], row["longitude"])[0],
                        "utm_y": latlng_to_utm48s(row["latitude"], row["longitude"])[1],
                        "kelurahan": str(row["wilayah"]),
                        "rating_rata": row.get("rating"),
                        "jumlah_rating": int(row.get("jumlah_ulasan") or 0),
                        "jumlah_ulasan": int(row.get("jumlah_ulasan") or 0),
                        "status_operasional": "Aktif",
                        "tanggal_ulasan_terakhir": "",
                    }
                    revs = []
                finally:
                    await page.close()

                async with lock:
                    lokasi_rows.append(meta)
                    review_rows.extend(revs)
                    done_keys.add(row_key(row))
                    processed_now += 1
                    if processed_now % 25 == 0:
                        save_relational_datasets(
                            lokasi_rows, review_rows,
                            lokasi_csv=lokasi_csv, lokasi_parquet=lokasi_parquet,
                            reviews_csv=reviews_csv, reviews_parquet=reviews_parquet,
                        )
                        progress_json.parent.mkdir(parents=True, exist_ok=True)
                        progress_json.write_text(
                            json.dumps({"done_keys": sorted(done_keys)}), encoding="utf-8"
                        )
                        print(
                            f"  [{len(done_keys)}/{total}] tersimpan lokasi={len(lokasi_rows)}, "
                            f"ulasan={len(review_rows)}",
                            flush=True,
                        )

        await asyncio.gather(*(worker(r) for r in pending))
        await context.close()
        if browser is not None:
            await browser.close()

    save_relational_datasets(
        lokasi_rows, review_rows,
        lokasi_csv=lokasi_csv, lokasi_parquet=lokasi_parquet,
        reviews_csv=reviews_csv, reviews_parquet=reviews_parquet,
    )
    progress_json.parent.mkdir(parents=True, exist_ok=True)
    progress_json.write_text(json.dumps({"done_keys": sorted(done_keys)}), encoding="utf-8")
    print(f"Selesai! Lokasi={len(lokasi_rows)}, Ulasan={len(review_rows)}")
    return {"lokasi": len(lokasi_rows), "reviews": len(review_rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Scraper detail lokasi dan ulasan Google Maps UMKM.")
    parser.add_argument("--source", type=Path, default=LEGACY_CSV, help="CSV sumber hasil discovery.")
    parser.add_argument("--max-places", type=int, default=None, help="Batas jumlah tempat (opsional).")
    parser.add_argument(
        "--max-reviews",
        type=int,
        default=20,
        help="Maksimum ulasan per tempat (isi 0 untuk mengambil SEMUA ulasan).",
    )
    parser.add_argument(
        "--all-reviews",
        action="store_true",
        help="Ambil seluruh ulasan per tempat (setara --max-reviews 0).",
    )
    parser.add_argument(
        "--mode",
        choices=["active", "sample", "full"],
        default="active",
        help="Folder target: active (data/raw), sample (data/sample/raw), atau full (data/full/raw).",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Override folder output raw.")
    parser.add_argument("--concurrency", type=int, default=4, help="Jumlah tab paralel.")
    parser.add_argument("--skip-reviews", action="store_true", help="Lewati pengambilan teks ulasan.")
    parser.add_argument("--headed", action="store_true", help="Tampilkan jendela browser (non-headless).")
    parser.add_argument(
        "--user-data-dir",
        type=Path,
        default=None,
        help="Folder profil Chrome persisten (untuk memakai sesi login Google).",
    )
    parser.add_argument(
        "--login",
        action="store_true",
        help="Buka Chrome untuk login Google terlebih dahulu lalu simpan sesi ke --user-data-dir.",
    )
    parser.add_argument("--fresh", action="store_true", help="Ulangi dari awal.")
    args = parser.parse_args()

    if args.login:
        profile_dir = args.user_data_dir or DEFAULT_PROFILE_DIR
        asyncio.run(interactive_google_login(user_data_dir=profile_dir))
        return

    out_dir = args.output_dir
    if out_dir is None:
        if args.mode == "full":
            out_dir = BASE_DIR / "data" / "full" / "raw"
        elif args.mode == "sample":
            out_dir = BASE_DIR / "data" / "sample" / "raw"
        else:
            out_dir = RAW_DIR

    max_rev = 0 if args.all_reviews else args.max_reviews

    asyncio.run(
        enrich_locations_and_reviews(
            source_csv=args.source,
            max_places=args.max_places,
            max_reviews_per_place=max_rev,
            concurrency=args.concurrency,
            resume=not args.fresh,
            output_dir=out_dir,
            skip_reviews=args.skip_reviews,
            user_data_dir=args.user_data_dir,
            headless=not args.headed,
        )
    )


if __name__ == "__main__":
    main()
