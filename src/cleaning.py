"""Modul pembersihan dan standardisasi format data UMKM Sarijadi & Sukarasa."""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from src.analysis import all_categories_summary, analyze_top_umkm, filter_umkm_data
from src.geo_utils import classify_wilayah
from src.umkm_config import broaden_umkm_category, is_noise_or_non_umkm

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DEFAULT_CSV_PATH = DATA_DIR / "legacy" / "umkm_sarijadi_sukarasa.csv"
DEFAULT_XLSX_PATH = DATA_DIR / "legacy" / "umkm_sarijadi_sukarasa_clean.xlsx"

CSV_COLUMNS = [
    "nama_tempat",
    "kategori_umkm",
    "wilayah",
    "jumlah_ulasan",
    "rating",
    "latitude",
    "longitude",
]

KEEP_UPPER_ACRONYMS: set[str] = {
    "AC", "AH", "AHASS", "ATK", "BDG", "BDO", "BOD", "BPK", "BSI", "CNI", "CV",
    "DDM", "DKI", "DNA", "DPEX", "DTC", "DTF", "FB", "HCI", "HDMI", "HNI", "HP",
    "HQ", "HVAC", "ID", "IFC", "IT", "ITB", "J&T", "JNE", "JNT", "KB", "KJA", "KMA",
    "KPAD", "KSS", "LBS", "LPG", "LPK", "MMBC", "MRI", "MRM", "NHI", "OJP",
    "PAUD", "PD", "PKBM", "PLO", "PPOB", "PS", "PT", "QR", "RF", "RM", "RMA",
    "RR", "RS", "RT", "RW", "SD", "SJC", "SMA", "SMP", "SPBU", "SPPG", "SPX",
    "SS", "STNK", "SIM", "TB", "TIKI", "TLX", "TV", "UKM", "ULBI", "UMKM",
    "UNPAS", "UPC", "UPI", "UTBK", "VW", "WKS", "WRB", "II", "III", "IV",
}

LOWER_CONNECTORS: set[str] = {
    "dan", "di", "ke", "dari", "yang", "untuk", "dengan", "atau", "oleh",
    "and", "of", "the", "by", "in", "on", "at", "for", "to", "or",
}

GENERIC_SHORT_NAMES: set[str] = {"kos", "kost", "warung", "toko"}


def _smart_title_token(token: str, is_first: bool) -> str:
    """Menormalkan kapitalisasi kata sambil mempertahankan akronim dan tanda apostrof."""
    if not token:
        return token

    match = re.match(r"^([(\[{]*)(.*?)([.,)\]}]*)$", token)
    if not match:
        return token
    prefix, core, suffix = match.groups()
    if not core:
        return token

    upper_core = core.upper()
    if upper_core in KEEP_UPPER_ACRONYMS:
        return f"{prefix}{upper_core}{suffix}"

    # Pertahankan kapitalisasi khusus pemilik/brand campuran seperti d'BestO, GoMassage, O!Save
    has_mixed_internal = any(c.isupper() for c in core) and any(c.islower() for c in core) and not core[0].islower()
    if has_mixed_internal:
        return f"{prefix}{core}{suffix}"

    low = core.lower()
    if not is_first and low in LOWER_CONNECTORS:
        return f"{prefix}{low}{suffix}"

    if "." in low and not any(c.isdigit() for c in low):
        parts = low.split(".")
        return f"{prefix}" + ".".join(
            p.upper() if p.upper() in KEEP_UPPER_ACRONYMS else p.capitalize()
            for p in parts
        ) + f"{suffix}"

    if "'" in low:
        parts = low.split("'")
        rebuilt = [parts[0].capitalize()]
        for idx, p in enumerate(parts[1:], 1):
            # Kapitalisasi setelah apostrof hanya untuk awalan 1 huruf seperti D'Besto / D'Okeh
            if idx == 1 and len(parts[0]) == 1:
                rebuilt.append(p.capitalize())
            else:
                rebuilt.append(p)
        return f"{prefix}{"'".join(rebuilt)}{suffix}"

    if "-" in low:
        return f"{prefix}" + "-".join(
            p.upper() if p.upper() in KEEP_UPPER_ACRONYMS else p.capitalize()
            for p in low.split("-")
        ) + f"{suffix}"

    return f"{prefix}{low.capitalize()}{suffix}"


def clean_place_name(name: str) -> str:
    """Membersihkan karakter pengganggu dan menyeragamkan format penulisan nama tempat."""
    text = str(name or "").strip()
    if not text:
        return ""

    # Normalisasi tanda kutip, ikon PUA, dan emoji
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = "".join(
        ch for ch in text
        if not (0xE000 <= ord(ch) <= 0xF8FF or 0x1F000 <= ord(ch) <= 0x1FAFF or 0x2600 <= ord(ch) <= 0x27BF)
    )
    # Hapus tanda kutip ganda agar tidak mengganggu parser CSV/Excel
    text = text.replace('"', "")
    # Ganti pemisah bullet/pipe dan koma internal dengan ' - ' agar aman dibuka di Excel tanpa kolom bergeser
    text = re.sub(r"\s*[•|]\s*", " - ", text)
    # Tangani typo koma antar huruf singkatan di awal nama seperti "R,f plastik" -> "RF Plastik"
    if re.fullmatch(r"[A-Za-z],[A-Za-z]\s+.*", text):
        text = re.sub(r"^([A-Za-z]),([A-Za-z])", lambda m: (m.group(1) + m.group(2)).upper(), text)
    text = re.sub(r"\s*,\s*", " - ", text)
    # Rapikan spasi dalam kurung dan sekitar tanda hubung
    text = re.sub(r"\(\s+", "(", text)
    text = re.sub(r"\s+\)", ")", text)
    text = re.sub(r"\s+-\s+", " - ", text)
    text = re.sub(r"\s+", " ", text).strip(" .,-")

    tokens = text.split(" ")
    normalized_tokens = [
        _smart_title_token(tok, is_first=(idx == 0))
        for idx, tok in enumerate(tokens)
    ]
    cleaned = " ".join(normalized_tokens)
    return re.sub(r"\s+", " ", cleaned).strip(" .,-")


def haversine_meters(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Menghitung jarak geospasial (meter) antara dua koordinat."""
    radius_m = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * radius_m * math.asin(math.sqrt(a))


def _quality_rank(record: dict[str, Any]) -> tuple[int, int, int]:
    """Skor kualitas baris untuk memilih kandidat terbaik saat deduplication."""
    has_rating = 1 if record.get("rating") is not None and pd.notna(record.get("rating")) else 0
    reviews = int(record.get("jumlah_ulasan") or 0)
    specific_cat = 0 if record.get("kategori_umkm") == "Jasa & Usaha Lainnya" else 1
    return (specific_cat, has_rating, reviews)


def deduplicate_fuzzy(
    records: list[dict[str, Any]],
    distance_threshold_m: float = 50.0,
) -> tuple[list[dict[str, Any]], int]:
    """Menghapus duplikat nama yang sama pada koordinat sama atau berdekatan (<=50m)."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    removed = 0

    for rec in records:
        norm = re.sub(r"[^\w]", "", str(rec.get("nama_tempat", "")).lower())
        threshold = 10.0 if norm in GENERIC_SHORT_NAMES else distance_threshold_m
        bucket = grouped.setdefault(norm, [])

        matched_idx = None
        lat = rec.get("latitude")
        lng = rec.get("longitude")
        for idx, existing in enumerate(bucket):
            elat = existing.get("latitude")
            elng = existing.get("longitude")
            if lat is None or lng is None or elat is None or elng is None:
                if lat == elat and lng == elng:
                    matched_idx = idx
                    break
            elif haversine_meters(float(lat), float(lng), float(elat), float(elng)) <= threshold:
                matched_idx = idx
                break

        if matched_idx is None:
            bucket.append(rec)
        else:
            removed += 1
            if _quality_rank(rec) > _quality_rank(bucket[matched_idx]):
                bucket[matched_idx] = rec

    cleaned_list = [item for items in grouped.values() for item in items]
    return cleaned_list, removed


def clean_umkm_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Membersihkan seluruh kolom, menyeragamkan format, menyaring non-UMKM, dan deduplikasi."""
    total_input = len(df)
    cleaned_records: list[dict[str, Any]] = []
    outside_dropped = 0
    noise_dropped = 0

    for raw in df.to_dict("records"):
        lat_val = pd.to_numeric(raw.get("latitude"), errors="coerce")
        lng_val = pd.to_numeric(raw.get("longitude"), errors="coerce")
        if pd.isna(lat_val) or pd.isna(lng_val):
            outside_dropped += 1
            continue

        lat = round(float(lat_val), 6)
        lng = round(float(lng_val), 6)
        wilayah = classify_wilayah(lat, lng)
        if wilayah is None:
            outside_dropped += 1
            continue

        nama_clean = clean_place_name(str(raw.get("nama_tempat", "")))
        kategori_clean = broaden_umkm_category(str(raw.get("kategori_umkm", "")), nama_clean)

        if is_noise_or_non_umkm(nama_clean, kategori_clean):
            noise_dropped += 1
            continue

        rating_val = pd.to_numeric(raw.get("rating"), errors="coerce")
        rating = round(float(rating_val), 1) if pd.notna(rating_val) and 0.0 < float(rating_val) <= 5.0 else None
        ulasan_val = pd.to_numeric(raw.get("jumlah_ulasan"), errors="coerce")
        jumlah_ulasan = max(0, int(ulasan_val)) if pd.notna(ulasan_val) else 0

        cleaned_records.append(
            {
                "nama_tempat": nama_clean,
                "kategori_umkm": kategori_clean,
                "wilayah": wilayah,
                "jumlah_ulasan": jumlah_ulasan,
                "rating": rating,
                "latitude": lat,
                "longitude": lng,
            }
        )

    deduped, dups_removed = deduplicate_fuzzy(cleaned_records)
    df_clean = pd.DataFrame(deduped, columns=CSV_COLUMNS)
    if not df_clean.empty:
        df_clean = df_clean.sort_values(
            by=["wilayah", "kategori_umkm", "jumlah_ulasan", "nama_tempat"],
            ascending=[True, True, False, True],
        ).reset_index(drop=True)

    stats = {
        "total_awal": total_input,
        "luar_wilayah_dibuang": outside_dropped,
        "non_umkm_atau_noise_dibuang": noise_dropped,
        "duplikat_dihapus": dups_removed,
        "total_bersih": len(df_clean),
    }
    return df_clean, stats


def export_clean_csv(df: pd.DataFrame, output_csv: Path = DEFAULT_CSV_PATH) -> Path:
    """Menyimpan DataFrame bersih ke CSV dengan presisi koordinat 6 desimal dan rating 1 desimal."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out["jumlah_ulasan"] = out["jumlah_ulasan"].astype(int)
    out["rating"] = out["rating"].apply(lambda v: f"{float(v):.1f}" if pd.notna(v) else "")
    out["latitude"] = out["latitude"].apply(lambda v: f"{float(v):.6f}")
    out["longitude"] = out["longitude"].apply(lambda v: f"{float(v):.6f}")
    out.to_csv(output_csv, index=False, encoding="utf-8-sig")
    return output_csv


HEADER_FILL = PatternFill(start_color="142B63", end_color="142B63", fill_type="solid")
HEADER_FONT = Font(color="FFFFFF", bold=True)
SECTION_FONT = Font(color="142B63", bold=True, size=12)
SUBTLE_FILL = PatternFill(start_color="F3F6FA", end_color="F3F6FA", fill_type="solid")
THIN_BORDER = Border(
    left=Side(style="thin", color="D0D7DE"),
    right=Side(style="thin", color="D0D7DE"),
    top=Side(style="thin", color="D0D7DE"),
    bottom=Side(style="thin", color="D0D7DE"),
)


def _auto_fit_columns(ws: Any, min_widths: Optional[dict[int, int]] = None) -> None:
    """Menyesuaikan lebar setiap kolom worksheet agar teks dan angka tidak terpotong."""
    widths = min_widths or {}
    for col_idx in range(1, ws.max_column + 1):
        max_len = 0
        for row_idx in range(1, ws.max_row + 1):
            val = ws.cell(row=row_idx, column=col_idx).value
            if val is not None:
                max_len = max(max_len, len(str(val)))
        ws.column_dimensions[get_column_letter(col_idx)].width = max(
            widths.get(col_idx, 12), min(max_len + 4, 62)
        )


def _write_summary_table(
    ws: Any,
    start_row: int,
    title: str,
    headers: list[str],
    rows: list[list[Any]],
    col_formats: dict[int, tuple[str, str]],
) -> int:
    """Menulis blok tabel ringkasan dengan judul seksi, header bergaya, dan format angka."""
    title_cell = ws.cell(row=start_row, column=1, value=title)
    title_cell.font = SECTION_FONT
    header_row = start_row + 1

    for col_idx, header_text in enumerate(headers, 1):
        cell = ws.cell(row=header_row, column=col_idx, value=header_text)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.border = THIN_BORDER
        cell.alignment = Alignment(horizontal="center", vertical="center")

    cur_row = header_row + 1
    for idx, row_values in enumerate(rows):
        for col_idx, val in enumerate(row_values, 1):
            cell = ws.cell(row=cur_row, column=col_idx, value=val)
            cell.border = THIN_BORDER
            if idx % 2 == 1:
                cell.fill = SUBTLE_FILL
            horiz, num_fmt = col_formats.get(col_idx, ("left", "General"))
            cell.alignment = Alignment(horizontal=horiz, vertical="center")
            if val is not None and num_fmt != "General":
                cell.number_format = num_fmt
        cur_row += 1

    return cur_row + 1


def _build_top_umkm_sheet(
    ws: Any,
    df_valid: pd.DataFrame,
    top_results: dict[str, pd.DataFrame],
    top_n: int,
) -> None:
    """Mengisi sheet Top_5_UMKM berisi ringkasan wilayah dan Top N untuk Gabungan, Sarijadi, serta Sukarasa."""
    sarijadi_cnt = int((df_valid["wilayah"] == "Sarijadi").sum())
    sukarasa_cnt = int((df_valid["wilayah"] == "Sukarasa").sum())
    total_cnt = len(df_valid)
    unique_cats = int(df_valid["kategori_umkm"].nunique()) if not df_valid.empty else 0

    overview_rows = [
        ["Total UMKM Bersih (Gabungan)", total_cnt, 1.0 if total_cnt else 0.0],
        ["Kelurahan Sarijadi", sarijadi_cnt, (sarijadi_cnt / total_cnt) if total_cnt else 0.0],
        ["Kelurahan Sukarasa", sukarasa_cnt, (sukarasa_cnt / total_cnt) if total_cnt else 0.0],
        ["Jumlah Kategori UMKM Unik", unique_cats, None],
    ]
    next_row = _write_summary_table(
        ws,
        start_row=1,
        title="Ringkasan Dataset UMKM Sarijadi & Sukarasa, Bandung",
        headers=["Metrik", "Jumlah", "Porsi (%)"],
        rows=overview_rows,
        col_formats={1: ("left", "General"), 2: ("right", "#,##0"), 3: ("right", "0.00%")},
    )

    top_headers = ["Peringkat", "Kategori UMKM", "Jumlah UMKM", "Persentase", "Total Ulasan", "Rata-rata Rating"]
    top_formats = {
        1: ("center", "0"),
        2: ("left", "General"),
        3: ("right", "#,##0"),
        4: ("right", "0.00%"),
        5: ("right", "#,##0"),
        6: ("right", "0.00"),
    }

    sections = [
        (f"Top {top_n} Jenis UMKM - Gabungan (Sarijadi + Sukarasa, n={total_cnt})", top_results["Gabungan"]),
        (f"Top {top_n} Jenis UMKM - Wilayah Sarijadi (n={sarijadi_cnt})", top_results["Sarijadi"]),
        (f"Top {top_n} Jenis UMKM - Wilayah Sukarasa (n={sukarasa_cnt})", top_results["Sukarasa"]),
    ]
    for title, df_top in sections:
        table_rows = [
            [
                int(r["peringkat"]),
                str(r["kategori_umkm"]),
                int(r["jumlah_umkm"]),
                float(r["persentase"]) / 100.0,
                int(r["total_ulasan"]),
                float(r["rata_rata_rating"]) if pd.notna(r["rata_rata_rating"]) else None,
            ]
            for _, r in df_top.iterrows()
        ]
        next_row = _write_summary_table(
            ws,
            start_row=next_row,
            title=title,
            headers=top_headers,
            rows=table_rows,
            col_formats=top_formats,
        )

    ws.views.sheetView[0].showGridLines = True
    _auto_fit_columns(ws, min_widths={1: 14, 2: 30, 3: 15, 4: 14, 5: 15, 6: 18})


def _build_all_categories_sheet(ws: Any, df_valid: pd.DataFrame) -> None:
    """Mengisi sheet Rekap_Semua_Kategori dengan seluruh kategori UMKM dan statistiknya."""
    df_all = all_categories_summary(df_valid)
    stats_extra = (
        df_valid.groupby("kategori_umkm", as_index=False)
        .agg(total_ulasan=("jumlah_ulasan", "sum"), rata_rata_rating=("rating", "mean"))
        if not df_valid.empty
        else pd.DataFrame(columns=["kategori_umkm", "total_ulasan", "rata_rata_rating"])
    )
    merged = df_all.merge(stats_extra, on="kategori_umkm", how="left")

    rows = [
        [
            int(r["no"]),
            str(r["kategori_umkm"]),
            int(r["sarijadi"]),
            int(r["sukarasa"]),
            int(r["total"]),
            float(r["persentase"]) / 100.0,
            int(r["total_ulasan"]) if pd.notna(r["total_ulasan"]) else 0,
            round(float(r["rata_rata_rating"]), 2) if pd.notna(r["rata_rata_rating"]) else None,
        ]
        for _, r in merged.iterrows()
    ]
    _write_summary_table(
        ws,
        start_row=1,
        title=f"Rekapitulasi Seluruh Kategori UMKM (n={len(df_valid)})",
        headers=[
            "No",
            "Kategori UMKM",
            "Sarijadi",
            "Sukarasa",
            "Total",
            "Persentase",
            "Total Ulasan",
            "Rata-rata Rating",
        ],
        rows=rows,
        col_formats={
            1: ("center", "0"),
            2: ("left", "General"),
            3: ("right", "#,##0"),
            4: ("right", "#,##0"),
            5: ("right", "#,##0"),
            6: ("right", "0.00%"),
            7: ("right", "#,##0"),
            8: ("right", "0.00"),
        },
    )
    ws.freeze_panes = "A3"
    _auto_fit_columns(ws, min_widths={1: 8, 2: 30, 3: 12, 4: 12, 5: 12, 6: 14, 7: 15, 8: 18})


def export_clean_excel(
    df: pd.DataFrame,
    output_xlsx: Path = DEFAULT_XLSX_PATH,
    top_n: int = 5,
) -> Path:
    """Menyimpan data bersih, ringkasan Top N UMKM, dan rekap kategori ke workbook Excel multi-sheet."""
    output_xlsx.parent.mkdir(parents=True, exist_ok=True)
    df_valid, _ = filter_umkm_data(df, exclude_non_umkm=True)
    top_results = analyze_top_umkm(df_valid, top_n=top_n)

    with pd.ExcelWriter(output_xlsx, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="UMKM_Sarijadi_Sukarasa")
        ws_data = writer.sheets["UMKM_Sarijadi_Sukarasa"]

        for col_idx in range(1, len(CSV_COLUMNS) + 1):
            cell = ws_data.cell(row=1, column=col_idx)
            cell.fill = HEADER_FILL
            cell.font = HEADER_FONT
            cell.alignment = Alignment(horizontal="center", vertical="center")

        ws_data.freeze_panes = "A2"
        ws_data.auto_filter.ref = f"A1:{get_column_letter(len(CSV_COLUMNS))}{len(df) + 1}"

        # Terapkan format angka eksplisit agar koordinat & rating tampil konsisten
        for row_idx in range(2, len(df) + 2):
            ws_data.cell(row=row_idx, column=4).number_format = "#,##0"
            rating_cell = ws_data.cell(row=row_idx, column=5)
            if rating_cell.value is not None:
                rating_cell.number_format = "0.0"
            ws_data.cell(row=row_idx, column=6).number_format = "0.000000"
            ws_data.cell(row=row_idx, column=7).number_format = "0.000000"

        _auto_fit_columns(
            ws_data,
            min_widths={1: 36, 2: 26, 3: 14, 4: 15, 5: 10, 6: 14, 7: 14},
        )

        wb = writer.book
        ws_top = wb.create_sheet(title=f"Top_{top_n}_UMKM")
        _build_top_umkm_sheet(ws_top, df_valid, top_results, top_n=top_n)

        ws_all = wb.create_sheet(title="Rekap_Semua_Kategori")
        _build_all_categories_sheet(ws_all, df_valid)

    return output_xlsx


def main() -> None:
    """Entrypoint CLI untuk membersihkan dan menyeragamkan format CSV & Excel."""
    parser = argparse.ArgumentParser(
        description="Cleaning dan standardisasi format data UMKM Sarijadi & Sukarasa."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_CSV_PATH, help="File CSV input.")
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_CSV_PATH, help="File CSV bersih output.")
    parser.add_argument("--output-xlsx", type=Path, default=DEFAULT_XLSX_PATH, help="File Excel bersih output.")
    args = parser.parse_args()

    df_raw = pd.read_csv(args.input)
    df_clean, stats = clean_umkm_dataframe(df_raw)
    csv_out = export_clean_csv(df_clean, args.output_csv)
    xlsx_out = export_clean_excel(df_clean, args.output_xlsx)

    print("=== DATA CLEANING SELESAI ===")
    print(f"Total awal                  : {stats['total_awal']}")
    print(f"Luar wilayah dibuang        : {stats['luar_wilayah_dibuang']}")
    print(f"Non-UMKM / noise dibuang    : {stats['non_umkm_atau_noise_dibuang']}")
    print(f"Duplikat (termasuk <50m)    : {stats['duplikat_dihapus']}")
    print(f"Total bersih tersimpan      : {stats['total_bersih']}")
    print(f"CSV bersih                  : {csv_out}")
    print(f"Excel bersih (.xlsx)        : {xlsx_out}")


if __name__ == "__main__":
    main()
