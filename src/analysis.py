"""Skrip & fungsi pasca-scraping untuk filtering, pengelompokan, dan Top 5 UMKM."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import pandas as pd

from src.umkm_config import broaden_umkm_category, is_noise_or_non_umkm

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CSV_PATH = BASE_DIR / "data" / "legacy" / "umkm_sarijadi_sukarasa.csv"


def load_umkm_data(csv_path: str | Path = DEFAULT_CSV_PATH) -> pd.DataFrame:
    """Memuat data UMKM hasil scraping dari file CSV dan menormalkan tipe kolom."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"File CSV tidak ditemukan: {path}")

    df = pd.read_csv(path)
    expected_cols = [
        "nama_tempat",
        "kategori_umkm",
        "wilayah",
        "jumlah_ulasan",
        "rating",
        "latitude",
        "longitude",
    ]
    for col in expected_cols:
        if col not in df.columns:
            df[col] = None

    df = df[expected_cols].copy()
    df["nama_tempat"] = df["nama_tempat"].fillna("").astype(str).str.strip()
    df["kategori_umkm"] = df["kategori_umkm"].fillna("UMKM Lainnya").astype(str).str.strip()
    df.loc[df["kategori_umkm"] == "", "kategori_umkm"] = "UMKM Lainnya"
    df["wilayah"] = df["wilayah"].fillna("").astype(str).str.strip()
    df["jumlah_ulasan"] = pd.to_numeric(df["jumlah_ulasan"], errors="coerce").fillna(0).astype(int)
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    return df


def filter_umkm_data(
    df: pd.DataFrame,
    *,
    wilayah: Optional[str] = None,
    exclude_non_umkm: bool = True,
    min_reviews: int = 0,
    min_rating: Optional[float] = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Menyaring data UMKM pasca-scraping berdasarkan wilayah, status non-UMKM, ulasan, dan rating."""
    total_awal = len(df)
    filtered = df[df["wilayah"].isin(["Sarijadi", "Sukarasa"])].copy()
    outside_dropped = total_awal - len(filtered)

    non_umkm_dropped = 0
    if exclude_non_umkm and not filtered.empty:
        # Reklasifikasi dulu agar kos/bimbel dengan label generik (Gedung Apartemen/Pusat Pendidikan) tetap masuk UMKM
        filtered["kategori_umkm"] = filtered.apply(
            lambda row: broaden_umkm_category(str(row["kategori_umkm"]), str(row["nama_tempat"])),
            axis=1,
        )
        mask_non_umkm = filtered.apply(
            lambda row: is_noise_or_non_umkm(str(row["nama_tempat"]), str(row["kategori_umkm"])),
            axis=1,
        )
        non_umkm_dropped = int(mask_non_umkm.sum())
        filtered = filtered[~mask_non_umkm].copy()
    elif not filtered.empty:
        filtered["kategori_umkm"] = filtered.apply(
            lambda row: broaden_umkm_category(str(row["kategori_umkm"]), str(row["nama_tempat"])),
            axis=1,
        )

    if wilayah:
        filtered = filtered[filtered["wilayah"].str.lower() == wilayah.strip().lower()].copy()

    if min_reviews > 0:
        filtered = filtered[filtered["jumlah_ulasan"] >= min_reviews].copy()

    if min_rating is not None:
        filtered = filtered[filtered["rating"].notna() & (filtered["rating"] >= min_rating)].copy()

    stats = {
        "total_awal": total_awal,
        "luar_wilayah_dibuang": outside_dropped,
        "non_umkm_disaring": non_umkm_dropped,
        "total_setelah_filter": len(filtered),
    }
    return filtered.reset_index(drop=True), stats


def top_categories(df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """Mengelompokkan data berdasarkan kategori_umkm, mengurutkan, dan mengambil Top N."""
    columns = ["peringkat", "kategori_umkm", "jumlah_umkm", "persentase", "total_ulasan", "rata_rata_rating"]
    if df.empty:
        return pd.DataFrame(columns=columns)

    total_rows = len(df)
    grouped = (
        df.groupby("kategori_umkm", as_index=False)
        .agg(
            jumlah_umkm=("nama_tempat", "count"),
            total_ulasan=("jumlah_ulasan", "sum"),
            rata_rata_rating=("rating", "mean"),
        )
        .sort_values(
            by=["jumlah_umkm", "total_ulasan", "kategori_umkm"],
            ascending=[False, False, True],
        )
        .head(top_n)
        .reset_index(drop=True)
    )
    grouped["persentase"] = (grouped["jumlah_umkm"] / total_rows * 100).round(2)
    grouped["rata_rata_rating"] = grouped["rata_rata_rating"].round(2)
    grouped.insert(0, "peringkat", range(1, len(grouped) + 1))
    return grouped[columns]


def analyze_top_umkm(df: pd.DataFrame, top_n: int = 5) -> dict[str, pd.DataFrame]:
    """Menghasilkan Top N jenis UMKM untuk Sarijadi, Sukarasa, dan gabungan keduanya."""
    sarijadi_df = df[df["wilayah"] == "Sarijadi"]
    sukarasa_df = df[df["wilayah"] == "Sukarasa"]
    return {
        "Sarijadi": top_categories(sarijadi_df, top_n=top_n),
        "Sukarasa": top_categories(sukarasa_df, top_n=top_n),
        "Gabungan": top_categories(df, top_n=top_n),
    }


def all_categories_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Menampilkan ringkasan lengkap seluruh kategori di awal sebelum pemeringkatan Top N."""
    columns = ["no", "kategori_umkm", "sarijadi", "sukarasa", "total", "persentase"]
    if df.empty:
        return pd.DataFrame(columns=columns)

    total_rows = len(df)
    pivot = (
        df.assign(
            sarijadi=(df["wilayah"] == "Sarijadi").astype(int),
            sukarasa=(df["wilayah"] == "Sukarasa").astype(int),
        )
        .groupby("kategori_umkm", as_index=False)
        .agg(
            sarijadi=("sarijadi", "sum"),
            sukarasa=("sukarasa", "sum"),
            total=("nama_tempat", "count"),
        )
        .sort_values(by=["total", "kategori_umkm"], ascending=[False, True])
        .reset_index(drop=True)
    )
    pivot["persentase"] = (pivot["total"] / total_rows * 100).round(2)
    pivot.insert(0, "no", range(1, len(pivot) + 1))
    return pivot[columns]


def _render_all_categories_table(df_all: pd.DataFrame) -> str:
    """Merender tabel lengkap seluruh kategori yang ditemukan."""
    if df_all.empty:
        return "_Tidak ada data._"

    headers = ["No", "Kategori", "Sarijadi", "Sukarasa", "Total", "Persentase (%)"]
    rows = [
        f"| {int(r['no'])} | {r['kategori_umkm']} | {int(r['sarijadi'])} | "
        f"{int(r['sukarasa'])} | {int(r['total'])} | {r['persentase']:.2f}% |"
        for _, r in df_all.iterrows()
    ]
    return "\n".join(["| " + " | ".join(headers) + " |", "|---:|---|---:|---:|---:|---:|", *rows])


def _render_table(df_table: pd.DataFrame) -> str:
    """Merender DataFrame ringkasan sebagai tabel Markdown/teks yang rapi."""
    if df_table.empty:
        return "_Tidak ada data._"

    headers = ["Peringkat", "Kategori UMKM", "Jumlah", "Persentase (%)", "Total Ulasan", "Rata-rata Rating"]
    rows = []
    for _, row in df_table.iterrows():
        rating_str = f"{row['rata_rata_rating']:.2f}" if pd.notna(row["rata_rata_rating"]) else "-"
        rows.append(
            f"| {int(row['peringkat'])} | {row['kategori_umkm']} | {int(row['jumlah_umkm'])} | "
            f"{row['persentase']:.2f}% | {int(row['total_ulasan'])} | {rating_str} |"
        )

    header_line = "| " + " | ".join(headers) + " |"
    sep_line = "|---:|---|---:|---:|---:|---:|"
    return "\n".join([header_line, sep_line, *rows])


def format_analysis_report(
    df_filtered: pd.DataFrame,
    results: dict[str, pd.DataFrame],
    filter_stats: dict[str, int],
    top_n: int = 5,
    df_all_raw: Optional[pd.DataFrame] = None,
) -> str:
    """Menyusun laporan lengkap: seluruh kategori di awal, lalu Top N jenis UMKM per wilayah & gabungan."""
    sarijadi_total = int((df_filtered["wilayah"] == "Sarijadi").sum())
    sukarasa_total = int((df_filtered["wilayah"] == "Sukarasa").sum())
    unique_cats = int(df_filtered["kategori_umkm"].nunique()) if not df_filtered.empty else 0

    lines = [
        f"=== ANALISIS DATA & TOP {top_n} JENIS UMKM SARIJADI & SUKARASA, BANDUNG ===",
        f"Total baris mentah CSV        : {filter_stats['total_awal']}",
        f"Non-UMKM disaring (utk Top {top_n}): {filter_stats['non_umkm_disaring']}",
        f"Total UMKM valid pasca-filter : {filter_stats['total_setelah_filter']} "
        f"(Sarijadi: {sarijadi_total}, Sukarasa: {sukarasa_total})",
        f"Jumlah kategori UMKM unik     : {unique_cats}",
    ]

    if df_all_raw is not None and not df_all_raw.empty:
        lines.extend([
            "",
            f"--- Rekapitulasi Seluruh Kategori Awal (n={len(df_all_raw)}) ---",
            _render_all_categories_table(all_categories_summary(df_all_raw)),
        ])

    lines.extend([
        "",
        f"--- Top {top_n} Jenis UMKM: Wilayah Sarijadi (n={sarijadi_total}) ---",
        _render_table(results["Sarijadi"]),
        "",
        f"--- Top {top_n} Jenis UMKM: Wilayah Sukarasa (n={sukarasa_total}) ---",
        _render_table(results["Sukarasa"]),
        "",
        f"--- Top {top_n} Jenis UMKM: Gabungan Sarijadi + Sukarasa (n={len(df_filtered)}) ---",
        _render_table(results["Gabungan"]),
    ])
    return "\n".join(lines)


def main() -> None:
    """Entrypoint CLI untuk menjalankan analisis pasca-scraping."""
    parser = argparse.ArgumentParser(
        description="Analisis dan filtering pasca-scraping Top 5 jenis UMKM Sarijadi & Sukarasa."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_CSV_PATH,
        help="Path ke file CSV hasil scraping.",
    )
    parser.add_argument("--top", type=int, default=5, help="Jumlah kategori teratas (default: 5).")
    parser.add_argument(
        "--min-reviews",
        type=int,
        default=0,
        help="Filter minimum jumlah ulasan (default: 0).",
    )
    parser.add_argument(
        "--min-rating",
        type=float,
        default=None,
        help="Filter minimum rating tempat (opsional).",
    )
    parser.add_argument(
        "--include-non-umkm",
        action="store_true",
        help="Sertakan kategori non-UMKM (masjid, sekolah, kantor pemerintah, dll).",
    )
    parser.add_argument(
        "--save-report",
        type=Path,
        default=None,
        help="Simpan laporan ringkasan ke file Markdown (opsional).",
    )
    args = parser.parse_args()

    df_raw = load_umkm_data(args.input)
    df_all_broad, _ = filter_umkm_data(
        df_raw,
        exclude_non_umkm=False,
        min_reviews=args.min_reviews,
        min_rating=args.min_rating,
    )
    df_filtered, filter_stats = filter_umkm_data(
        df_raw,
        exclude_non_umkm=not args.include_non_umkm,
        min_reviews=args.min_reviews,
        min_rating=args.min_rating,
    )
    results = analyze_top_umkm(df_filtered, top_n=args.top)
    report = format_analysis_report(
        df_filtered,
        results,
        filter_stats,
        top_n=args.top,
        df_all_raw=df_all_broad,
    )
    print(report)

    if args.save_report is not None:
        args.save_report.parent.mkdir(parents=True, exist_ok=True)
        args.save_report.write_text(report + "\n", encoding="utf-8")
        print(f"\nLaporan disimpan ke: {args.save_report}")


if __name__ == "__main__":
    main()
