"""Konfigurasi target query UMKM, grid spasial, pemetaan kategori besar, dan filter non-UMKM."""

from __future__ import annotations

import re

from src.geo_utils import generate_interior_grid

# Kata kunci UMKM lintas sektor (kuliner, retail/toko, jasa, kos/penginapan, kursus, olahraga, dsb.)
UMKM_KEYWORDS: list[str] = [
    # Kuliner & F&B
    "Warung makan",
    "Warung",
    "Warteg nasi padang",
    "Angkringan pecel lele ayam geprek",
    "Bubur ayam sate lotek",
    "Dimsum seblak cilok batagor",
    "Restoran",
    "Rumah makan",
    "Kafe",
    "Coffee shop",
    "Kedai kopi",
    "Es teh jus minuman",
    "Bakso mie ayam",
    "Soto sate nasi goreng",
    "Martabak seblak jajanan",
    "Toko kue roti bakery",
    "Frozen food",
    "Minuman es boba",
    "Depot air minum isi ulang galon gas",
    "Katering",
    "Kuliner",
    # Retail & Toko
    "Toko kelontong warung sembako",
    "Warung kelontong sembako",
    "Minimarket",
    "Toko",
    "Apotek toko obat",
    "Toko baju pakaian fashion",
    "Toko kosmetik parfum skincare",
    "Toko perabot plastik rumah tangga",
    "Toko mebel furnitur",
    "Toko optik kacamata emas",
    "Toko olahraga sepeda",
    "Toko tanaman bunga bibit",
    "Vape store rokok elektrik",
    "Toko bangunan material",
    "Fotokopi alat tulis",
    "Konter pulsa toko HP",
    "Toko buah sayur",
    "Pet shop",
    # Jasa, Akomodasi & Layanan Lainnya
    "Kos",
    "Indekos",
    "Kontrakan penginapan guest house",
    "Laundry",
    "Cuci sepatu",
    "Barbershop pangkas rambut",
    "Salon kecantikan",
    "Klinik kecantikan pijat refleksi",
    "Bengkel motor mobil",
    "Bengkel las tukang kunci",
    "Cuci motor mobil",
    "Penjahit tailor",
    "Percetakan sablon",
    "Service HP elektronik AC",
    "Service AC elektronik kulkas",
    "Jasa pengiriman ekspedisi",
    "Klinik dokter gigi bidan",
    "Bimbel kursus les privat",
    "Gym fitness olahraga",
    "Rental PS studio musik",
    "Koperasi agen bank BRILink PPOB",
    "Biro jasa notaris konsultan",
    "Usaha",
    "UMKM",
]

TARGET_AREAS: list[dict[str, str]] = [
    {"wilayah": "Sarijadi", "lokasi": "Kelurahan Sarijadi, Bandung"},
    {"wilayah": "Sukarasa", "lokasi": "Kelurahan Sukarasa, Bandung"},
]

# Kueri tambahan pada koridor/sentra/blok di dalam masing-masing kelurahan
SUB_AREA_QUERIES: list[tuple[str, str]] = [
    ("Sarijadi", "Kuliner di Sarimanah Sarijadi, Bandung"),
    ("Sarijadi", "Toko di Sariasih Sarijadi, Bandung"),
    ("Sarijadi", "Warung makan di Pasar Sarijadi, Bandung"),
    ("Sarijadi", "Jasa di Jl. Sarijadi Raya, Bandung"),
    ("Sarijadi", "Warung di Sarimadu Sarijadi, Bandung"),
    ("Sarijadi", "Toko di Sarimanis Sarijadi, Bandung"),
    ("Sarijadi", "Warung di Sarirasa Sarijadi, Bandung"),
    ("Sarijadi", "Toko di Sariwangi Sarijadi, Bandung"),
    ("Sarijadi", "Warung di Cibarunai Sarijadi, Bandung"),
    ("Sarijadi", "Kuliner di Jl. Terusan Perintis Sarijadi, Bandung"),
    ("Sarijadi", "Jasa di Sariasih Sarijadi, Bandung"),
    ("Sarijadi", "Toko di Sarimanah Sarijadi, Bandung"),
    ("Sukarasa", "Kuliner di Setrasari Sukarasa, Bandung"),
    ("Sukarasa", "Toko di Jl. Prof. Dr. Sutami Sukarasa, Bandung"),
    ("Sukarasa", "Warung makan di Gegerkalong Hilir Sukarasa, Bandung"),
    ("Sukarasa", "Jasa di Sukahaji Sukarasa, Bandung"),
    ("Sukarasa", "Warung di KPAD Sukarasa, Bandung"),
    ("Sukarasa", "Toko di Setrasari Sukarasa, Bandung"),
    ("Sukarasa", "Warung di Sukamaju Sukarasa, Bandung"),
    ("Sukarasa", "Toko di Gegerkalong Hilir Sukarasa, Bandung"),
    ("Sukarasa", "Kuliner di Sindang Sirna Sukarasa, Bandung"),
    ("Sukarasa", "Jasa di Terusan Sutami Sukarasa, Bandung"),
    ("Sukarasa", "Toko di Karang Tinggal Sukarasa, Bandung"),
    ("Sukarasa", "Warung di Sukahaji Sukarasa, Bandung"),
]

# Kata kunci umum untuk grid spasial agar melampaui batas ~120 hasil per kueri Google Maps
GRID_SEARCH_TERMS: list[str] = ["warung", "toko", "makanan", "jasa"]

# Kategori fasilitas publik/pemerintahan/keagamaan non-UMKM (disaring hanya saat analisis Top UMKM)
NON_UMKM_CATEGORIES: set[str] = {
    "kantor kelurahan",
    "kantor pemerintah",
    "kantor pemerintahan",
    "kantor hubungan masyarakat",
    "kantor pelayanan pajak",
    "kantor samsat",
    "balai kota",
    "kantor polisi",
    "masjid",
    "mushola",
    "gereja",
    "pura",
    "vihara",
    "panti asuhan",
    "organisasi pelayanan sosial",
    "sekolah",
    "kelompok bermain",
    "pusat pendidikan",
    "taman kanak-kanak",
    "sekolah dasar",
    "sekolah menengah pertama",
    "sekolah menengah atas",
    "universitas",
    "perguruan tinggi",
    "taman",
    "taman kota",
    "halte bus",
    "stasiun",
    "pemakaman",
    "atm",
    "bank",
    "kantor pos",
    "puskesmas",
    "pusat kesehatan masyarakat",
    "pos pelayanan terpadu",
    "posyandu",
    "perumahan",
    "komplek perumahan",
    "gedung apartemen",
}

ACRONYM_TOKENS: set[str] = {"hp", "ac", "it", "umkm", "stnk", "sim", "atm", "tv", "bbq", "atk", "ps", "ppob"}

BROAD_CATEGORIES: set[str] = {
    "Makanan",
    "Minuman",
    "Toko & Retail",
    "Kos & Penginapan",
    "Otomotif & Bengkel",
    "Salon & Barbershop",
    "Fashion & Penjahit",
    "Laundry",
    "Material & Konstruksi",
    "Kesehatan & Apotek",
    "Pendidikan & Kursus",
    "Percetakan & ATK",
    "Pet Shop & Hewan",
    "Olahraga & Hiburan",
    "Foto, Acara & Wisata",
    "Jasa Pengiriman & Logistik",
    "Service & IT",
    "Keuangan & Agen",
    "Keuangan, Legal & Konsultan",
    "Tanaman & Florist",
    "Jasa & Usaha Lainnya",
}

# Pemetaan kategori rinci Google Maps -> kategori besar UMKM
BROAD_CATEGORY_EXACT: dict[str, str] = {
    "kafe": "Minuman",
    "kafe coklat": "Minuman",
    "kedai kopi": "Minuman",
    "kedai teh": "Minuman",
    "kedai jus": "Minuman",
    "kedai minuman": "Minuman",
    "toko teh": "Minuman",
    "distributor minuman": "Minuman",
    "toko minuman bersoda": "Minuman",
    "toko minuman keras": "Minuman",
    "toko makanan": "Makanan",
    "toko kue": "Makanan",
    "toko roti": "Makanan",
    "toko donat": "Makanan",
    "toko es krim": "Makanan",
    "toko peralatan dan bahan kue": "Makanan",
    "toko bahan makanan": "Toko & Retail",
    "toko makanan alami": "Toko & Retail",
    "toko makanan sehat": "Toko & Retail",
    "toko makanan beku": "Toko & Retail",
    "toko produk daging": "Toko & Retail",
    "toko daging": "Toko & Retail",
    "toko daging premium": "Toko & Retail",
    "toko olahan susu": "Toko & Retail",
    "bank pangan": "Toko & Retail",
    "toko bunga": "Tanaman & Florist",
    "pemasok bibit tanaman": "Tanaman & Florist",
    "toko tanaman": "Tanaman & Florist",
    "sarapan gratis": "Kos & Penginapan",
    "parkir gratis": "Kos & Penginapan",
    "hotel semarak dengan restoran & kafe": "Kos & Penginapan",
    "konsultan": "Keuangan, Legal & Konsultan",
    "konsultan akustik": "Keuangan, Legal & Konsultan",
    "kantor pelayanan stnk & sim": "Keuangan, Legal & Konsultan",
    "pusat bisnis": "Keuangan, Legal & Konsultan",
}

BROAD_CATEGORY_RULES: list[tuple[tuple[str, ...], str]] = [
    (("binatu", "laundry", "cucian kering", "cuci kiloan", "semir sepatu", "cuci sepatu"), "Laundry"),
    (("kos ", "indekos", "kost", "kontrakan", "guest house", "hostel", "homestay", "penginapan", "hotel", "vila", "asrama"), "Kos & Penginapan"),
    (("hewan", "akuarium", "burung", "reptil", "ikan tropis", "pet shop", "petshop"), "Pet Shop & Hewan"),
    (("bunga", "florist", "tanaman", "bibit", "kebun"), "Tanaman & Florist"),
    (
        (
            "kedai kopi",
            "kedai teh",
            "kedai jus",
            "kedai minuman",
            "minuman",
            "coffee",
            "espresso",
            "roastery",
            "boba",
            "thai tea",
            "air minum",
            "depot air",
        ),
        "Minuman",
    ),
    (
        (
            "restoran",
            "rumah makan",
            "warung nasi",
            "warung tegal",
            "warung makan",
            "warteg",
            "katering",
            "catering",
            "dapur umum",
            "pujasera",
            "kafetaria",
            "kedai sarapan",
            "kedai hidangan",
            "sushi",
            "jajanan",
            "makanan ringan",
            "pemasok produk makanan",
            "bar & grill",
            "bakso",
            "mie ayam",
            "soto",
            "sate",
            "martabak",
            "seblak",
            "roti",
            "bakery",
            "cake",
            "pastry",
            "angkringan",
        ),
        "Makanan",
    ),
    (("salon", "cukur rambut", "barbershop", "pangkas rambut", "perias", "bulu mata", "pijat", "spa", "refleksi"), "Salon & Barbershop"),
    (
        (
            "bengkel",
            "pencucian mobil",
            "cuci motor",
            "cuci mobil",
            "sepeda motor",
            "suku cadang",
            "toko ban",
            "aki mobil",
            "aksesori mobil",
            "perawatan otomotif",
            "sewa mobil",
            "pom bensin",
            "spbu",
            "tambal ban",
        ),
        "Otomotif & Bengkel",
    ),
    (
        (
            "penjahit",
            "tukang jahit",
            "tailor",
            "bordir",
            "pakaian",
            "butik",
            "busana",
            "sepatu",
            "pengantin wanita",
            "perhiasan",
            "fashion",
            "distro",
        ),
        "Fashion & Penjahit",
    ),
    (
        (
            "bahan bangunan",
            "konstruksi",
            "tukang bangunan",
            "jasa tukang",
            "renovasi",
            "pemotongan kayu",
            "tegel",
            "kaca & cermin",
            "pembangunan perumahan",
            "rumah moduler",
            "teknik sipil",
            "tukang las",
            "bengkel las",
            "interior",
        ),
        "Material & Konstruksi",
    ),
    (
        (
            "fotokopi",
            "fotocopy",
            "sablon",
            "cetak digital",
            "percetakan",
            "printer digital",
            "alat tulis",
            "toko buku",
            "reklame",
            "grafis",
            "biro iklan",
            "penerbit",
        ),
        "Percetakan & ATK",
    ),
    (
        (
            "apotek",
            "farma",
            "dokter",
            "klinik",
            "bidan",
            "herbal",
            "pengobatan alternatif",
            "kesehatan dan kecantikan",
        ),
        "Kesehatan & Apotek",
    ),
    (("kursus", "bimbel", "les privat", "pelatihan", "bimbingan belajar"), "Pendidikan & Kursus"),
    (("kebugaran", "gym", "fitness", "padel", "futsal", "badminton", "kolam renang", "studio musik", "playstation", "rental ps", "warnet", "hiburan"), "Olahraga & Hiburan"),
    (("gadai", "koperasi", "simpan pinjam", "agen bank", "brilink", "ppob", "asuransi", "akuntan", "keuangan"), "Keuangan & Agen"),
    (("legal", "notaris", "konsultan", "perizinan", "pajak", "tax", "accounting"), "Keuangan, Legal & Konsultan"),
    (
        (
            "pengiriman",
            "kurir",
            "logistik",
            "ekspedisi",
            "transportasi",
            "eksportir",
            "gudang",
        ),
        "Jasa Pengiriman & Logistik",
    ),
    (
        (
            "perbaikan ponsel",
            "reparasi elektronik",
            "reparasi peralatan rumah",
            "servis komputer",
            "dukungan komputer",
            "jaringan komputer",
            "situs web",
            "software",
            "penyewaan alat elektronik",
            "kunci duplikat",
            "service",
            "servis ac",
        ),
        "Service & IT",
    ),
    (
        (
            "fotografi",
            "fotografer",
            "rekaman video",
            "perjalanan",
            "wisata",
            "pernikahan",
            "perancang acara",
            "perlengkapan pesta",
        ),
        "Foto, Acara & Wisata",
    ),
    (
        (
            "minimarket",
            "toko",
            "swalayan",
            "toserba",
            "kios",
            "grosir",
            "pasar",
            "paket makanan pokok",
            "pemasok telur",
            "kelontong",
            "sembako",
            "optik",
            "kosmetik",
            "parfum",
            "mebel",
            "furnitur",
        ),
        "Toko & Retail",
    ),
]

CATEGORY_KEYWORDS_MAP: list[tuple[tuple[str, ...], str]] = [
    (("kos ", "kost", "kosan", "indekos", "kontrakan", "boarding house", "guest house", "homestay", "penginapan", "hotel", "hostel", "reddoorz", "bed & breakfast", "residence", "kollektiv"), "Kos & Penginapan"),
    (("kopi", "coffee", "espresso", "roastery", "kafe", "cafe", "bistro", "boba", "jus", "minuman", "es teh", "thai tea", "air minum"), "Minuman"),
    (("laundry", "binatu", "cuci kiloan", "cuci sepatu"), "Laundry"),
    (("bakso", "mie ayam", "mi ayam", "yamien", "soto", "sate", "ayam", "pecel", "nasi", "warteg", "warung makan", "rumah makan", "rm ", "kuliner", "resto", "restoran", "kantin", "martabak", "seblak", "kue", "bakery", "roti", "katering", "catering", "food", "angkringan", "dimsum", "batagor", "cilok", "pisgor", "snack"), "Makanan"),
    (("pet shop", "petshop", "pakan hewan", "akuarium"), "Pet Shop & Hewan"),
    (("bunga", "florist", "tanaman", "bibit"), "Tanaman & Florist"),
    (("barbershop", "pangkas rambut", "cukur", "salon", "kecantikan", "skincare", "spa", "pijat", "refleksi", "massage"), "Salon & Barbershop"),
    (("bengkel", "tambal ban", "oli", "sparepart", "cuci motor", "cuci mobil", "steam", "daihatsu", "honda", "toyota", "yamaha", "suzuki", "powdercoat", "vaporblast"), "Otomotif & Bengkel"),
    (("penjahit", "tailor", "vermak", "jahit", "baju", "pakaian", "butik", "distro", "hijab", "fashion"), "Fashion & Penjahit"),
    (("bangunan", "material", "besi", "cat", "kayu", "konstruksi", "tukang las", "las listrik", "galian", "urugan", "alat berat", "renovasi"), "Material & Konstruksi"),
    (("fotokopi", "fotocopy", "atk", "alat tulis", "percetakan", "sablon", "printing", "buku", "press", "laser cutting", "signage", "advertiser"), "Percetakan & ATK"),
    (("apotek", "farma", "obat", "herbal", "klinik", "dokter", "gigi", "bidan", "senior"), "Kesehatan & Apotek"),
    (("kursus", "bimbel", "les privat", "les private", "lpk"), "Pendidikan & Kursus"),
    (("gym", "fitness", "futsal", "badminton", "rental ps", "studio musik", "music studio", "pilates", "dance", "sanggar"), "Olahraga & Hiburan"),
    (("koperasi", "brilink", "ppob", "gadai"), "Keuangan & Agen"),
    (("legal", "perizinan", "tax", "accounting", "kja ", "birojasa", "biro jasa", "dana perdana", "yongky & rekan"), "Keuangan, Legal & Konsultan"),
    (("ekspedisi", "kurir", "pengiriman", "jne", "j&t", "sicepat", "anteraja", "cargo"), "Jasa Pengiriman & Logistik"),
    (("service", "servis", "perbaikan", "komputer", "computer", "laptop", "printer", "software", "toko online", "reparasi", "kunci"), "Service & IT"),
    (("foto", "photo", "fotografi", "wisata", "travel", "acara", "wedding", "sound system"), "Foto, Acara & Wisata"),
    (("kelontong", "sembako", "warung", "minimarket", "indomaret", "alfamart", "mart", "swalayan", "pulsa", "konter", "hp", "buah", "sayur", "toko", "store", "shop", "optik", "parfum", "kosmetik", "mebel", "furnitur", "vape", "vapor", "usaha dagang"), "Toko & Retail"),
]


def build_target_queries(include_grid: bool = True) -> list[tuple[str, str]]:
    """Menghasilkan daftar kueri pencarian (wilayah_target, query_atau_grid) tanpa duplikat."""
    queries: list[tuple[str, str]] = []
    seen: set[str] = set()

    for area in TARGET_AREAS:
        wilayah = area["wilayah"]
        lokasi = area["lokasi"]
        for keyword in UMKM_KEYWORDS:
            q = f"{keyword} di {lokasi}"
            if q.lower() not in seen:
                seen.add(q.lower())
                queries.append((wilayah, q))

    for wilayah, q in SUB_AREA_QUERIES:
        if q.lower() not in seen:
            seen.add(q.lower())
            queries.append((wilayah, q))

    if include_grid:
        for wilayah in ("Sarijadi", "Sukarasa"):
            for lat, lng in generate_interior_grid(wilayah, rows=4, cols=3):
                for term in GRID_SEARCH_TERMS:
                    q = f"{term} @{lat:.5f},{lng:.5f},17z"
                    if q.lower() not in seen:
                        seen.add(q.lower())
                        queries.append((wilayah, q))

    return queries


def normalize_category_label(raw_category: str) -> str:
    """Menstandarkan kapitalisasi dan spasi label kategori UMKM dari Google Maps."""
    cleaned = " ".join(raw_category.strip().split())
    if not cleaned:
        return ""

    words = []
    for token in cleaned.split(" "):
        low = token.lower()
        if low in ACRONYM_TOKENS:
            words.append(low.upper())
        elif low in {"dan", "di", "ke", "dari"} and words:
            words.append(low)
        else:
            words.append(token[:1].upper() + token[1:].lower())
    return " ".join(words)


def guess_umkm_category(nama_tempat: str, query: str = "") -> str:
    """Fallback kategori besar UMKM dari nama tempat atau kata kunci pencarian."""
    for source in (nama_tempat or "", query or ""):
        low = f" {source.lower()} "
        for keywords, label in CATEGORY_KEYWORDS_MAP:
            if any(kw in low for kw in keywords):
                return label
    return "Jasa & Usaha Lainnya"


def broaden_umkm_category(raw_category: str, nama_tempat: str = "", query: str = "") -> str:
    """Mengelompokkan kategori rinci Google Maps menjadi kategori besar UMKM."""
    cleaned = " ".join((raw_category or "").strip().split())
    if not cleaned:
        return guess_umkm_category(nama_tempat, query)

    low = cleaned.lower()

    # Reklasifikasi kategori fasilitas/generik bila nama tempat jelas menunjukkan sektor UMKM
    if low in {
        "jasa & usaha lainnya",
        "lapangan padel",
        "jasa pembersihan",
        "kantor perusahaan",
        "perumahan",
        "bantuan rumah",
        "gedung apartemen",
        "pusat pendidikan",
    } and nama_tempat:
        guessed = guess_umkm_category(nama_tempat, query)
        if guessed != "Jasa & Usaha Lainnya":
            return guessed

    if cleaned in BROAD_CATEGORIES:
        return cleaned

    if low in NON_UMKM_CATEGORIES:
        return normalize_category_label(cleaned)

    if low in BROAD_CATEGORY_EXACT:
        return BROAD_CATEGORY_EXACT[low]

    padded_low = f" {low} "
    for keywords, broad_label in BROAD_CATEGORY_RULES:
        if any(kw in padded_low for kw in keywords):
            return broad_label

    return "Jasa & Usaha Lainnya"


NON_UMKM_NAME_EXACT: set[str] = {
    "sarijadi",
    "sukarasa",
    "perumahan sarijadi",
    "perumahan setramurni",
    "komplek surya setra",
    "pemakaman umum cibarunai",
    "yayasan senyum indonesia",
    "stiepar yapari bandung",
    "ruang serba guna rt 05",
}

ADDRESS_ONLY_PATTERN = re.compile(
    r"^(?:sarijadi\s+blok\s+\d+|jl\.?\s+|jalan\s+|gg\.?\s+|bu\s+heni\s+no\s+\d+\s+rt\d+)",
    re.IGNORECASE,
)


def is_noise_or_non_umkm(nama_tempat: str, kategori_umkm: str) -> bool:
    """Menentukan apakah entri termasuk fasilitas non-UMKM atau pin alamat/perumahan non-usaha."""
    kat_low = (kategori_umkm or "").strip().lower()
    name_low = (nama_tempat or "").strip().lower()
    if not name_low:
        return True
    if kat_low in NON_UMKM_CATEGORIES:
        return True
    if name_low in NON_UMKM_NAME_EXACT:
        return True
    if ADDRESS_ONLY_PATTERN.match(name_low):
        return True
    non_umkm_prefixes = (
        "kantor kelurahan", "kantor rw ", "kantor rt ", "masjid ", "mushola ",
        "musholla ", "gereja ", "pos polisi", "polsek ", "sdn ", "smpn ", "sman ", "smkn ",
    )
    return any(name_low.startswith(p) for p in non_umkm_prefixes)
