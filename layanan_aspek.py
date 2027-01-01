"""Kamus penelitian versi 1. Aturan hanya membaca teks dan tidak memakai bintang."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class Aspek:
    nama: str
    sebut: str
    masalah: str
    pujian: str
    aksi: str
    ukur: str


# Pujian yang dinegasikan dapat menandai masalah. Penyangkalan masalah
# hanya menandai penyebutan karena belum tentu mengandung pujian.
KAMUS = {
    "produk": Aspek(
        "Kualitas produk",
        r"produk|kualitas produk|kualitas|menu|makanan|minuman|porsi|rasa|masakan|cita rasa|hidangan"
        r"|barang|bahan|jahitan|ukuran|original|permak|obras|kancing|resleting|servis|perbaikan|pengerjaan|garansi",
        r"basi|hambar|keasinan|kemanisan|gosong|kurang matang|terlalu asin|porsi (?:terlalu )?kecil"
        r"|cacat|rusak|sobek|luntur|susut|kurang rapi|tidak awet|tidak original|hasil (?:jelek|buruk|kurang)",
        r"enak|lezat|nikmat|gurih|sedap|delicious|tasty|rasa (?:mantap|pas)|porsi (?:besar|banyak)"
        r"|bagus|awet|hasil rapi|hasil bagus|kualitas (?:bagus|baik|mantap|oke)|pengerjaan rapi|original",
        "Bandingkan mutu produk/jasa, bahan, atau hasil pengerjaan antargiliran dengan standar baku.",
        "Persentase sampel produk atau hasil jasa yang sesuai spesifikasi."),
    "waktu": Aspek(
        "Waktu tunggu",
        r"antr[ie]|antrean|antrian|nunggu|menunggu|tunggu|waktu tunggu|kecepatan|tidak lama|pengiriman|kurir",
        r"lemot|lambat|lelet|kelamaan|terlalu lama|tertahan|slow response|lama (?:sekali|banget|nunggu|menunggu|datang|disajikan|dikirim|sampai|selesai)"
        r"|(?:nunggu|menunggu|tunggu|antre|antri|antrean|antrian|dilayani|pelayanan|proses|pesanan|penyajian|pengiriman|pengerjaan|balas)"
        r" (?:sangat |terlalu |cukup |agak )?(?:lama|panjang)|berjam jam"
        r"|(?:pelayanan|layanan|proses|pesanan|penyajian|pengiriman|pengerjaan|admin) (?:kurang|tidak) (?:terlalu )?cepat"
        r"|(?:pesanan |makanan |minuman |paket )?datang (?:sangat )?lama|lama (?:dilayani|sampai)",
        r"(?:pelayanan|layanan|pesanan|penyajian|proses|dilayani|respons|respon|pengiriman|pengerjaan|balas) (?:sangat )?cepat"
        r"|cepat (?:dilayani|tanggap|sampai|selesai)|gercep|sat set|langsung dilayani|fast response",
        "Catat waktu kedatangan dan awal layanan pada jam sibuk.",
        "Median menit dari kedatangan hingga awal layanan."),
    "staf": Aspek(
        "Keramahan staf",
        r"keramahan|staf|karyawan|pegawai|kasir|pramusaji|pelayan|sikap|attitude|senyum|komunikasi"
        r"|teknisi|montir|kapster|admin|chat",
        r"jutek|judes|ketus|kasar|cuek|arogan|galak|membentak|sinis|sombong",
        r"ramah|sopan|santun|friendly|murah senyum|sabar melayani|komunikatif",
        "Tinjau cara petugas menyapa dan menjelaskan pilihan layanan.",
        "Persentase interaksi dengan sapaan dan penjelasan yang jelas."),
    "nyaman": Aspek(
        "Kenyamanan tempat",
        r"kenyamanan|suasana|ruang tunggu|tempat duduk|kursi|ruangan|ambience|fasilitas|ac|ramai",
        r"pengap|sumpek|gerah|bising|berisik|sempit|(?:tempat|ruangan|ruang tunggu) (?:sangat )?panas",
        r"nyaman|cozy|sejuk|adem|asri|betah|luas|teduh",
        "Periksa kapasitas tempat duduk dan ventilasi saat ramai.",
        "Proporsi pengunjung yang memperoleh tempat duduk."),
    "bersih": Aspek(
        "Kebersihan",
        r"kebersihan|toilet|kamar mandi|wastafel|sampah|sanitasi|cuci|setrika|noda",
        r"kotor|jorok|bau pesing|bau busuk|berdebu|lengket|lalat|kecoa|kusam|berbau|bernoda",
        r"bersih|higienis|hygienis|clean|terawat|kinclong|wangi",
        "Periksa area yang disebut pengulas dan jadwal pembersihan.",
        "Persentase inspeksi area yang memenuhi daftar periksa."),
    "harga": Aspek(
        "Kewajaran harga",
        r"harga|tarif|biaya|harga jual|bayar|diskon|promo|price|ongkir|qris|transfer|kembalian|cashless|tunai",
        r"mahal|kemahalan|overpriced|mencekik|biaya tersembunyi|harga selangit|harga tidak sesuai",
        r"murah|terjangkau|worth it|sepadan|ekonomis|ramah (?:di )?kantong|harga (?:wajar|sesuai|bersahabat)",
        "Cocokkan daftar harga dan biaya tambahan dengan struk.",
        "Persentase tagihan yang sesuai harga tertera."),
    "andal": Aspek(
        "Keandalan layanan",
        r"ketepatan|konsistensi|jadwal|janji|akurasi|ketelitian|ketersediaan|stok|packing|kemasan|paket",
        r"salah (?:pesanan|order|kirim|hitung|kasih|catat|jadwal)|(?:pesanan|order|tagihan) (?:salah|tertukar|kurang)"
        r"|ingkar janji|terlambat|sering berubah|stok kosong|tidak sesuai (?:pesanan|janji|jadwal)"
        r"|bocor|penyok|kemasan rusak|packing (?:kurang|tidak) (?:rapi|aman)",
        r"tepat waktu|akurat|konsisten|teliti|sesuai (?:pesanan|permintaan|janji|jadwal)|packing (?:rapi|aman)|kemasan (?:rapi|aman)",
        "Uji konfirmasi ulang pesanan dan jadwal sebelum penyerahan.",
        "Persentase transaksi selesai tanpa koreksi pesanan."),
    "akses": Aspek(
        "Aksesibilitas",
        r"akses|aksesibilitas|lokasi|parkir|parkiran|kursi roda|difabel|disabilitas|pintu masuk|jalan masuk",
        r"(?:sulit|susah|susah sekali) (?:parkir|dicari|dijangkau|diakses|ditemukan|masuk)"
        r"|(?:parkir|parkiran|akses|jalan masuk) (?:sangat |agak |cukup )?(?:sulit|susah|sempit|terbatas|penuh)"
        r"|tidak ada (?:lahan |tempat )?parkir",
        r"(?:mudah|gampang) (?:parkir|dijangkau|diakses|dicari|ditemukan)"
        r"|(?:parkir|parkiran|akses) (?:sangat |cukup )?(?:luas|mudah)|(?:lokasi|tempat) strategis|ramah difabel",
        "Periksa rute masuk, penunjuk arah dan akses kursi roda.",
        "Persentase rute yang dapat dilalui tanpa hambatan."),
    "keluhan": Aspek(
        "Penanganan keluhan",
        r"komplain|komplen|keluhan|pengaduan|mengeluh|refund|pengembalian dana|ganti rugi|complaint|protes",
        r"diabaikan|dikacangin|tidak (?:ada )?(?:respons|respon|solusi|tanggapan|balasan|tindak lanjut)"
        r"|tidak (?:pernah )?(?:ditanggapi|direspons|direspon|dibalas|ditindaklanjuti|ditangani)"
        r"|(?:keluhan|komplain|pengaduan) (?:diabaikan|ditolak)",
        r"(?:keluhan|komplain|pengaduan) (?:langsung |cepat )?(?:ditanggapi|ditangani|diselesaikan)"
        r"|solusi diberikan|diberi solusi|masalah (?:selesai|teratasi)",
        "Telusuri laporan masuk hingga pelanggan menerima tanggapan.",
        "Median jam hingga jawaban pertama pada pengaduan tercatat."),
    "umum": Aspek(
        "Kepuasan keseluruhan",
        r"kepuasan|pengalaman|kesan|ekspektasi|harapan",
        r"kecewa|mengecewakan|menyesal|kapok|buruk sekali|sangat buruk|parah banget|terburuk",
        r"puas|memuaskan|recommended|rekomendasi|terbaik|luar biasa|sangat baik|mantap|akan kembali",
        "Tanyakan alasan penilaian melalui survei setelah transaksi.",
        "Proporsi responden yang menyatakan puas dalam survei."),
}

# Tautan dan tujuan adaptasi untuk kasus ini (acuan adaptasi aspek layanan, bukan klaim sertifikasi resmi).
ACUAN = [
    {"nama": nama, "tujuan": tujuan, "url": f"https://www.iso.org/standard/{nomor}.html"}
    for nama, nomor, tujuan in [
        ("ISO 20488:2018", 68193, "Telusuri asal dan penyaringan ulasan. Moderasi platform belum dapat diverifikasi."),
        ("ISO/IEC Guide 76:2020", 73717, "Susun sepuluh aspek lokal dari kebutuhan konsumen dan catat yang tidak terdeteksi."),
        ("ISO 9001:2015", 62085, "Payung manajemen mutu lintas lini UMKM termasuk produk, jasa, servis, dan perbaikan."),
        ("ISO 10001:2018", 71579, "Janji dan kode etik layanan pelanggan sebagai pelengkap pemantauan kepuasan."),
        ("ISO 10002:2018", 71580, "Pilih indikasi keluhan untuk ditelaah bersama catatan tindak lanjut."),
        ("ISO 10003:2018", 71581, "Acuan penyelesaian sengketa, retur, atau ganti rugi di luar penanganan internal."),
        ("ISO 10004:2018", 71582, "Bandingkan distribusi bintang dan prediksi sentimen sebagai petunjuk persepsi."),
        ("ISO 23592:2021", 76358, "Kenali ungkapan apresiasi untuk menelusuri praktik layanan yang dihargai."),
        ("ISO/TS 23686:2022", 76657, "Nyatakan pembilang, penyebut dan cakupan setiap indikator penelitian."),
        ("ISO/TS 24082:2021", 77762, "Rancang uji perbaikan beserta ukuran operasional yang perlu dikumpulkan."),
        ("ISO 45001:2018", 63787, "Acuan keselamatan dan higienitas area kerja lintas lini usaha (jasa, toko, bengkel, kuliner)."),
        ("ISO 21542:2021", 71860, "Acuan aksesibilitas dan kenyamanan fasilitas fisik (parkir, akses masuk, ruang tunggu)."),
        ("ISO 3758:2023", 83482, "Acuan simbol perawatan tekstil untuk lini laundry, jasa jahit, dan permak pakaian."),
        ("ISO 2859-1:1999", 1141, "Acuan inspeksi mutu barang fisik (relevan untuk keluhan cacat atau tidak sesuai spesifikasi)."),
        ("ISO 18602:2013", 55870, "Acuan fungsi dan keutuhan kemasan hingga diterima pelanggan."),
        ("ISO 28000:2022", 79999, "Acuan keamanan dan keandalan rantai pasok serta pengiriman."),
        ("ISO/IEC 20000-1:2018", 70636, "Acuan mutu layanan digital/TI (admin, chat, pemesanan online)."),
        ("ISO/IEC 27701:2019", 71670, "Acuan privasi data pelanggan dan penyamaran informasi pribadi pada ulasan."),
        ("ISO 22000:2018", 65464, "Acuan keamanan pangan dan higienitas untuk lini kuliner/F&B."),
        ("ISO/IEC 25059:2023", 80655, "Acuan kualitas sistem berbasis AI (evaluasi IndoBERT/BERTopic, kalibrasi, needs_review)."),
    ]
]

ALIAS = {
    **dict.fromkeys("gak ga engga enggak nga ngak nggak ngga gk tdk ndak tak".split(), "tidak"),
    "gapernah": "tidak pernah", "gakpernah": "tidak pernah",
    "gaklama": "tidak lama", "gaada": "tidak ada", "gaenak": "tidak enak",
    "tdkada": "tidak ada", "gakada": "tidak ada", "gakramah": "tidak ramah",
    "bgt": "banget", "bgtt": "banget", "bngt": "banget", "bgtu": "begitu",
    "staff": "staf", "cepet": "cepat", "pelayananya": "pelayanan",
    "pelayanane": "pelayanan", "pelayananannya": "pelayanan", "service": "pelayanan",
    "enakk": "enak", "ramahh": "ramah", "nyamann": "nyaman",
    "recomended": "recommended", "gkada": "tidak ada",
}
POLA = {k: tuple(re.compile(rf"\b(?:{p})\b") for p in (a.sebut, a.masalah, a.pujian))
        for k, a in KAMUS.items()}
SANGKAL = re.compile(r"\b(?:tidak|kurang|belum|bukan|jangan|tanpa|never|not)"
                    r"(?: (?:terlalu|begitu|cukup|sangat|pernah|terasa|ada|juga|lagi|sama sekali|perlu|harus|usah|sampai)){0,2} $")
PEMISAH = re.compile(r"[^\w\s]+|\b(?:tetapi|tapi|namun|cuma|sedangkan|meski|tp|tpi|but)\b")


def normalisasi(teks: str) -> str:
    """Pertahankan batas klausa agar negasi tidak menyeberang tanda baca."""
    t = unicodedata.normalize("NFKC", teks).casefold()
    t = re.sub(r"\bberjam[-–]jam\b", "berjam jam", t)
    t = re.sub(r"([a-z])\1{2,}", r"\1", t)
    def token(s):
        if len(s) >= 6 and s.endswith("nya") and s not in {"hanya", "punya", "ternyata", "sebenarnya"}:
            s = s[:-3]
        return ALIAS.get(s, s)
    return " | ".join(" ".join(token(s) for s in klausa.split()) for klausa in PEMISAH.split(t))


def deteksi(teks: str) -> dict[str, tuple[bool, bool]]:
    """Hanya aspek yang terdeteksi, dengan pasangan (sinyal masalah, apresiasi)."""
    t = normalisasi(teks)
    hasil = {}
    for kode, (sebut, masalah, pujian) in POLA.items():
        kalimat = t
        if kode == "staf":
            kalimat = re.sub(r"\bramah (?:di kantong|kantong|difabel|anak|lingkungan)\b", "|", t)
            kalimat = re.sub(r"\btidak ada (?:staf|pegawai|pelayan|karyawan) yang (ramah|sopan)\b",
                             r"tidak \1", kalimat)
        elif kode == "waktu":
            kalimat = t.replace("ruang tunggu", "|")
        elif kode == "harga":
            kalimat = t.replace("murah senyum", "|")
        elif kode == "produk":
            kalimat = re.sub(r"\benak (?:buat|untuk) (?:nongkrong|kerja|belajar)\b", "|", t)
        elif kode == "nyaman":
            kalimat = re.sub(r"\b(?:parkir|parkiran|akses|jalan masuk) (?:sangat |cukup |agak )?(?:sempit|luas)\b", "|", t)
        tanda = baik = False
        ada = bool(sebut.search(kalimat))
        for m in masalah.finditer(kalimat):
            ada = True
            if not SANGKAL.search(kalimat[:m.start()]):
                tanda = True
        for m in pujian.finditer(kalimat):
            ada = True
            if SANGKAL.search(kalimat[:m.start()]):
                tanda = True
            else:
                baik = True
        if ada:
            hasil[kode] = (tanda, baik)
    return hasil
