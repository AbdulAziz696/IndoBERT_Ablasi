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
        r"produk|kualitas produk|menu|makanan|minuman|porsi|rasa|masakan|cita rasa|hidangan",
        r"basi|hambar|keasinan|kemanisan|gosong|kurang matang|terlalu asin|porsi (?:terlalu )?kecil",
        r"enak|lezat|nikmat|gurih|sedap|delicious|tasty|rasa (?:mantap|pas)|porsi (?:besar|banyak)",
        "Bandingkan rasa dan porsi antargiliran dengan resep baku.",
        "Persentase sampel produk yang sesuai spesifikasi."),
    "waktu": Aspek(
        "Waktu tunggu",
        r"antr[ie]|antrean|antrian|nunggu|menunggu|tunggu|waktu tunggu|kecepatan|tidak lama",
        r"lemot|lambat|lelet|kelamaan|terlalu lama|lama (?:sekali|banget|nunggu|menunggu|datang|disajikan)"
        r"|(?:nunggu|menunggu|tunggu|antre|antri|antrean|antrian|dilayani|pelayanan|proses|pesanan|penyajian)"
        r" (?:sangat |terlalu |cukup |agak )?(?:lama|panjang)|berjam jam"
        r"|(?:pelayanan|layanan|proses|pesanan|penyajian) (?:kurang|tidak) (?:terlalu )?cepat"
        r"|(?:pesanan |makanan |minuman )?datang (?:sangat )?lama|lama (?:dilayani|sampai)",
        r"(?:pelayanan|layanan|pesanan|penyajian|proses|dilayani|respons|respon) (?:sangat )?cepat"
        r"|cepat (?:dilayani|tanggap)|gercep|sat set|langsung dilayani",
        "Catat waktu kedatangan dan awal layanan pada jam sibuk.",
        "Median menit dari kedatangan hingga awal layanan."),
    "staf": Aspek(
        "Keramahan staf",
        r"keramahan|staf|karyawan|pegawai|kasir|pramusaji|pelayan|sikap|attitude|senyum",
        r"jutek|judes|ketus|kasar|cuek|arogan|galak|membentak|sinis|sombong",
        r"ramah|sopan|santun|friendly|murah senyum|sabar melayani",
        "Tinjau cara petugas menyapa dan menjelaskan pilihan layanan.",
        "Persentase interaksi dengan sapaan dan penjelasan yang jelas."),
    "nyaman": Aspek(
        "Kenyamanan tempat",
        r"kenyamanan|suasana|ruang tunggu|tempat duduk|kursi|ruangan|ambience|fasilitas|ac",
        r"pengap|sumpek|gerah|bising|berisik|sempit|(?:tempat|ruangan|ruang tunggu) (?:sangat )?panas",
        r"nyaman|cozy|sejuk|adem|asri|betah|luas|teduh",
        "Periksa kapasitas tempat duduk dan ventilasi saat ramai.",
        "Proporsi pengunjung yang memperoleh tempat duduk."),
    "bersih": Aspek(
        "Kebersihan",
        r"kebersihan|toilet|kamar mandi|wastafel|sampah|sanitasi",
        r"kotor|jorok|bau pesing|bau busuk|berdebu|lengket|lalat|kecoa|kusam",
        r"bersih|higienis|hygienis|clean|terawat",
        "Periksa area yang disebut pengulas dan jadwal pembersihan.",
        "Persentase inspeksi area yang memenuhi daftar periksa."),
    "harga": Aspek(
        "Kewajaran harga",
        r"harga|tarif|biaya|harga jual|bayar|diskon|promo|price|ongkir",
        r"mahal|kemahalan|overpriced|mencekik|biaya tersembunyi|harga selangit|harga tidak sesuai",
        r"murah|terjangkau|worth it|sepadan|ekonomis|ramah (?:di )?kantong|harga (?:wajar|sesuai|bersahabat)",
        "Cocokkan daftar harga dan biaya tambahan dengan struk.",
        "Persentase tagihan yang sesuai harga tertera."),
    "andal": Aspek(
        "Keandalan layanan",
        r"ketepatan|konsistensi|jadwal|janji|akurasi|ketelitian|ketersediaan|stok",
        r"salah (?:pesanan|order|kirim|hitung|kasih|catat|jadwal)|(?:pesanan|order|tagihan) (?:salah|tertukar|kurang)"
        r"|ingkar janji|terlambat|sering berubah|stok kosong|tidak sesuai (?:pesanan|janji|jadwal)",
        r"tepat waktu|akurat|konsisten|teliti|sesuai (?:pesanan|permintaan|janji|jadwal)",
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

# Tautan dan tujuan adaptasi untuk kasus ini, bukan daftar persyaratan ISO.
ACUAN = [
    {"nama": nama, "tujuan": tujuan, "url": f"https://www.iso.org/standard/{nomor}.html"}
    for nama, nomor, tujuan in [
        ("ISO 20488:2018", 68193, "Telusuri asal dan penyaringan ulasan. Moderasi platform belum dapat diverifikasi."),
        ("ISO/IEC Guide 76:2020", 73717, "Susun sepuluh aspek lokal dari kebutuhan konsumen dan catat yang tidak terdeteksi."),
        ("ISO 10004:2018", 71582, "Bandingkan distribusi bintang dan prediksi sentimen sebagai petunjuk persepsi."),
        ("ISO 10002:2018", 71580, "Pilih indikasi keluhan untuk ditelaah bersama catatan tindak lanjut."),
        ("ISO 23592:2021", 76358, "Kenali ungkapan apresiasi untuk menelusuri praktik layanan yang dihargai."),
        ("ISO/TS 23686:2022", 76657, "Nyatakan pembilang, penyebut dan cakupan setiap indikator penelitian."),
        ("ISO/TS 24082:2021", 77762, "Rancang uji perbaikan beserta ukuran operasional yang perlu dikumpulkan."),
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
