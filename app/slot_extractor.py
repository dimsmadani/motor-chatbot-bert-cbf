"""
Slot & Constraint Extractor untuk Query Pencarian Sepeda Motor Bahasa Indonesia.
Mengekstrak preferensi terstruktur: budget (min/max/target), kapasitas mesin (CC),
tipe motor, merek, fitur wajib (ABS, keyless, bagasi luas, irit), tag kebutuhan,
serta mendeteksi penyebutan nama motor untuk intent detail/bandingkan/cari mirip.
"""

from __future__ import annotations

import re
from typing import Any


TIPE_SYNONYMS: dict[str, list[str]] = {
    "Matic": [
        "matic", "matik", "skutik", "skuter", "scooter", "maxi", "cvt", "vario", "beat", "nmax", "pcx", "scoopy"
    ],
    "Sport": [
        "sport", "fairing", "naked", "streetfighter", "cruiser", "moge", "sportbike"
    ],
    "Bebek": [
        "bebek", "cub", "underbone", "ayam jago", "semi otomatis"
    ],
    "Trail": [
        "trail", "offroad", "off-road", "trabas", "cross", "motocross", "dual purpose", "enduro"
    ],
    "Listrik": [
        "listrik", "electric", "ev", "baterai", "bebas bensin", "tanpa bensin", "ramah lingkungan", "nol emisi"
    ],
}

# Hanya kata kunci tipe eksplisit (bukan nama model) agar tidak bias saat cari mirip
EXPLICIT_TIPE_KEYWORDS: dict[str, list[str]] = {
    "Matic": ["matic", "matik", "skutik", "skuter", "scooter", "maxi", "cvt"],
    "Sport": ["sport", "fairing", "naked", "streetfighter", "cruiser", "moge"],
    "Bebek": ["bebek", "cub", "underbone", "ayam jago"],
    "Trail": ["trail", "offroad", "off-road", "trabas", "cross", "motocross"],
    "Listrik": ["listrik", "electric", "bebas bensin", "tanpa bensin", "nol emisi"],
}

MEREK_LIST = [
    "Honda", "Yamaha", "Suzuki", "Kawasaki", "Vespa", "Piaggio", "Aprilia",
    "TVS", "Polytron", "Alva", "United", "Gesits", "Yadea", "Volta", "Viar",
    "Benelli", "Royal Enfield", "KTM", "Kymco",
]

KEBUTUHAN_KEYWORDS: dict[str, list[str]] = {
    "irit": ["irit", "hemat", "ekonomis", "bensin irit", "hemat bbm", "irit bbm", "irit bensin"],
    "harian": ["harian", "komuter", "kerja", "kuliah", "kantor", "sehari-hari", "sehari hari", "daily"],
    "ojol": ["ojol", "ojek", "gojek", "grab", "maxim", "kurir", "antar paket", "driver"],
    "touring": ["touring", "turing", "perjalanan jauh", "luar kota", "lintas kota", "jarak jauh", "mudik"],
    "nyaman": ["nyaman", "empuk", "selonjoran", "gak pegal", "tidak pegal", "enak dipakai", "ergonomis"],
    "kencang": ["kencang", "ngebut", "bertenaga", "tarikan", "akselerasi", "top speed", "performa", "cepat"],
    "retro": ["retro", "klasik", "classic", "vintage", "classy", "kalcer", "heritage", "italia"],
    "stylish": ["stylish", "gaya", "keren", "elegan", "fashionable", "estetik", "nongkrong"],
    "bagasi luas": ["bagasi luas", "bagasi besar", "bagasi lega", "muat helm", "bawa barang", "bagasi jumbo"],
    "keluarga": ["keluarga", "boncengan", "ibu", "anak", "belanja", "dek rata", "galon"],
    "murah": ["murah", "terjangkau", "ekonomis", "mepet", "ramah kantong", "entry level", "pelajar", "mahasiswa"],
    "jalan rusak": ["jalan rusak", "berlubang", "bergelombang", "desa", "kampung", "tanjakan", "gunung"],
    "offroad": ["offroad", "off-road", "trabas", "hutan", "tanah", "lumpur"],
    "anak muda": ["anak muda", "remaja", "sunmori", "sporty", "agresif"],
    "premium": ["premium", "mewah", "kelas atas", "flagship", "prestise"],
    "ramah lingkungan": ["ramah lingkungan", "listrik", "tanpa bensin", "bebas bensin", "senyap", "emisi"],
    "petualang": ["petualang", "adventure", "jelajah"],
    "pemula": ["pemula", "ringan", "belajar", "pendek", "ramping"],
}


def _parse_rupiah_value(num_str: str, unit: str) -> int:
    val = float(num_str.replace(",", "."))
    u = unit.lower().strip()
    if u in ("jt", "juta", "jutaan"):
        return int(val * 1_000_000)
    if u in ("rb", "ribu"):
        return int(val * 1_000)
    if val < 200:
        return int(val * 1_000_000)
    return int(val)


def extract_budget(text_lower: str) -> dict[str, int | None]:
    result: dict[str, int | None] = {
        "budget_min": None,
        "budget_max": None,
        "budget_target": None,
    }

    # 1. Rentang: "20 sampai 30 juta", "18-22 jt", "antara 20 dan 25 juta"
    range_pat = re.search(
        r"(?:antara\s+)?(\d+(?:[.,]\d+)?)\s*(?:jt|juta)?\s*(?:-|sampai|hingga|sd|s/d|ke|dan)\s*(\d+(?:[.,]\d+)?)\s*(jutaan|juta|jt)\b",
        text_lower,
    )
    if range_pat:
        v1 = _parse_rupiah_value(range_pat.group(1), "juta")
        v2 = _parse_rupiah_value(range_pat.group(2), range_pat.group(3))
        if range_pat.group(3) == "jutaan":
            v2 += 5_000_000
        result["budget_min"] = min(v1, v2)
        result["budget_max"] = max(v1, v2)
        result["budget_target"] = (result["budget_min"] + result["budget_max"]) // 2
        return result

    # 2. Maksimal / Dibawah: "dibawah 25 juta", "max 20jt", "< 30 juta", "dbwh 20jt", "maksimal 35 jutaan"
    max_pat = re.search(
        r"(?:di\s*bawah|dibawah|dbwh|kurang\s+dari|maksimal|maks|max|<=|<|tidak\s+lebih\s+dari)\s*(?:rp\.?\s*)?(\d+(?:[.,]\d+)?)\s*(jutaan|juta|jt)\b",
        text_lower,
    )
    if max_pat:
        val = _parse_rupiah_value(max_pat.group(1), max_pat.group(2))
        if max_pat.group(2) == "jutaan":
            val += 5_000_000
        result["budget_max"] = val
        result["budget_target"] = int(val * 0.9)
        return result

    # 3. Minimal / Diatas
    min_pat = re.search(
        r"(?:di\s*atas|diatas|lebih\s+dari|minimal|min|>=|>)\s*(?:rp\.?\s*)?(\d+(?:[.,]\d+)?)\s*(jutaan|juta|jt)\b",
        text_lower,
    )
    if min_pat:
        val = _parse_rupiah_value(min_pat.group(1), min_pat.group(2))
        result["budget_min"] = val
        result["budget_target"] = int(val * 1.1)
        return result

    # 4. Target tunggal: "budget 20 jutaan", "dana 25 juta", "harga 30jt"
    single_pat = re.search(
        r"(?:budget|bajet|dana|harga|uang|kisaran|sekitar|modal)?\s*(?:rp\.?\s*)?(\d+(?:[.,]\d+)?)\s*(jutaan|juta|jt)\b",
        text_lower,
    )
    if single_pat:
        val = _parse_rupiah_value(single_pat.group(1), single_pat.group(2))
        if single_pat.group(2) == "jutaan":
            # "20 jutaan" berarti kisaran 20jt - 28jt
            result["budget_min"] = int(val * 0.9)
            result["budget_max"] = val + 8_000_000
            result["budget_target"] = val + 2_500_000
        else:
            # "budget 25 juta" berarti maksimal sekitar 25jt (+sedikit toleransi)
            result["budget_max"] = val
            result["budget_target"] = val
        return result

    return result


def extract_cc(text_lower: str) -> dict[str, int | None]:
    result: dict[str, int | None] = {"cc_min": None, "cc_max": None, "cc_target": None}

    range_cc = re.search(
        r"(\d{2,3})\s*(?:cc)?\s*(?:-|sampai|hingga|sd)\s*(\d{2,3})\s*cc\b", text_lower
    )
    if range_cc:
        c1, c2 = int(range_cc.group(1)), int(range_cc.group(2))
        result["cc_min"] = min(c1, c2)
        result["cc_max"] = max(c1, c2)
        result["cc_target"] = (c1 + c2) // 2
        return result

    max_cc = re.search(
        r"(?:di\s*bawah|dibawah|maksimal|max|<=|<)\s*(\d{2,3})\s*cc\b", text_lower
    )
    if max_cc:
        result["cc_max"] = int(max_cc.group(1))
        return result

    min_cc = re.search(
        r"(?:di\s*atas|diatas|minimal|min|>=|>)\s*(\d{2,3})\s*cc\b", text_lower
    )
    if min_cc:
        result["cc_min"] = int(min_cc.group(1))
        return result

    single_cc = re.search(r"\b(\d{2,3})\s*cc\b", text_lower)
    if single_cc:
        c = int(single_cc.group(1))
        result["cc_target"] = c
        result["cc_min"] = max(0, c - 15)
        result["cc_max"] = c + 15
        return result

    if "cc besar" in text_lower or "mesin besar" in text_lower:
        result["cc_min"] = 150

    return result


def find_mentioned_motors(text: str, motors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mencocokkan nama atau alias motor yang disebut pengguna dalam kalimat."""
    text_clean = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    text_clean = re.sub(r"\s+", " ", text_clean).strip()

    # Alias unik / populer per motor
    custom_aliases: dict[str, list[str]] = {
        "honda-beat-cbs": ["beat cbs", "honda beat", "beat"],
        "honda-beat-street": ["beat street"],
        "honda-genio": ["genio"],
        "honda-scoopy-prestige": ["scoopy", "skupi"],
        "honda-vario-125": ["vario 125"],
        "honda-vario-160-abs": ["vario 160", "vario"],
        "honda-stylo-160-abs": ["stylo 160", "stylo"],
        "honda-pcx-160-abs": ["pcx 160", "pcx"],
        "honda-adv-160-abs": ["adv 160", "adv"],
        "honda-revo-x": ["revo x", "revo"],
        "honda-supra-x-125": ["supra x 125", "supra x", "supra"],
        "honda-supra-gtr-150": ["supra gtr", "gtr 150"],
        "honda-cb150r": ["cb150r", "cb 150 r", "streetfire"],
        "honda-cbr150r-abs": ["cbr150r", "cbr 150", "cbr"],
        "honda-crf150l": ["crf150l", "crf 150", "crf"],
        "honda-em1-e": ["em1", "em 1"],
        "yamaha-mio-m3": ["mio m3", "mio"],
        "yamaha-gear-125": ["gear 125", "yamaha gear"],
        "yamaha-fazzio-lux": ["fazzio", "fazio"],
        "yamaha-grand-filano": ["grand filano", "filano"],
        "yamaha-lexi-lx-155": ["lexi lx", "lexi 155", "lexi"],
        "yamaha-aerox-155": ["aerox 155", "aerox"],
        "yamaha-nmax-turbo": ["nmax turbo", "nmax tech max"],
        "yamaha-nmax-neo": ["nmax neo", "nmax", "n max"],
        "yamaha-xmax-250": ["xmax 250", "xmax", "x max"],
        "yamaha-mx-king-150": ["mx king", "mxking"],
        "yamaha-r15-connected": ["r15m", "r15", "r 15"],
        "yamaha-mt-15": ["mt 15", "mt15"],
        "yamaha-xsr-155": ["xsr 155", "xsr"],
        "yamaha-wr155r": ["wr 155", "wr155", "wr155r"],
        "suzuki-nex-ii": ["nex ii", "nex 2", "nex"],
        "suzuki-address-fi": ["address"],
        "suzuki-burgman-125ex": ["burgman"],
        "suzuki-satria-f150": ["satria f150", "satria fu", "satria"],
        "suzuki-gsx-r150": ["gsx r150", "gsxr150", "gsx"],
        "suzuki-vstrom-250sx": ["v strom", "vstrom"],
        "kawasaki-klx-150s": ["klx 150", "klx"],
        "kawasaki-w175-se": ["w175", "w 175"],
        "kawasaki-ninja-250": ["ninja 250", "ninja"],
        "vespa-lx-125": ["vespa lx", "lx 125"],
        "vespa-sprint-150": ["vespa sprint", "sprint 150"],
        "tvs-callisto-110": ["callisto"],
        "tvs-ronin-225": ["ronin 225", "ronin"],
        "polytron-fox-r": ["fox r", "foxr", "polytron"],
        "alva-cervo": ["cervo", "alva"],
    }

    motor_map = {m["id"]: m for m in motors}
    matches: list[tuple[int, int, str]] = []  # (start_pos, -alias_len, motor_id)

    for motor_id, aliases in custom_aliases.items():
        if motor_id not in motor_map:
            continue
        # Cek alias terpanjang dulu
        best_match = None
        for alias in sorted(aliases, key=len, reverse=True):
            pat = r"\b" + re.escape(alias) + r"\b"
            m = re.search(pat, text_clean)
            if m:
                best_match = (m.start(), len(alias), motor_id)
                break
        if best_match:
            matches.append(best_match)

    # Hindari duplikat tumpang tindih (contoh: "beat street" tidak boleh juga cocokkan "beat")
    matches.sort(key=lambda x: (-x[1], x[0]))
    selected: list[tuple[int, str]] = []
    occupied_spans: list[tuple[int, int]] = []
    for start, length, mid in matches:
        end = start + length
        overlap = any(not (end <= s or start >= e) for s, e in occupied_spans)
        if not overlap:
            occupied_spans.append((start, end))
            selected.append((start, mid))

    # Urutkan sesuai kemunculan dalam kalimat pengguna
    selected.sort(key=lambda x: x[0])
    return [motor_map[mid] for _, mid in selected]


def extract_slots(text: str, motors: list[dict[str, Any]]) -> dict[str, Any]:
    """Mengekstrak semua slot preferensi dari input teks pengguna."""
    text_lower = text.lower()

    budget = extract_budget(text_lower)
    cc = extract_cc(text_lower)

    # Tipe eksplisit
    detected_tipes: list[str] = []
    for tipe, kws in EXPLICIT_TIPE_KEYWORDS.items():
        if any(re.search(r"\b" + re.escape(kw) + r"\b", text_lower) for kw in kws):
            detected_tipes.append(tipe)

    # Merek eksplisit
    detected_mereks: list[str] = []
    for merek in MEREK_LIST:
        if re.search(r"\b" + re.escape(merek.lower()) + r"\b", text_lower):
            detected_mereks.append(merek)

    # Fitur khusus
    want_abs = bool(re.search(r"\babs\b", text_lower))
    want_keyless = bool(re.search(r"\b(keyless|smart\s*key)\b", text_lower))
    want_kopling = bool(re.search(r"\b(kopling|manual)\b", text_lower))

    # Kebutuhan / preferensi kualitatif
    kebutuhan_tags: list[str] = []
    for tag, kws in KEBUTUHAN_KEYWORDS.items():
        if any(kw in text_lower for kw in kws):
            kebutuhan_tags.append(tag)

    mentioned = find_mentioned_motors(text, motors)

    return {
        "budget_min": budget["budget_min"],
        "budget_max": budget["budget_max"],
        "budget_target": budget["budget_target"],
        "cc_min": cc["cc_min"],
        "cc_max": cc["cc_max"],
        "cc_target": cc["cc_target"],
        "tipe": detected_tipes,
        "merek": detected_mereks,
        "want_abs": want_abs,
        "want_keyless": want_keyless,
        "want_kopling": want_kopling,
        "kebutuhan": kebutuhan_tags,
        "mentioned_motors": [{"id": m["id"], "nama": m["nama"]} for m in mentioned],
    }
