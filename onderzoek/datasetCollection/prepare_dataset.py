
"""
Stap 1: van collectie naar effectieve dataset.
python prepare_dataset.py build   -> leest classes.csv en schrijft ../dataset/clean + manifest.csv

alles naar ../dataset/clean schrijven, geen aanpassingen aan raw_brood
"""

import argparse
import csv
import re
import sys
import unicodedata
from pathlib import Path

from PIL import Image

BASIS_MAP = Path(__file__).resolve().parent
RAW_MAP = BASIS_MAP / "raw_brood"
UIT_MAP = BASIS_MAP.parent / "dataset" / "clean"
KLASSEN_CSV = BASIS_MAP / "classes.csv"
MANIFEST_CSV = UIT_MAP.parent / "manifest.csv"

CONDITIES = ["schoon", "licht", "occlusie"]

# Bruikbare strook van de 1920x1080 GoPro-frames (rest is zwart): x 656..1262 inclusief.
CROP_VAK = (656, 0, 1263, 1080)
JPEG_KWALITEIT = 95

_VOLGNR_RE = re.compile(r"_(\d+)$")

# Opnamefout fixen 
HERLABELS = [
    ("Brood_100_volkorencarre_brood", "licht", 27, "schoon"),
    ("Brood_briek_meergranenbrood", "occlusie", 1, "licht"),  # per ongeluk als occlusie opgenomen
]


def werkelijke_conditie(raw_map: str, conditie: str, volgnr: int) -> str:
    for map_naam, van_conditie, vanaf_volgnr, naar_conditie in HERLABELS:
        if map_naam == raw_map and conditie == van_conditie and volgnr >= vanaf_volgnr:
            return naar_conditie
    return conditie


def bestanden_voor(raw_map: str, conditie: str) -> list[Path]:
    """Alle bronfoto's die (na correctie) bij deze conditie horen, in opnamevolgorde."""
    resultaat = []
    for bron_conditie in CONDITIES:
        bron_map = RAW_MAP / raw_map / bron_conditie
        if not bron_map.exists():
            continue
        for bron in sorted(bron_map.glob("*.jpg"), key=volgnr_van):
            if werkelijke_conditie(raw_map, bron_conditie, volgnr_van(bron)) == conditie:
                resultaat.append(bron)
    return resultaat


def ascii_naam(tekst: str) -> str:
    """Accenten weg, kleine letters, enkel a-z0-9 en underscores (veilig als mapnaam en voor trainingstools)."""
    tekst = unicodedata.normalize("NFKD", tekst).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "_", tekst.lower()).strip("_")


def volgnr_van(pad: Path) -> int:
    treffer = _VOLGNR_RE.search(pad.stem)
    return int(treffer.group(1)) if treffer else 0


def bouw() -> None:
    if not KLASSEN_CSV.exists():
        sys.exit(f"{KLASSEN_CSV} ontbreekt.")
    if UIT_MAP.exists() and any(UIT_MAP.iterdir()):
        sys.exit(f"{UIT_MAP} bestaat al en is niet leeg; er wordt niets overschreven. Verwijder of hernoem die map zelf als je opnieuw wilt bouwen.")

    with KLASSEN_CSV.open(newline="", encoding="utf-8-sig") as f:
        rijen = [r for r in csv.DictReader(f, delimiter=";")
                 if (r.get("gebruik") or "").strip().lower() == "ja"]

    # Rijen met dezelfde (genormaliseerde) class_id worden samengevoegd tot één klasse.
    klassen: dict[str, dict] = {}
    for rij in rijen:
        class_id = ascii_naam(rij["class_id"])
        categorie = rij["zakcategorie"].strip()
        if not categorie:
            print(f"WAARSCHUWING: geen zakcategorie voor {class_id}")
        klasse = klassen.setdefault(class_id, {"naam": rij["naam"].strip(), "zakcategorie": categorie, "mappen": []})
        if klasse["zakcategorie"] != categorie:
            sys.exit(f"Samengevoegde klasse {class_id} heeft verschillende zakcategorieën: {klasse['zakcategorie']} / {categorie}")
        klasse["mappen"].append(rij["raw_folder"])
        if len(klasse["mappen"]) > 1:
            print(f"Samengevoegd: {class_id} <- {', '.join(klasse['mappen'])}")

    manifest = []
    for class_id, klasse in klassen.items():
        for conditie in CONDITIES:
            doel_map = UIT_MAP / class_id / conditie
            teller = 0
            for raw_map in klasse["mappen"]:
                # Opnamevolgorde en bronmap blijven behouden: nodig voor de blok-split later.
                for bron in bestanden_voor(raw_map, conditie):
                    teller += 1
                    doel_map.mkdir(parents=True, exist_ok=True)
                    doel = doel_map / f"{class_id}_{conditie}_{teller:03d}.jpg"
                    with Image.open(bron) as foto:
                        if foto.size != (1920, 1080):
                            print(f"WAARSCHUWING: onverwacht formaat {foto.size} in {bron}")
                        foto.crop(CROP_VAK).save(doel, quality=JPEG_KWALITEIT)
                    manifest.append({
                        "file": doel.relative_to(UIT_MAP.parent).as_posix(),
                        "class_id": class_id,
                        "naam": klasse["naam"],
                        "zakcategorie": klasse["zakcategorie"],
                        "conditie": conditie,
                        "volgnr": teller,
                        "bron": raw_map,
                        "origineel": bron.relative_to(RAW_MAP).as_posix(),
                    })

    MANIFEST_CSV.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST_CSV.open("w", newline="", encoding="utf-8") as f:
        schrijver = csv.DictWriter(f, fieldnames=list(manifest[0].keys()), delimiter=";")
        schrijver.writeheader()
        schrijver.writerows(manifest)
    print(f"{len(manifest)} foto's gecropt naar {UIT_MAP}; manifest: {MANIFEST_CSV}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["build"])
    parser.parse_args()
    bouw()
