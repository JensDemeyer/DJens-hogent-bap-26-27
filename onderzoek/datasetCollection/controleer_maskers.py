"""
Stap 2 (controle): alle maskers snel nakijken.
python controleer_maskers.py

Schrijft naar ../dataset/controle/:
  overzicht/<klasse>_<conditie>.jpg  alle foto's van een klasse+conditie met de omtrek van het masker (label = volgnr)
  verdacht_<n>.jpg + verdacht.csv    de meest verdachte maskers eerst (label = nummer in verdacht.csv)
  maskers_kenmerken.csv              kenmerken per masker waarop de verdachte maskers gekozen zijn
"""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from maak_maskers import BOXES_CSV, CONTROLE_MAP, DATASET_MAP, MASKER_MAP, blauw_lab, grove_box

OVERZICHT_MAP = CONTROLE_MAP / "overzicht"
KENMERKEN_CSV = CONTROLE_MAP / "maskers_kenmerken.csv"
VERDACHT_CSV = CONTROLE_MAP / "verdacht.csv"
TEGEL = (190, 338)  # breedte, hoogte van een foto in het overzicht
KOLOMMEN = 8
VERDACHT_PER_BLAD = 48

MIN_REL_OPP, MAX_REL_OPP = 0.75, 1.35  # oppervlakte t.o.v. mediaan van de klasse
MIN_SOLIDITEIT = 0.9
MAX_BLAUW = 0.03
MAX_GEMIST = 0.35  # aandeel van het niet-blauwe gebied in de tray dat buiten het masker valt
MIN_BINNEN_TRAY = 0.85


def lees(pad):
    with pad.open(newline="", encoding="utf-8-sig") as f:
        return [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f, delimiter=";")]


def kenmerken(bgr, masker):
    m = masker.astype(np.uint8)
    opp = float(m.mean())
    contouren, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    grootste = max(contouren, key=cv2.contourArea)
    hull_opp = cv2.contourArea(cv2.convexHull(grootste))
    soliditeit = float(m.sum() / hull_opp) if hull_opp else 0.0
    losse_delen = sum(cv2.contourArea(c) > 0.01 * m.sum() for c in contouren) - 1

    blauw = blauw_lab(bgr)
    blauw_aandeel = float((masker & (blauw > 0)).sum() / masker.sum())
    binnen, gemist = None, None
    gevonden = grove_box(blauw)
    if gevonden is not None:
        omtrek = gevonden[1] > 0
        binnen = float((masker & omtrek).sum() / masker.sum())
        kandidaat = cv2.morphologyEx((omtrek & (blauw == 0)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((81, 81), np.uint8)) > 0
        if kandidaat.any():
            gemist = float((kandidaat & ~masker).sum() / kandidaat.sum())
    return opp, soliditeit, losse_delen, blauw_aandeel, binnen, gemist


def beoordeel(k, klasse_opp):
    """Geeft (score, redenen). Hoe hoger de score, hoe verdachter het masker."""
    opp, soliditeit, losse_delen, blauw, binnen, gemist = k
    score, redenen = 0.0, []
    rel = opp / klasse_opp
    if not MIN_REL_OPP <= rel <= MAX_REL_OPP:
        score += abs(np.log(rel)) * 3
        redenen.append(f"grootte {rel:.2f}x klassemediaan")
    if soliditeit < MIN_SOLIDITEIT:
        score += (MIN_SOLIDITEIT - soliditeit) * 10
        redenen.append(f"onregelmatige vorm ({soliditeit:.2f})")
    if losse_delen > 0:
        score += 1 + losse_delen
        redenen.append(f"{losse_delen} los(se) deel/delen")
    if blauw > MAX_BLAUW:
        score += blauw * 10
        redenen.append(f"tray in masker ({blauw:.2f})")
    if binnen is not None and binnen < MIN_BINNEN_TRAY:
        score += (MIN_BINNEN_TRAY - binnen) * 4
        redenen.append(f"buiten tray ({binnen:.2f})")
    if gemist is not None and gemist > MAX_GEMIST:
        score += gemist * 3
        redenen.append(f"brood gemist ({gemist:.2f})")
    return score, redenen


def tegel(bgr, masker, label, opvallend=False):
    foto = cv2.resize(bgr, TEGEL, interpolation=cv2.INTER_AREA)
    klein = cv2.resize(masker.astype(np.uint8), TEGEL, interpolation=cv2.INTER_NEAREST)
    contouren, _ = cv2.findContours(klein, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(foto, contouren, -1, (255, 0, 255), 2)
    kleur = (0, 0, 255) if opvallend else (255, 255, 255)
    cv2.putText(foto, label, (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv2.putText(foto, label, (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, kleur, 2)
    return foto


def blad(tegels, pad):
    rijen = -(-len(tegels) // KOLOMMEN)
    b, h = TEGEL
    uit = np.zeros((rijen * h, KOLOMMEN * b, 3), np.uint8)
    for i, t in enumerate(tegels):
        uit[(i // KOLOMMEN) * h:(i // KOLOMMEN + 1) * h, (i % KOLOMMEN) * b:(i % KOLOMMEN + 1) * b] = t
    pad.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(pad), uit, [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    fotos = [r["file"] for r in lees(BOXES_CSV)]
    gegevens = {}
    for i, rel in enumerate(fotos, start=1):
        bgr = cv2.imread(str(DATASET_MAP / rel))
        masker = cv2.imread(str((MASKER_MAP / rel.removeprefix("clean/")).with_suffix(".png")), 0) > 0
        gegevens[rel] = (bgr, masker, kenmerken(bgr, masker))
        if i % 200 == 0:
            print(f"{i}/{len(fotos)} berekend")

    per_klasse = defaultdict(list)
    for rel, (_, _, k) in gegevens.items():
        per_klasse[rel.split("/")[1]].append(k[0])
    klasse_opp = {klasse: median(waarden) for klasse, waarden in per_klasse.items()}

    beoordeeld = []
    for rel, (bgr, masker, k) in gegevens.items():
        score, redenen = beoordeel(k, klasse_opp[rel.split("/")[1]])
        beoordeeld.append((score, rel, redenen))

    CONTROLE_MAP.mkdir(parents=True, exist_ok=True)
    with KENMERKEN_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["file", "score", "redenen"])
        w.writerows((rel, round(score, 2), ", ".join(redenen)) for score, rel, redenen in beoordeeld)

    verdacht = sorted((b for b in beoordeeld if b[0] > 0), reverse=True)
    with VERDACHT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["nr", "file", "score", "redenen"])
        for nr, (score, rel, redenen) in enumerate(verdacht, start=1):
            w.writerow([nr, rel, round(score, 2), ", ".join(redenen)])
    for start in range(0, len(verdacht), VERDACHT_PER_BLAD):
        tegels = [tegel(gegevens[rel][0], gegevens[rel][1], str(start + j + 1), True)
                  for j, (_, rel, _) in enumerate(verdacht[start:start + VERDACHT_PER_BLAD])]
        blad(tegels, CONTROLE_MAP / f"verdacht_{start // VERDACHT_PER_BLAD + 1}.jpg")

    groepen = defaultdict(list)
    for rel in fotos:
        _, klasse, conditie, _ = rel.split("/")
        groepen[(klasse, conditie)].append(rel)
    markeer = {rel for _, rel, _ in verdacht}
    for (klasse, conditie), rels in groepen.items():
        tegels = [tegel(gegevens[rel][0], gegevens[rel][1], Path(rel).stem.rsplit("_", 1)[1], rel in markeer) for rel in rels]
        blad(tegels, OVERZICHT_MAP / f"{klasse}_{conditie}.jpg")

    print(f"{len(verdacht)} verdachte maskers (zie verdacht.csv), {len(groepen)} overzichtsbladen in {OVERZICHT_MAP}")


if __name__ == "__main__":
    main()
