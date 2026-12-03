"""
Stap 2: brood afbakenen (masker + bounding box) per foto.
python maak_maskers.py                 # alle foto's uit ../dataset/manifest.csv (hervat waar het gestopt is)
python maak_maskers.py --max 40        # enkel de eerste 40 nieuwe foto's, om te testen
python maak_maskers.py --steekproef 60 # extra: 60 willekeurige overlays om na te kijken

Schrijft naar ../dataset: masks/<klasse>/<conditie>/<foto>.png, boxes.csv en controle/ (overlays om na te kijken).
Er wordt niets aangepast aan raw_brood of dataset/clean.
"""

import argparse
import csv
import random
import sys
from pathlib import Pathgit commit --no-edit
git push

import cv2
import numpy as np
from ultralytics import SAM

BASIS_MAP = Path(__file__).resolve().parent
DATASET_MAP = BASIS_MAP.parent / "dataset"
MANIFEST_CSV = DATASET_MAP / "manifest.csv"
MASKER_MAP = DATASET_MAP / "masks"
CONTROLE_MAP = DATASET_MAP / "controle"
BOXES_CSV = DATASET_MAP / "boxes.csv"
MODEL_PAD = BASIS_MAP.parent / "modellen" / "mobile_sam.pt"

BLAUW_DREMPEL = 112  # b-waarde in Lab (8 bit) onder deze waarde = blauw
# Marges (px) rond de grove box, van groot naar klein. Een grote marge vangt brood dat over de trayrand hangt,
# maar laat SAM soms de hele tray kiezen; dan vallen we terug op een kleinere marge.
MARGES = (70, 45, 25)
MAX_BLAUW_AANDEEL = 0.05  # een broodmasker mag bijna geen blauwe tray bevatten
MIN_BINNEN_TRAY = 0.6  # en moet grotendeels binnen de omtrek van de tray liggen
MIN_DEKKING = 0.5  # en minstens de helft van het (grove) kleurmasker beslaan
MIN_OPP, MAX_OPP = 0.02, 0.45  # aandeel van het beeld dat een brood redelijkerwijs inneemt
VELDEN = ["file", "x_min", "y_min", "x_max", "y_max", "opp_aandeel", "blauw_aandeel", "binnen_tray", "marge", "methode", "status"]


def blauw_lab(bgr):
    """De tray is blauw. Het brood is het enige voorwerp erop dat niet blauw is.
    We kijken naar de b-waarde in Lab (128 = neutraal, lager = blauwer): die onderscheidt ook bleek brood
    met bloem van de tray, wat met een tint/verzadiging-drempel (HSV) niet lukte."""
    b_waarde = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[..., 2]
    blauw = (b_waarde < BLAUW_DREMPEL).astype(np.uint8)
    return cv2.morphologyEx(blauw, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def blauw_hsv(bgr):
    """Tweede methode (tint/verzadiging), als terugval: zaadrijk of donker brood wordt in Lab soms als blauw gezien."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    blauw = ((hsv[..., 0] > 95) & (hsv[..., 0] < 135) & (hsv[..., 1] > 35) & (hsv[..., 2] > 60)).astype(np.uint8)
    return cv2.morphologyEx(blauw, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def blauw_sterk(bgr):
    """Derde methode: enkel sterk blauwe pixels tellen mee, zodat zwak blauwe delen van het brood niet bij de tray komen."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    blauw = ((hsv[..., 0] > 95) & (hsv[..., 0] < 135) & (hsv[..., 1] > 90) & (hsv[..., 2] > 30)).astype(np.uint8)
    return cv2.morphologyEx(blauw, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


METHODES = (("lab", blauw_lab), ("hsv", blauw_hsv), ("sterk", blauw_sterk))


def grove_box(blauw):
    """Grove positie van het brood: wat binnen de omtrek van de tray ligt maar niet blauw is.
    Geeft (box, omtrek van de tray, oppervlakte van het kleurmasker) terug, of None."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(blauw)
    if n < 2:
        return None
    tray = (labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    contouren, _ = cv2.findContours(tray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    omtrek = np.zeros_like(tray)
    cv2.fillPoly(omtrek, [cv2.convexHull(max(contouren, key=cv2.contourArea))], 1)
    kandidaat = (omtrek & (1 - tray)).astype(np.uint8)
    # Grote opening: kleine glansvlekken op de tray vallen weg, het brood blijft staan.
    kandidaat = cv2.morphologyEx(kandidaat, cv2.MORPH_OPEN, np.ones((81, 81), np.uint8))
    if not kandidaat.any():
        return None
    # Aanhangende glansvlekken zijn dun: we houden enkel de kern van het brood over (ver van de rand)
    # en zetten de box daarna weer even ver naar buiten.
    afstand = cv2.distanceTransform(kandidaat, cv2.DIST_L2, 5)
    straal = 0.6 * afstand.max()
    n, labels, stats, _ = cv2.connectedComponentsWithStats((afstand > straal).astype(np.uint8))
    i = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    x, y, b, h = stats[i, :4]
    r = int(straal)
    return (x - r, y - r, x + b + r, y + h + r), omtrek, int(kandidaat.sum())


def segmenteer(sam, bgr, blauw, grove):
    """Laat SAM het brood afbakenen met de grove box. Geeft het grootste masker zonder tray terug."""
    hoogte, breedte = bgr.shape[:2]
    beste = None
    for marge in MARGES:
        box = [max(0, grove[0] - marge), max(0, grove[1] - marge), min(breedte, grove[2] + marge), min(hoogte, grove[3] + marge)]
        masker = sam(bgr, bboxes=[box], verbose=False)[0].masks.data[0].cpu().numpy().astype(bool)
        if not masker.any():
            continue
        aandeel = float((masker & (blauw > 0)).sum() / masker.sum())
        if beste is None or aandeel < beste[1]:
            beste = (masker, aandeel, marge)
        if aandeel <= MAX_BLAUW_AANDEEL:
            return masker, aandeel, marge
    return beste


def verwerk(sam, bgr):
    """Probeert elke kleurmethode tot het masker door alle controles komt. Geeft het beste resultaat terug."""
    beste = None
    for naam, methode in METHODES:
        blauw = methode(bgr)
        gevonden = grove_box(blauw)
        if gevonden is None:
            continue
        grove, omtrek, kleur_opp = gevonden
        resultaat = segmenteer(sam, bgr, blauw, grove)
        if resultaat is None:
            continue
        masker, blauw_aandeel, marge = resultaat
        binnen = float((masker & (omtrek > 0)).sum() / masker.sum())
        opp = float(masker.mean())
        problemen = []
        if blauw_aandeel > MAX_BLAUW_AANDEEL:
            problemen.append("veel tray in masker")
        if binnen < MIN_BINNEN_TRAY:
            problemen.append("masker buiten tray")
        if masker.sum() < MIN_DEKKING * kleur_opp:
            problemen.append("masker veel kleiner dan kleurmasker")
        if not MIN_OPP <= opp <= MAX_OPP:
            problemen.append("ongewone grootte")
        kandidaat = (problemen, masker, opp, blauw_aandeel, binnen, marge, naam)
        if not problemen:
            return kandidaat
        if beste is None or len(problemen) < len(beste[0]):
            beste = kandidaat
    return beste


def overlay(bgr, masker, pad):
    uit = bgr.copy()
    uit[masker] = (0.5 * uit[masker] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
    pad.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(pad), cv2.resize(uit, (304, 540)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max", type=int, default=None)
    parser.add_argument("--steekproef", type=int, default=0)
    args = parser.parse_args()

    if not MANIFEST_CSV.exists():
        sys.exit(f"{MANIFEST_CSV} ontbreekt; draai eerst prepare_dataset.py.")
    with MANIFEST_CSV.open(newline="", encoding="utf-8") as f:
        fotos = [r["file"] for r in csv.DictReader(f, delimiter=";")]

    klaar = set()
    if BOXES_CSV.exists():
        with BOXES_CSV.open(newline="", encoding="utf-8") as f:
            klaar = {r["file"] for r in csv.DictReader(f, delimiter=";")}
    todo = [p for p in fotos if p not in klaar]
    if args.max:
        todo = todo[:args.max]
    print(f"{len(klaar)} foto's al klaar, {len(todo)} te doen.")

    MODEL_PAD.parent.mkdir(exist_ok=True)
    sam = SAM(str(MODEL_PAD))
    steekproef = set(random.Random(1).sample(fotos, min(args.steekproef, len(fotos)))) if args.steekproef else set()

    nieuw = not BOXES_CSV.exists()
    with BOXES_CSV.open("a", newline="", encoding="utf-8") as f:
        schrijver = csv.DictWriter(f, fieldnames=VELDEN, delimiter=";")
        if nieuw:
            schrijver.writeheader()
        for i, rel in enumerate(todo, start=1):
            bgr = cv2.imread(str(DATASET_MAP / rel))
            rij = dict.fromkeys(VELDEN, "")
            rij["file"] = rel
            uitkomst = verwerk(sam, bgr)
            if uitkomst is None:
                rij["status"] = "controle: geen brood gevonden"
                schrijver.writerow(rij)
                f.flush()
                continue

            problemen, masker, opp, blauw_aandeel, binnen, marge, methode = uitkomst
            status = "ok" if not problemen else "controle: " + ", ".join(problemen)
            ys, xs = np.where(masker)
            rij.update(x_min=xs.min(), y_min=ys.min(), x_max=xs.max(), y_max=ys.max(),
                       opp_aandeel=round(opp, 4), blauw_aandeel=round(blauw_aandeel, 4),
                       binnen_tray=round(binnen, 4), marge=marge, methode=methode, status=status)
            schrijver.writerow(rij)
            f.flush()

            doel = (MASKER_MAP / rel.removeprefix("clean/")).with_suffix(".png")
            doel.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(doel), masker.astype(np.uint8) * 255)
            if status != "ok":
                overlay(bgr, masker, CONTROLE_MAP / "gemarkeerd" / Path(rel).with_suffix(".jpg").name)
            if rel in steekproef:
                overlay(bgr, masker, CONTROLE_MAP / "steekproef" / Path(rel).with_suffix(".jpg").name)
            if i % 100 == 0:
                print(f"{i}/{len(todo)}")

    with BOXES_CSV.open(newline="", encoding="utf-8") as f:
        statussen = [r["status"] for r in csv.DictReader(f, delimiter=";")]
    print(f"Klaar: {len(statussen)} foto's, waarvan {sum(s != 'ok' for s in statussen)} om na te kijken in {CONTROLE_MAP / 'gemarkeerd'}")


if __name__ == "__main__":
    main()
