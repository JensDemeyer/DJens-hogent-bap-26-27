"""
Stap 2 (vervolg): maskers corrigeren na het handmatig nakijken.
python corrigeer_maskers.py

Leest controle_beoordeling.csv (oordeel per gemarkeerde foto) en handmatige_boxes.csv (box per foto die opnieuw moet):
  occlusiefoto       -> de foto die per ongeluk als occlusie was opgenomen gaat naar licht_020
  verwijderen        -> foto verhuist naar ../dataset/uitgesloten/, masker en rijen in manifest/boxes verdwijnen
  opnieuw            -> SAM krijgt de handmatige box; nieuw masker, nieuwe box in boxes.csv
  goed_met_opmerking -> kleine gaten in het masker worden opgevuld
  goed               -> status wordt "ok"
Daarna worden alle maskers opgeschoond: losse snippers (kruimels) en uitsteeksels weg, gaatjes opgevuld.
Nieuwe overlays komen in ../dataset/controle/hersteld/. Het script mag herhaald worden.
"""

import csv
import shutil
from pathlib import Path

import cv2
import numpy as np
from ultralytics import SAM

from maak_maskers import (BOXES_CSV, CONTROLE_MAP, DATASET_MAP, MANIFEST_CSV, MASKER_MAP, MODEL_PAD, VELDEN,
                          blauw_lab, overlay)

BASIS_MAP = Path(__file__).resolve().parent
BEOORDELING_CSV = BASIS_MAP / "controle_beoordeling.csv"
HANDMATIG_CSV = BASIS_MAP / "handmatige_boxes.csv"
UITGESLOTEN_MAP = DATASET_MAP / "uitgesloten"
HERSTELD_MAP = CONTROLE_MAP / "hersteld"
MIN_DEEL = 0.1  # een deel van het masker kleiner dan 10% van het grootste deel is een snipper


def lees(pad):
    with pad.open(newline="", encoding="utf-8-sig") as f:
        return [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f, delimiter=";")]


def schrijf(pad, velden, rijen):
    with pad.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=velden, delimiter=";")
        w.writeheader()
        w.writerows(rijen)


def masker_pad(rel):
    return (MASKER_MAP / rel.removeprefix("clean/")).with_suffix(".png")


def vul_gaten(masker):
    """Vult gaatjes in het masker op (zonder de omtrek te veranderen)."""
    uit = masker.astype(np.uint8)
    contouren, _ = cv2.findContours(uit, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(uit, contouren, -1, 1, thickness=cv2.FILLED)
    return uit.astype(bool)


def grote_delen(masker):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(masker.astype(np.uint8))
    if n <= 2:
        return masker
    oppervlaktes = stats[1:, cv2.CC_STAT_AREA]
    return np.isin(labels, 1 + np.flatnonzero(oppervlaktes >= MIN_DEEL * oppervlaktes.max()))


def schoon_op(masker):
    """Verwijdert losse snippers (kruimels naast het brood) en uitsteeksels, en vult gaatjes op."""
    masker = vul_gaten(grote_delen(masker))
    # Smalle uitsteeksels (bv. een stuk kruimel aan de rand) vallen weg bij een grote opening; de hoeken van het brood blijven.
    geopend = cv2.morphologyEx(masker.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
    if geopend.sum() >= 0.8 * masker.sum():
        masker = masker & (cv2.dilate(geopend, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0)
    return vul_gaten(grote_delen(masker))


def schrijf_masker(rel, masker):
    doel = masker_pad(rel)
    doel.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(doel), masker.astype(np.uint8) * 255)


def zet_box(rij, masker, bgr, methode):
    ys, xs = np.where(masker)
    rij.update(x_min=xs.min(), y_min=ys.min(), x_max=xs.max(), y_max=ys.max(), opp_aandeel=round(float(masker.mean()), 4),
               blauw_aandeel=round(float((masker & (blauw_lab(bgr) > 0)).sum() / masker.sum()), 4),
               binnen_tray="", marge="", methode=methode, status="ok")


def hernoem_occlusiefoto(boxes, manifest_rijen):
    """Per ongeluk als occlusie opgenomen: foto, masker, manifest en boxes gaan naar licht_020. Doet niets als dat al gebeurd is."""
    oud = "clean/briek_meergranenbrood_800/occlusie/briek_meergranenbrood_800_occlusie_001.jpg"
    nieuw = "clean/briek_meergranenbrood_800/licht/briek_meergranenbrood_800_licht_020.jpg"
    for van, naar in ((DATASET_MAP / oud, DATASET_MAP / nieuw), (masker_pad(oud), masker_pad(nieuw))):
        if van.exists() and not naar.exists():
            naar.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(van), str(naar))
            if not any(van.parent.iterdir()):
                van.parent.rmdir()
    for rij in manifest_rijen:
        if rij["file"] == oud:
            rij.update(file=nieuw, conditie="licht", volgnr="20")
    if oud in boxes:
        boxes[nieuw] = boxes.pop(oud)
        boxes[nieuw]["file"] = nieuw


def main():
    beoordeling = {r["file"]: r for r in lees(BEOORDELING_CSV)}
    handmatig = {r["file"]: r for r in lees(HANDMATIG_CSV)}
    boxes = {r["file"]: r for r in lees(BOXES_CSV)}
    manifest_rijen = lees(MANIFEST_CSV)
    manifest_velden = list(manifest_rijen[0].keys())
    reservekopie = MANIFEST_CSV.with_name("manifest_voor_correcties.csv")
    if not reservekopie.exists():
        shutil.copy(MANIFEST_CSV, reservekopie)
    hernoem_occlusiefoto(boxes, manifest_rijen)

    sam = None
    verwijderd = 0
    for rel, oordeel in beoordeling.items():
        rij = boxes.get(rel)
        if oordeel["oordeel"] == "verwijderen":
            bron = DATASET_MAP / rel
            if bron.exists():
                doel = UITGESLOTEN_MAP / rel.removeprefix("clean/")
                doel.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(bron), str(doel))
            masker_pad(rel).unlink(missing_ok=True)
            (CONTROLE_MAP / "gemarkeerd" / Path(rel).name).unlink(missing_ok=True)
            boxes.pop(rel, None)
            verwijderd += 1
            continue
        if rij is None:
            continue
        bgr = cv2.imread(str(DATASET_MAP / rel))
        if oordeel["oordeel"] == "opnieuw":
            h = handmatig[rel]
            box = [int(h[k]) for k in ("x_min", "y_min", "x_max", "y_max")]
            sam = sam or SAM(str(MODEL_PAD))
            masker = sam(bgr, bboxes=[box], verbose=False)[0].masks.data[0].cpu().numpy().astype(bool)
            masker = vul_gaten(masker)
            schrijf_masker(rel, masker)
            zet_box(rij, masker, bgr, "handmatig")
            overlay(bgr, masker, HERSTELD_MAP / Path(rel).with_suffix(".jpg").name)
        elif oordeel["oordeel"] == "goed_met_opmerking":
            masker = vul_gaten(cv2.imread(str(masker_pad(rel)), 0) > 0)
            schrijf_masker(rel, masker)
            zet_box(rij, masker, bgr, rij["methode"] or "lab")
        else:
            rij["status"] = "ok"

    opgeschoond = 0
    for rel, rij in boxes.items():
        pad = masker_pad(rel)
        masker = cv2.imread(str(pad), 0) > 0
        schoon = schoon_op(masker)
        if (schoon != masker).any():
            cv2.imwrite(str(pad), schoon.astype(np.uint8) * 255)
            ys, xs = np.where(schoon)
            rij.update(x_min=xs.min(), y_min=ys.min(), x_max=xs.max(), y_max=ys.max(), opp_aandeel=round(float(schoon.mean()), 4))
            opgeschoond += 1

    aanwezig = {r["file"] for r in manifest_rijen}
    manifest_rijen = [r for r in manifest_rijen if not (r["file"] in beoordeling and beoordeling[r["file"]]["oordeel"] == "verwijderen")]
    schrijf(MANIFEST_CSV, manifest_velden, manifest_rijen)
    schrijf(BOXES_CSV, VELDEN, list(boxes.values()))
    print(f"{len(boxes)} foto's in boxes.csv, {len(manifest_rijen)} in manifest.csv ({len(aanwezig) - len(manifest_rijen)} uitgesloten), {opgeschoond} maskers opgeschoond.")
    print(f"Nieuwe overlays om na te kijken: {HERSTELD_MAP}")


if __name__ == "__main__":
    main()
