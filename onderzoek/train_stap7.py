"""Train YOLO (Ultralytics) voor stap 7, uitsluitend op CPU, op dezelfde splitsing als stap 6.

Start vanuit eender welke map met:
    python onderzoek/train_stap7.py                 # alle 5 rotaties
    python onderzoek/train_stap7.py --resume        # verder na een onderbreking
    python onderzoek/train_stap7.py --prepare-only  # enkel de YOLO-dataset opbouwen

Per foto uit dataset/clean/ wordt een label gemaakt uit dataset/boxes.csv (klasse + box van het brood).
De beelden worden niet gekopieerd maar als harde link (of kopie) in dataset/yolo/ gezet, de splitsing uit
splits/splits.csv staat in lijsten per rotatie. Per rotatie wordt getraind op 'train', de beste epoch gekozen op 'val'
en gemeten op 'val', 'test' en 'test_licht'. Resultaten: resultaten/stap7_yolo.csv.
"""

import argparse
import csv
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ONDERZOEK = Path(__file__).resolve().parent
DATASET = ONDERZOEK / "dataset"
YOLO_MAP = DATASET / "yolo"
RESULTATEN = ONDERZOEK / "resultaten"
MODELLEN_MAP = ONDERZOEK / "modellen" / "stap7"
UITVOER = ONDERZOEK / "uitvoer"
RESULTAAT_CSV = RESULTATEN / "stap7_yolo.csv"
STATUS_BESTAND = UITVOER / "stap7_status.txt"
LOG_BESTAND = UITVOER / "stap7.log"

SETS = ("train", "val", "test", "test_licht")
RESULTAAT_KOLOMMEN = (
    "model", "rotatie", "seed", "set", "aantal", "epochs", "beste_epoch", "modelgrootte_mb", "inferentie_ms",
    "map50", "map50_95", "precision", "recall", "box_iou50",
    "accuracy", "macro_f1", "zak_accuracy", "geen_detectie",
)


def log(tekst, status=False):
    regel = f"[{time.strftime('%H:%M:%S')}] {tekst}"
    print(regel, flush=True)
    with LOG_BESTAND.open("a", encoding="utf-8") as bestand:
        bestand.write(regel + "\n")
    if status:
        STATUS_BESTAND.write_text(regel + "\n", encoding="utf-8")


def parseer_argumenten():
    parser = argparse.ArgumentParser(description="Train YOLO voor stap 7 op de CPU.")
    parser.add_argument("--weights", default="yolo11n.pt", help="Startgewichten (standaard: yolo11n.pt, wordt gedownload).")
    parser.add_argument("--rotations", nargs="+", type=int, default=None, help="Rotatienummers (standaard: alle).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--threads", type=int, default=min(8, max(1, os.cpu_count() or 1)))
    parser.add_argument("--fraction", type=float, default=1.0,
                        help="Deel van de trainfoto's (enkel voor een snelle test; niet voor eindresultaten).")
    parser.add_argument("--resume", action="store_true",
                        help="Overgeslagen: afgeronde rotaties. Een onderbroken training gaat verder vanaf de laatste epoch.")
    parser.add_argument("--overwrite", action="store_true", help="Begin opnieuw en overschrijf resultaten en getrainde modellen.")
    parser.add_argument("--prepare-only", action="store_true", help="Enkel de YOLO-dataset opbouwen.")
    args = parser.parse_args()
    if args.resume and args.overwrite:
        parser.error("Kies --resume of --overwrite, niet beide.")
    if RESULTAAT_CSV.exists() and not (args.resume or args.overwrite or args.prepare_only):
        parser.error(f"{RESULTAAT_CSV} bestaat al. Gebruik --resume om verder te gaan of --overwrite om opnieuw te beginnen.")
    if not 0 < args.fraction <= 1:
        parser.error("--fraction moet tussen 0 en 1 liggen.")
    return args


def lees_splits():
    pad = ONDERZOEK / "splits" / "splits.csv"
    if not pad.exists():
        raise FileNotFoundError(f"Splitsingsbestand ontbreekt: {pad}")
    with pad.open(newline="", encoding="utf-8-sig") as bestand:
        rijen = list(csv.DictReader(bestand, delimiter=";"))
    kolommen = sorted((k for k in rijen[0] if k.startswith("rotatie_")), key=lambda k: int(k.split("_")[1]))
    return rijen, kolommen


def lees_boxes():
    with (DATASET / "boxes.csv").open(newline="", encoding="utf-8-sig") as bestand:
        return {r["file"].strip(): tuple(int(r[k]) for k in ("x_min", "y_min", "x_max", "y_max"))
                for r in csv.DictReader(bestand, delimiter=";")}


def bouw_dataset(rijen, rotatie_kolommen, klasse_index):
    """Maakt dataset/yolo/{images,labels} en per rotatie de lijsten en yaml-bestanden. Veilig om te herhalen."""
    boxes = lees_boxes()
    afbeeldingen, labels = YOLO_MAP / "images", YOLO_MAP / "labels"
    afbeeldingen.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    gemaakt = 0
    for rij in rijen:
        rel = rij["file"]
        if rel not in boxes:
            raise KeyError(f"Geen box voor {rel} in boxes.csv")
        bron = DATASET / rel
        doel = afbeeldingen / Path(rel).name
        if not doel.exists():
            try:
                os.link(bron, doel)
            except OSError:
                shutil.copy2(bron, doel)
        label = labels / (Path(rel).stem + ".txt")
        if not label.exists():
            with Image.open(bron) as foto:
                breedte, hoogte = foto.size
            x0, y0, x1, y1 = boxes[rel]
            x1, y1 = x1 + 1, y1 + 1  # boxes.csv bevat inclusieve pixelcoördinaten
            label.write_text(
                f"{klasse_index[rij['class_id']]} {(x0 + x1) / 2 / breedte:.6f} {(y0 + y1) / 2 / hoogte:.6f} "
                f"{(x1 - x0) / breedte:.6f} {(y1 - y0) / hoogte:.6f}\n", encoding="utf-8")
            gemaakt += 1

    klassen = list(klasse_index)
    for nummer, kolom in enumerate(rotatie_kolommen):
        map_rotatie = YOLO_MAP / f"rotatie_{nummer}"
        map_rotatie.mkdir(exist_ok=True)
        for naam in SETS:
            paden = [str(afbeeldingen / Path(r["file"]).name) for r in rijen if r[kolom] == naam]
            (map_rotatie / f"{naam}.txt").write_text("\n".join(paden) + "\n", encoding="utf-8")
        for naam in ("val", "test", "test_licht"):
            namen = "\n".join(f"  {i}: {k}" for i, k in enumerate(klassen))
            (map_rotatie / f"data_{naam}.yaml").write_text(
                f"path: {map_rotatie.as_posix()}\ntrain: train.txt\nval: {naam}.txt\nnames:\n{namen}\n", encoding="utf-8")
    log(f"YOLO-dataset klaar in {YOLO_MAP} ({len(rijen)} foto's, {gemaakt} nieuwe labels, {len(rotatie_kolommen)} rotaties)")


def lees_afgeronde_rotaties():
    if not RESULTAAT_CSV.exists():
        return [], set()
    with RESULTAAT_CSV.open(newline="", encoding="utf-8-sig") as bestand:
        rijen = list(csv.DictReader(bestand, delimiter=";"))
    sets_per_run = {}
    for rij in rijen:
        sets_per_run.setdefault((int(rij["rotatie"]), int(rij["seed"])), set()).add(rij["set"])
    klaar = {k for k, sets in sets_per_run.items() if sets >= {"val", "test", "test_licht"}}
    return [r for r in rijen if (int(r["rotatie"]), int(r["seed"])) in klaar], klaar


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    binnen = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    unie = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - binnen
    return binnen / unie if unie > 0 else 0.0


def meet_beeldniveau(model, paden, args, n_klassen, zak_per_klasse):
    """Per foto telt de box met de hoogste zekerheid: klasse (zoals bij classificatie) en locatie (IoU met de echte box)."""
    echt, voorspeld, iou_ok, geen = [], [], [], 0
    for pad in paden:
        label = (YOLO_MAP / "labels" / (Path(pad).stem + ".txt")).read_text().split()
        klasse = int(label[0])
        cx, cy, w, h = (float(v) for v in label[1:5])
        with Image.open(pad) as foto:
            breedte, hoogte = foto.size
        echte_box = ((cx - w / 2) * breedte, (cy - h / 2) * hoogte, (cx + w / 2) * breedte, (cy + h / 2) * hoogte)
        resultaat = model.predict(pad, imgsz=args.imgsz, conf=0.001, max_det=20, device="cpu", verbose=False)[0]
        echt.append(klasse)
        if len(resultaat.boxes) == 0:
            voorspeld.append(-1)
            iou_ok.append(False)
            geen += 1
            continue
        beste = int(resultaat.boxes.conf.argmax())
        voorspeld.append(int(resultaat.boxes.cls[beste]))
        iou_ok.append(iou(resultaat.boxes.xyxy[beste].tolist(), echte_box) >= 0.5)
    echt, voorspeld = np.array(echt), np.array(voorspeld)
    tp = np.bincount(echt[echt == voorspeld], minlength=n_klassen).astype(float)
    noemer = (np.bincount(echt, minlength=n_klassen) + np.bincount(voorspeld[voorspeld >= 0], minlength=n_klassen)).astype(float)
    geldig = noemer > 0
    zak = np.asarray(zak_per_klasse)
    zak_goed = (voorspeld >= 0) & (zak[np.clip(voorspeld, 0, None)] == zak[echt])
    return {
        "accuracy": float(np.mean(echt == voorspeld)),
        "macro_f1": float(np.mean(2 * tp[geldig] / noemer[geldig])),
        "zak_accuracy": float(np.mean(zak_goed)),
        "box_iou50": float(np.mean(iou_ok)),
        "geen_detectie": geen,
    }


def lees_trainverloop(run_map):
    pad = run_map / "results.csv"
    if not pad.exists():
        return 0, 0
    with pad.open(newline="", encoding="utf-8") as bestand:
        rijen = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(bestand)]
    if not rijen:
        return 0, 0
    scores = [0.1 * float(r["metrics/mAP50(B)"]) + 0.9 * float(r["metrics/mAP50-95(B)"]) for r in rijen]
    return len(rijen), int(np.argmax(scores)) + 1


def train_rotatie(args, rotatie, rijen, rotatie_kolom, klassen, zak_per_klasse, schrijver, resultaat_bestand):
    from ultralytics import YOLO
    from ultralytics.utils.downloads import attempt_download_asset

    gewichten = MODELLEN_MAP / Path(args.weights).name
    gewichten.parent.mkdir(parents=True, exist_ok=True)
    if not gewichten.exists():
        attempt_download_asset(str(gewichten))
    run_map = MODELLEN_MAP / f"rotatie_{rotatie}_seed_{args.seed}"
    laatste, beste = run_map / "weights" / "last.pt", run_map / "weights" / "best.pt"
    data = YOLO_MAP / f"rotatie_{rotatie}" / "data_val.yaml"
    train_args = dict(data=str(data), epochs=args.epochs, patience=args.patience, imgsz=args.imgsz, batch=args.batch,
                      device="cpu", workers=0, seed=args.seed, deterministic=False, plots=False, fraction=args.fraction,
                      project=str(MODELLEN_MAP), name=run_map.name, exist_ok=True, verbose=False)

    log(f"rotatie {rotatie}: start training ({args.weights}, imgsz {args.imgsz}, max {args.epochs} epochs)", status=True)
    afgerond = False
    if args.resume and laatste.exists():
        try:
            log(f"rotatie {rotatie}: hervat vanaf de laatste epoch")
            YOLO(str(laatste)).train(resume=True)
            afgerond = True
        except Exception as fout:
            if "nothing to resume" in str(fout):
                log(f"rotatie {rotatie}: training was al klaar, enkel nog evalueren")
                afgerond = True
            else:
                log(f"rotatie {rotatie}: hervatten mislukt ({type(fout).__name__}: {fout}); opnieuw beginnen")
    if not afgerond:
        YOLO(str(gewichten)).train(**train_args)

    epochs, beste_epoch = lees_trainverloop(run_map)
    model = YOLO(str(beste))
    grootte = beste.stat().st_size / 1e6
    for naam in ("val", "test", "test_licht"):
        yaml = YOLO_MAP / f"rotatie_{rotatie}" / f"data_{naam}.yaml"
        metrics = model.val(data=str(yaml), split="val", imgsz=args.imgsz, batch=args.batch, device="cpu", workers=0,
                            plots=False, verbose=False)
        paden = (YOLO_MAP / f"rotatie_{rotatie}" / f"{naam}.txt").read_text().split()
        beeld = meet_beeldniveau(model, paden, args, len(klassen), zak_per_klasse)
        rij = {
            "model": Path(args.weights).stem, "rotatie": rotatie, "seed": args.seed, "set": naam, "aantal": len(paden),
            "epochs": epochs, "beste_epoch": beste_epoch, "modelgrootte_mb": round(grootte, 2),
            "inferentie_ms": round(metrics.speed["inference"], 1),
            "map50": metrics.box.map50, "map50_95": metrics.box.map, "precision": metrics.box.mp, "recall": metrics.box.mr,
            **beeld,
        }
        schrijver.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rij.items()})
        resultaat_bestand.flush()
        log(f"rotatie {rotatie} {naam}: mAP50-95 {rij['map50_95']:.3f}, accuracy {beeld['accuracy']:.3f}")
    log(f"rotatie {rotatie} afgerond; beste epoch {beste_epoch}", status=True)


def main():
    args = parseer_argumenten()
    UITVOER.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        LOG_BESTAND.write_text("", encoding="utf-8")
    try:
        torch.set_num_threads(args.threads)
        rijen, rotatie_kolommen = lees_splits()
        klassen = sorted({r["class_id"] for r in rijen})
        klasse_index = {k: i for i, k in enumerate(klassen)}
        zakken = sorted({r["zakcategorie"] for r in rijen})
        zak_per_klasse = [0] * len(klassen)
        for r in rijen:
            zak_per_klasse[klasse_index[r["class_id"]]] = zakken.index(r["zakcategorie"])

        bouw_dataset(rijen, rotatie_kolommen, klasse_index)
        if args.prepare_only:
            return
        rotaties = args.rotations if args.rotations is not None else list(range(len(rotatie_kolommen)))
        fout = [r for r in rotaties if not 0 <= r < len(rotatie_kolommen)]
        if fout:
            raise ValueError(f"Ongeldige rotatienummers {fout}; beschikbaar: 0-{len(rotatie_kolommen) - 1}.")

        behouden, klaar = lees_afgeronde_rotaties() if args.resume else ([], set())
        if args.resume:
            log(f"Hervat: {len(klaar)} afgeronde rotaties gevonden in {RESULTAAT_CSV.name}.", status=True)
        RESULTATEN.mkdir(parents=True, exist_ok=True)
        with RESULTAAT_CSV.open("w", newline="", encoding="utf-8") as bestand:
            schrijver = csv.DictWriter(bestand, fieldnames=RESULTAAT_KOLOMMEN, delimiter=";")
            schrijver.writeheader()
            schrijver.writerows(behouden)
            bestand.flush()
            for rotatie in rotaties:
                if (rotatie, args.seed) in klaar:
                    log(f"rotatie {rotatie} al klaar, overgeslagen")
                    continue
                train_rotatie(args, rotatie, rijen, rotatie_kolommen[rotatie], klassen, zak_per_klasse, schrijver, bestand)
        log(f"Alle {len(rotaties)} rotaties afgerond. Resultaten: {RESULTAAT_CSV}", status=True)
    except Exception as fout:
        log(f"FOUT: {type(fout).__name__}: {fout}", status=True)
        raise


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
