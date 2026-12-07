"""Train classificatiemodellen voor stap 6, uitsluitend op CPU.

Start vanuit eender welke map met:
    python onderzoek/train_stap6.py
"""

import argparse
import csv
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


ONDERZOEK = Path(__file__).resolve().parent
DATASET = ONDERZOEK / "dataset"
RESULTATEN = ONDERZOEK / "resultaten"
MODELLEN_MAP = ONDERZOEK / "modellen" / "stap6"
UITVOER = ONDERZOEK / "uitvoer"
RESULTAAT_CSV = RESULTATEN / "stap6_classificatie.csv"
STATUS_BESTAND = UITVOER / "stap6_status.txt"
LOG_BESTAND = UITVOER / "stap6.log"

MODEL_NAMEN = ("mobilenet_v3_large", "densenet121", "vgg16")
NIVEAUS = ("frozen", "partial", "full")
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
RESULTAAT_KOLOMMEN = (
    "variant", "model", "fine_tuning", "rotatie", "seed", "set", "aantal",
    "beste_epoch", "accuracy", "macro_precision", "macro_recall", "macro_f1",
    "top3", "zak_accuracy",
)


class FotoDataset(Dataset):
    def __init__(self, rijen, beeldmap, klasse_index, transform):
        self.rijen = rijen
        self.beeldmap = beeldmap
        self.klasse_index = klasse_index
        self.transform = transform

    def __len__(self):
        return len(self.rijen)

    def __getitem__(self, index):
        rij = self.rijen[index]
        relatief = Path(*rij["file"].split("/")[1:])
        pad = self.beeldmap / relatief
        with Image.open(pad) as foto:
            beeld = foto.convert("RGB")
        return self.transform(beeld), self.klasse_index[rij["class_id"]]


class Reporter:
    def __init__(self, bewaar_log=False):
        UITVOER.mkdir(parents=True, exist_ok=True)
        if not bewaar_log:
            LOG_BESTAND.write_text("", encoding="utf-8")

    def log(self, tekst, status=False):
        regel = f"[{time.strftime('%H:%M:%S')}] {tekst}"
        print(regel, flush=True)
        with LOG_BESTAND.open("a", encoding="utf-8") as bestand:
            bestand.write(regel + "\n")
        if status:
            STATUS_BESTAND.write_text(regel + "\n", encoding="utf-8")


def parseer_argumenten():
    parser = argparse.ArgumentParser(description="Train stap-6-classificatiemodellen op de CPU.")
    parser.add_argument("--variant", choices=("neutraal", "strak", "volledig"), default="neutraal",
                        help="Beeldvariant uit stap 5 (standaard: neutraal).")
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMEN, default=list(MODEL_NAMEN),
                        help="Een of meer modelarchitecturen.")
    parser.add_argument("--levels", nargs="+", choices=NIVEAUS, default=list(NIVEAUS),
                        help="Fine-tuningniveaus: bevroren, gedeeltelijk of volledig.")
    parser.add_argument("--rotations", nargs="+", type=int, default=None,
                        help="Rotatienummers (standaard: alle rotaties in splits.csv).")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0],
                        help="Een of meer random seeds (standaard: 0).")
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=min(8, max(1, os.cpu_count() or 1)))
    parser.add_argument("--no-pretrained", action="store_true",
                        help="Geen ImageNet-gewichten laden (voor offline test; niet voor eindresultaten).")
    parser.add_argument("--resume", action="store_true",
                        help="Ga verder in het bestaande resultatenbestand: afgeronde runs worden overgeslagen, "
                             "een onvolledige run (gestopt tijdens het trainen) wordt opnieuw gedaan.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Begin helemaal opnieuw en overschrijf het bestaande resultatenbestand.")
    parser.add_argument("--save-checkpoints", action="store_true",
                        help="Bewaar beste validatiecheckpoint per run; vereist veel schijfruimte, vooral voor VGG-16.")
    args = parser.parse_args()
    if args.max_epochs < 1 or args.patience < 1 or args.batch_size < 1 or args.threads < 1:
        parser.error("--max-epochs, --patience, --batch-size en --threads moeten minstens 1 zijn.")
    if not args.seeds:
        parser.error("Geef minstens één seed op.")
    if args.resume and args.overwrite:
        parser.error("Kies --resume of --overwrite, niet beide.")
    if RESULTAAT_CSV.exists() and not (args.resume or args.overwrite):
        parser.error(f"{RESULTAAT_CSV} bestaat al. Gebruik --resume om verder te gaan of --overwrite om opnieuw te beginnen.")
    return args


def lees_afgeronde_runs():
    """Geeft (rijen van volledig afgeronde runs, sleutels van die runs). Een run is af als val, test en test_licht erin staan."""
    if not RESULTAAT_CSV.exists():
        return [], set()
    with RESULTAAT_CSV.open(newline="", encoding="utf-8-sig") as bestand:
        rijen = list(csv.DictReader(bestand, delimiter=";"))

    def sleutel(rij):
        return (rij["variant"], rij["model"], rij["fine_tuning"], int(rij["rotatie"]), int(rij["seed"]))

    sets_per_run = {}
    for rij in rijen:
        sets_per_run.setdefault(sleutel(rij), set()).add(rij["set"])
    klaar = {k for k, sets in sets_per_run.items() if sets >= {"val", "test", "test_licht"}}
    return [rij for rij in rijen if sleutel(rij) in klaar], klaar


def lees_splits():
    pad = ONDERZOEK / "splits" / "splits.csv"
    if not pad.exists():
        raise FileNotFoundError(f"Splitsingsbestand ontbreekt: {pad}")
    with pad.open(newline="", encoding="utf-8-sig") as bestand:
        rijen = list(csv.DictReader(bestand, delimiter=";"))
    if not rijen:
        raise ValueError(f"Splitsingsbestand bevat geen foto's: {pad}")
    rotatie_kolommen = sorted(
        (kolom for kolom in rijen[0] if kolom.startswith("rotatie_")),
        key=lambda kolom: int(kolom.split("_")[1]),
    )
    if not rotatie_kolommen:
        raise ValueError("Geen rotatiekolommen gevonden in splits.csv.")
    return rijen, rotatie_kolommen


def bouw_model(naam, n_klassen, pretrained):
    if naam == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, n_klassen)
    elif naam == "densenet121":
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        model = models.densenet121(weights=weights)
        model.classifier = nn.Linear(model.classifier.in_features, n_klassen)
    else:
        weights = models.VGG16_Weights.DEFAULT if pretrained else None
        model = models.vgg16(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, n_klassen)
    return model


def stel_fine_tuning_in(model, model_naam, niveau):
    for parameter in model.parameters():
        parameter.requires_grad = False

    for parameter in model.classifier.parameters():
        parameter.requires_grad = True

    if niveau == "partial":
        if model_naam == "mobilenet_v3_large":
            trainbare_lagen = model.features[-3:]
        elif model_naam == "densenet121":
            trainbare_lagen = (model.features.denseblock4, model.features.norm5)
        else:
            trainbare_lagen = (model.features[24:],)
        for laag in trainbare_lagen:
            for parameter in laag.parameters():
                parameter.requires_grad = True
    elif niveau == "full":
        for parameter in model.parameters():
            parameter.requires_grad = True


def zet_trainmodus(model, model_naam, niveau):
    model.train()
    if niveau == "frozen":
        model.features.eval()
    elif niveau == "partial":
        model.features.eval()
        if model_naam == "mobilenet_v3_large":
            trainbare_lagen = model.features[-3:]
        elif model_naam == "densenet121":
            trainbare_lagen = (model.features.denseblock4, model.features.norm5)
        else:
            trainbare_lagen = (model.features[24:],)
        for laag in trainbare_lagen:
            laag.train()


def maak_transform(augmentatie):
    stappen = []
    if augmentatie:
        stappen.extend((
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
        ))
    stappen.extend((transforms.ToTensor(), transforms.Normalize(IMAGE_MEAN, IMAGE_STD)))
    if augmentatie:
        stappen.append(transforms.RandomErasing(p=0.15, scale=(0.02, 0.12), value=0))
    return transforms.Compose(stappen)


def maak_lader(rijen, beeldmap, klasse_index, transform, batch_size, shuffle, seed):
    dataset = FotoDataset(rijen, beeldmap, klasse_index, transform)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=generator if shuffle else None,
    )


def bereken_metrics(model, loader, n_klassen, zak_per_klasse):
    model.eval()
    echt, voorspeld, top3 = [], [], []
    with torch.inference_mode():
        for beelden, labels in loader:
            logits = model(beelden)
            echt.extend(labels.numpy().tolist())
            voorspeld.extend(logits.argmax(dim=1).numpy().tolist())
            top3.extend(logits.topk(min(3, n_klassen), dim=1).indices.numpy().tolist())

    echt = np.asarray(echt, dtype=np.int64)
    voorspeld = np.asarray(voorspeld, dtype=np.int64)
    matrix = np.zeros((n_klassen, n_klassen), dtype=np.int64)
    np.add.at(matrix, (echt, voorspeld), 1)
    tp = np.diag(matrix).astype(np.float64)
    precisie_noemer = matrix.sum(axis=0)
    recall_noemer = matrix.sum(axis=1)
    precisie = np.divide(tp, precisie_noemer, out=np.zeros_like(tp), where=precisie_noemer > 0)
    recall = np.divide(tp, recall_noemer, out=np.zeros_like(tp), where=recall_noemer > 0)
    f1 = np.divide(2 * precisie * recall, precisie + recall,
                   out=np.zeros_like(tp), where=(precisie + recall) > 0)
    top3_score = np.mean([label in kandidaten for label, kandidaten in zip(echt, top3)])
    zak_per_klasse = np.asarray(zak_per_klasse)
    return {
        "accuracy": float(np.mean(echt == voorspeld)),
        "macro_precision": float(np.mean(precisie)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "top3": float(top3_score),
        "zak_accuracy": float(np.mean(zak_per_klasse[echt] == zak_per_klasse[voorspeld])),
    }


def train_een_run(args, reporter, model_naam, niveau, rotatie, seed, rijen,
                  rotatie_kolom, klasse_index, zak_per_klasse, taak_nummer, totaal_taken,
                  resultaat_schrijver, resultaat_bestand):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    indeling = {naam: [] for naam in ("train", "val", "test", "test_licht")}
    for rij in rijen:
        label = rij[rotatie_kolom]
        if label in indeling:
            indeling[label].append(rij)
    for naam in ("train", "val", "test", "test_licht"):
        if not indeling[naam]:
            raise ValueError(f"{rotatie_kolom} heeft geen foto's voor set '{naam}'.")

    beeldmap = DATASET / "varianten" / args.variant
    ontbrekend = [
        beeldmap / Path(*rij["file"].split("/")[1:])
        for naam in indeling
        for rij in indeling[naam]
        if not (beeldmap / Path(*rij["file"].split("/")[1:])).is_file()
    ]
    if ontbrekend:
        raise FileNotFoundError(f"{len(ontbrekend)} variantfoto's ontbreken, bijvoorbeeld: {ontbrekend[0]}")

    train_lader = maak_lader(indeling["train"], beeldmap, klasse_index, maak_transform(True),
                             args.batch_size, True, seed)
    val_lader = maak_lader(indeling["val"], beeldmap, klasse_index, maak_transform(False),
                           args.batch_size, False, seed)
    evaluatie_laders = {
        naam: maak_lader(indeling[naam], beeldmap, klasse_index, maak_transform(False),
                         args.batch_size, False, seed)
        for naam in ("val", "test", "test_licht")
    }

    model = bouw_model(model_naam, len(klasse_index), not args.no_pretrained).to("cpu")
    stel_fine_tuning_in(model, model_naam, niveau)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    lr = 1e-3 if niveau == "frozen" else 1e-4
    optimizer = torch.optim.Adam(parameters, lr=lr)
    beste_score, beste_epoch, beste_staat, geduld = -1.0, 0, None, 0
    batches_per_epoch = len(train_lader)
    reporter.log(
        f"taak {taak_nummer}/{totaal_taken}: {model_naam}/{niveau}, rotatie {rotatie}, seed {seed} "
        f"({len(indeling['train'])} train, {len(indeling['val'])} validatie)"
    )

    for epoch in range(1, args.max_epochs + 1):
        zet_trainmodus(model, model_naam, niveau)
        verlies_totaal = 0.0
        meld_elke = max(1, batches_per_epoch // 10)
        for batch_nummer, (beelden, labels) in enumerate(train_lader, start=1):
            optimizer.zero_grad(set_to_none=True)
            verlies = nn.functional.cross_entropy(model(beelden), labels)
            verlies.backward()
            optimizer.step()
            verlies_totaal += verlies.item()
            if batch_nummer == 1 or batch_nummer % meld_elke == 0 or batch_nummer == batches_per_epoch:
                reporter.log(
                    f"taak {taak_nummer}/{totaal_taken} | {model_naam}/{niveau} | "
                    f"rotatie {rotatie} seed {seed} | epoch {epoch}/{args.max_epochs} "
                    f"| batch {batch_nummer}/{batches_per_epoch}",
                    status=True,
                )

        val_metrics = bereken_metrics(model, val_lader, len(klasse_index), zak_per_klasse)
        val_score = val_metrics["accuracy"]
        reporter.log(
            f"epoch {epoch}/{args.max_epochs} klaar; train loss "
            f"{verlies_totaal / batches_per_epoch:.4f}, validatie accuracy {val_score:.4f}",
            status=True,
        )
        if val_score > beste_score:
            beste_score = val_score
            beste_epoch = epoch
            beste_staat = {naam: tensor.detach().clone() for naam, tensor in model.state_dict().items()}
            geduld = 0
        else:
            geduld += 1
            if geduld >= args.patience:
                reporter.log(f"early stopping na {epoch} epochs (beste epoch: {beste_epoch})")
                break

    if beste_staat is None:
        raise RuntimeError("Training eindigde zonder een geldig validatiecheckpoint.")
    model.load_state_dict(beste_staat)

    if args.save_checkpoints:
        doelmap = MODELLEN_MAP / args.variant / model_naam / niveau
        doelmap.mkdir(parents=True, exist_ok=True)
        checkpoint = doelmap / f"rotatie_{rotatie}_seed_{seed}.pt"
        torch.save({
            "model": model.state_dict(),
            "model_naam": model_naam,
            "fine_tuning": niveau,
            "variant": args.variant,
            "klassen": list(klasse_index),
            "rotatie": rotatie,
            "seed": seed,
            "beste_epoch": beste_epoch,
        }, checkpoint)
        reporter.log(f"checkpoint opgeslagen: {checkpoint}")

    for set_naam, loader in evaluatie_laders.items():
        metrics = bereken_metrics(model, loader, len(klasse_index), zak_per_klasse)
        resultaat = {
            "variant": args.variant,
            "model": model_naam,
            "fine_tuning": niveau,
            "rotatie": rotatie,
            "seed": seed,
            "set": set_naam,
            "aantal": len(indeling[set_naam]),
            "beste_epoch": beste_epoch,
            **metrics,
        }
        resultaat_schrijver.writerow(resultaat)
        resultaat_bestand.flush()
    reporter.log(f"taak {taak_nummer}/{totaal_taken} afgerond; beste epoch {beste_epoch}")


def main():
    args = parseer_argumenten()
    reporter = Reporter(bewaar_log=args.resume)
    try:
        torch.set_num_threads(args.threads)
        reporter.log(f"Training op CPU ({args.threads} PyTorch-threads); variant: {args.variant}", status=True)

        rijen, rotatie_kolommen = lees_splits()
        rotaties = args.rotations if args.rotations is not None else list(range(len(rotatie_kolommen)))
        ongeldige_rotaties = [rot for rot in rotaties if rot < 0 or rot >= len(rotatie_kolommen)]
        if ongeldige_rotaties:
            raise ValueError(f"Ongeldige rotatienummers {ongeldige_rotaties}; beschikbaar: 0-{len(rotatie_kolommen) - 1}.")

        klassen = sorted({rij["class_id"] for rij in rijen})
        klasse_index = {klasse: index for index, klasse in enumerate(klassen)}
        zakken = sorted({rij["zakcategorie"] for rij in rijen})
        zak_index = {categorie: index for index, categorie in enumerate(zakken)}
        zak_per_klasse = [0] * len(klassen)
        for rij in rijen:
            zak_per_klasse[klasse_index[rij["class_id"]]] = zak_index[rij["zakcategorie"]]

        totaal_taken = len(args.models) * len(args.levels) * len(rotaties) * len(args.seeds)
        RESULTATEN.mkdir(parents=True, exist_ok=True)
        behouden, klaar = lees_afgeronde_runs() if args.resume else ([], set())
        if args.resume:
            reporter.log(f"Hervat: {len(klaar)} afgeronde runs gevonden in {RESULTAAT_CSV.name}.", status=True)
        with RESULTAAT_CSV.open("w", newline="", encoding="utf-8") as resultaat_bestand:
            schrijver = csv.DictWriter(resultaat_bestand, fieldnames=RESULTAAT_KOLOMMEN, delimiter=";")
            schrijver.writeheader()
            schrijver.writerows(behouden)
            resultaat_bestand.flush()
            taak_nummer = 0
            for model_naam in args.models:
                for niveau in args.levels:
                    for rotatie in rotaties:
                        for seed in args.seeds:
                            taak_nummer += 1
                            if (args.variant, model_naam, niveau, rotatie, seed) in klaar:
                                reporter.log(f"taak {taak_nummer}/{totaal_taken}: {model_naam}/{niveau}, "
                                             f"rotatie {rotatie}, seed {seed} al klaar, overgeslagen")
                                continue
                            train_een_run(
                                args, reporter, model_naam, niveau, rotatie, seed, rijen,
                                rotatie_kolommen[rotatie], klasse_index, zak_per_klasse,
                                taak_nummer, totaal_taken, schrijver, resultaat_bestand,
                            )

        reporter.log(f"Alle {totaal_taken} trainingen afgerond. Resultaten: {RESULTAAT_CSV}", status=True)
    except Exception as fout:
        reporter.log(f"FOUT: {type(fout).__name__}: {fout}", status=True)
        raise


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
