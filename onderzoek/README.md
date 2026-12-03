# Onderzoekslog

Doel: elke stap van het onderzoek bijhouden zodat dit later de basis vormt voor het methodologiehoofdstuk.
Per stap noteren we wat er effectief gebeurd is (keuzes, aantallen, problemen, afwijkingen van het plan).

Structuur:

- `datasetCollection/` : opnametool, ruwe foto's (`raw_brood/`), `classes.csv` en `prepare_dataset.py`
- `dataset/` : gegenereerde dataset (niet in git)

## Overzicht

| # | Stap | Status |
|---|------|--------|
| 0 | Dataverzameling (GoPro, Delhaize Ledeberg) | klaar |
| 1 | Opschonen, hernoemen en croppen | klaar |
| 2 | Maskers en bounding boxes (brood vs. achtergrond) | open |
| 3 | Datasetsplitsing (blokken, licht apart) | open |
| 4 | Gesimuleerde occlusie-testset | open |
| 5 | Baseline en achtergrondvarianten | open |
| 6 | Training classificatiemodellen | open |
| 7 | Training YOLO (detectie) | open |
| 8 | Evaluatie (normaal, licht, occlusie) | open |
| 9 | Proof of Concept | open |

## Stap 0: Dataverzameling

Wat gebeurd is:

- Ik ben naar Delhaize Ledeberg geweest heb daar ongeveer 2400 fotos getrokken van brood. Valt allemaal te lezen in methodologie. Gaat nog meer beschreven worden. Enkele problemen van toen. Moest altijd met handschoenen werken. Foto's van occlusie daarom niet representatief -> Geen foto's getrokken voor occlusie. Er waren ook minder broden beschikbaar als verwacht. Hierdoor zijn er minder foto's per brood dan bekeken op literatuurstudie. FOto's staan allemaal verzameld in datasetCollection/raw_brood.

## Stap 1: Opschonen, hernoemen en croppen

Script: `datasetCollection/prepare_dataset.py build`. Input: `raw_brood/` + `classes.csv`. Output: `dataset/clean/` + `dataset/manifest.csv`.

Geplande aanpak: `raw_brood` blijft onaangeroerd; foto's worden gecropt op de bruikbare strook (GoPro-frames van 1920x1080 hebben zwarte balken), hernoemd naar `<class_id>_<conditie>_<nnn>.jpg` en gekoppeld aan een klasse en zakcategorie via `classes.csv`. Opnamefouten worden gecorrigeerd en klassen met dezelfde `class_id` samengevoegd.

Wat gebeurd is:

- Deze stap is om de ruwheid van de raw_brood foto's aan te pakken en gemaakte fouten bij collectie te fixen. Eerst en vooral heb ik het bestand classes.csv gemaakt daar staan alle juiste klassen met hun broodzakcategorie en naam. Ook had ik bvb. bij "Brood_100_volkorencarre_brood" per ongeluk foto's genomen in de lichtklasse die bij schoon moesten staan.
De foto's die genomen werden met de gopro waren ook in een landschap formaat terwijl de foto's er in portret inzaten. Dit wordt allemaal opgelost in prepare_dataset.py. Hij zet de foto's dan allemaal proper in dataset/clean. Daar kunnen we dan aan effectieve preprocessing beginnen. (aantal klassen, aantal foto's per conditie, gecorrigeerde opnamefouten, samengevoegde klassen, zakcategorieën)

## Stap 2: Maskers en bounding boxes

Doel: het brood afbakenen. Levert een masker en een bounding box per foto op.
Gebruik: YOLO-labels, strakke crop en de achtergrondvarianten uit stap 5.

Geplande aanpak: automatisch voorlabelen (SAM of FastSAM) en steekproefsgewijs nakijken.

Wat gebeurd is:

- TODO

## Stap 3: Datasetsplitsing

Geplande aanpak: 70/15/15 per klasse, in aaneengesloten blokken van opeenvolgende foto's (geen exemplaar-ID beschikbaar, opeenvolgende foto's zijn bijna-duplicaten). Lichtfoto's blijven volledig buiten train en validatie. Meerdere blokrotaties voor betrouwbaarheid. Beperking: dezelfde fysieke broden in train en test, dus resultaten zijn een bovengrens.

Wat gebeurd is:

- TODO

## Stap 4: Gesimuleerde occlusie-testset

Geplande aanpak: enkel op de testset, vaste seed, 3 niveaus (ca. 10/25/40 % bedekking), opgeslagen als vaste beelden. Realistische bedekking via uitgeknipte handen; tijdens training een andere techniek (random erasing) zodat train en test niet dezelfde bedekking gebruiken.

Wat gebeurd is:

- TODO

## Stap 5: Baseline en achtergrondvarianten

Geplande aanpak: snelle baseline (MobileNet) op drie achtergrondvarianten (volledige strook, strakke crop, brood met neutrale achtergrond) plus een controle waarbij enkel de achtergrond overblijft, om te testen of het model de tray in plaats van het brood leert.

Wat gebeurd is:

- TODO

## Stap 6: Training classificatiemodellen

Geplande aanpak: MobileNetV3, DenseNet-121 en VGG-16 (ImageNet-gewichten), elk met bevroren backbone, gedeeltelijke en volledige fine-tuning. Augmentatie enkel op train. Meerdere seeds/blokrotaties.

Wat gebeurd is:

- TODO

## Stap 7: Training YOLO

Geplande aanpak: YOLO (Ultralytics) met de boxes uit stap 2, op dezelfde splitsing als de classificatie.

Wat gebeurd is:

- TODO

## Stap 8: Evaluatie

Geplande aanpak: accuracy, macro-precision/recall/F1, confusion matrix, top-3, mAP (YOLO), inferentietijd en modelgrootte. Per conditie (normaal, licht, occlusie) en op twee niveaus (broodsoort, zakcategorie).

Wat gebeurd is:

- TODO

## Stap 9: Proof of Concept

Geplande aanpak: beste model in een eenvoudige camera-applicatie die de zakcategorie toont.

Wat gebeurd is:

- TODO

## Beperkingen en afwijkingen

- Geen nieuwe opnames: aantal foto's hangt af van de beschikbaarheid van de broden.
- Geen exemplaar-ID: split per blok i.p.v. per fysiek brood.
- Occlusie volledig gesimuleerd (geen echte occlusiefoto's).
- TODO
