# Onderzoekslog

Doel: elke stap van het onderzoek bijhouden zodat dit later de basis vormt voor het methodologiehoofdstuk.
Per stap noteren we wat er effectief gebeurd is (keuzes, aantallen, problemen, afwijkingen van het plan).

Structuur:

- `datasetCollection/` : opnametool, ruwe foto's (`raw_brood/`), `classes.csv` en de scripts voor stap 1 en 2
- `dataset/` : gegenereerde dataset (niet in git, behalve `boxes.csv`)
- `notebooks/` : notebooks per stap (vanaf stap 3)
- `splits/` : de vaste train/validatie/test-splitsing (wel in git)

## Overzicht

| # | Stap | Status |
|---|------|--------|
| 0 | Dataverzameling (GoPro, Delhaize Ledeberg) | klaar |
| 1 | Opschonen, hernoemen en croppen | klaar |
| 2 | Maskers en bounding boxes (brood vs. achtergrond) | klaar |
| 3 | Datasetsplitsing (blokken, licht apart) | klaar |
| 4 | Gesimuleerde occlusie-testset | open |
| 5 | Baseline en achtergrondvarianten | open |
| 6 | Training classificatiemodellen | bezig (VGG-16 nog niet af) |
| 7 | Training YOLO (detectie) | script klaar, run nog te doen |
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

Scripts: `datasetCollection/maak_maskers.py` (automatisch), `datasetCollection/corrigeer_maskers.py` (correcties en opschonen) en `datasetCollection/controleer_maskers.py` (controle). Output: `dataset/masks/`, `dataset/boxes.csv` (staat wel in git) en `dataset/controle/` (overlays en overzichtsbladen).

Wat gebeurd is:

- Automatisch: de blauwe tray wordt via kleur (Lab, met HSV als terugval) weggehaald, wat overblijft binnen de tray is een grove box rond het brood. Die box gaat als prompt naar MobileSAM, dat het masker maakt. Elk masker doorloopt automatische controles (aandeel tray in het masker, ligging binnen de tray, grootte). 2338 maskers gemaakt, 84 (3,6%) automatisch gemarkeerd.
- Nakijken: de 84 gemarkeerde overlays zijn één voor één bekeken. Resultaat per foto staat in `datasetCollection/controle_beoordeling.csv` (oordeel + opmerking): 9 goed, 7 goed met opmerking (schaduw of gaatjes), 7 te verwijderen en 61 opnieuw te doen.
- Verwijderd (7): 4 foto's met een glitch tijdens het nemen en 3 met een hand voor de camera. Ze staan nu in `dataset/uitgesloten/` en zijn uit `manifest.csv` en `boxes.csv` gehaald (`raw_brood` is onaangeroerd). Wie `prepare_dataset.py build` opnieuw draait, krijgt ze terug en moet ze opnieuw uitsluiten.
- Opnieuw (61): de automatische grove box viel bij deze foto's op de houten rand of een deel van het brood (vooral broden tegen de rand van de tray). Voor deze foto's heb ik de box handmatig bepaald (`handmatige_boxes.csv`) en MobileSAM er opnieuw een masker van laten maken. Alle nieuwe overlays zijn bekeken en kloppen.
- Kleine gaatjes in maskers van de "goed met opmerking"-foto's zijn opgevuld. Schaduw die soms mee in het masker zit is bewust niet gecorrigeerd (beperkt).
- Opschonen: SAM nam bij ongeveer twee derde van de maskers kleine kruimels of uitsteeksels naast het brood mee. Alle maskers zijn daarom automatisch opgeschoond (enkel het brood behouden, smalle uitsteeksels weg, gaatjes opgevuld).
- Tweede controle: `controleer_maskers.py` berekent per masker enkele kenmerken (grootte t.o.v. de klasse, vorm, tray in het masker, brood buiten het masker) en sorteert de maskers van meest naar minst verdacht (`dataset/controle/verdacht.csv` met bladen `verdacht_<n>.jpg`). Bovendien staan alle foto's per klasse en conditie met maskeromtrek op `dataset/controle/overzicht/`. De 144 meest verdachte maskers zijn bekeken: 16 klopten niet (deel van het brood mist, rafelige rand, uitsteeksel) en zijn opnieuw gemaakt met een handmatige box; vanaf rang 49 waren de maskers in orde.
- Eén foto (`briek_meergranenbrood_800_occlusie_001`) was per ongeluk als occlusie opgenomen en is herlabeld naar licht (`..._licht_020`, ook in `HERLABELS` in `prepare_dataset.py`). Er zijn dus geen echte occlusiefoto's in de dataset.
- Eindresultaat: 11 foto's verwijderd (7 na het nakijken van de gemarkeerde foto's, 4 extra met een hand of handschoen in beeld uit de tweede controle), 77 maskers handmatig opnieuw gemaakt. Daarna zijn alle foto's via de overzichtsbladen nog eens nagekeken en in orde bevonden. De dataset bevat nu 2327 foto's (1567 schoon, 760 licht), 2327 maskers en 2327 boxes.

## Stap 3: Datasetsplitsing

Geplande aanpak: 70/15/15 per klasse, in aaneengesloten blokken van opeenvolgende foto's (geen exemplaar-ID beschikbaar, opeenvolgende foto's zijn bijna-duplicaten). Lichtfoto's blijven volledig buiten train en validatie. Meerdere blokrotaties voor betrouwbaarheid. Beperking: dezelfde fysieke broden in train en test, dus resultaten zijn een bovengrens.

Notebook: `notebooks/03_datasetsplitsing.ipynb` (stap voor stap, met visualisatie en automatische controles). Output: `splits/splits.csv` (staat wel in git, met een kolom `rotatie_0` t.e.m. `rotatie_4`).

Wat gebeurd is:

- Parameters: 15% test, 15% validatie, 5 rotaties, geen buffer. Er is geen toeval (blokken liggen vast), dus geen seed.
- Per klasse zijn de schone foto's in opnamevolgorde verdeeld: één aaneengesloten testblok, één aaneengesloten validatieblok direct erna (bij de laatste rotatie ervoor) en de rest train. Rotatie `r` schuift het testblok gelijkmatig door de klasse.
- Alle 760 lichtfoto's zijn in elke rotatie `test_licht`: nooit in train of validatie.
- Per rotatie: train 1091, validatie 238, test 238 en test_licht 760 foto's (dus 69,6/15,2/15,2% van de schone foto's). In elke rotatie komen alle 35 klassen in train, validatie en test voor.
- De testblokken van de 5 rotaties dekken samen 76% van de schone foto's.
- Automatische controles in de notebook (volledigheid, aaneengesloten blokken, geen lichtfoto buiten `test_licht`, aandelen, masker en box aanwezig) zijn geslaagd.
- De klasse `carre_rustiek_bruin_800` heeft 100 schone foto's (twee samengevoegde opnamemappen) en weegt dus zwaarder mee dan de andere klassen (30 tot 51).

## Stap 4: Gesimuleerde occlusie-testset

Geplande aanpak: enkel op de testset, vaste seed, 3 niveaus (ca. 10/25/40 % bedekking), opgeslagen als vaste beelden. Realistische bedekking via uitgeknipte handen; tijdens training een andere techniek (random erasing) zodat train en test niet dezelfde bedekking gebruiken.

Wat gebeurd is:

- Bewust uitgesteld: de occlusie-testset is pas nodig bij de evaluatie (stap 8), dus stap 5 en de training gaan eerst. Stap 4 wordt gemaakt voor de evaluatie, met de splitsing uit stap 3 (die ligt vast).

## Stap 5: Baseline en achtergrondvarianten

Geplande aanpak: snelle baseline (MobileNet) op drie achtergrondvarianten (volledige strook, strakke crop, brood met neutrale achtergrond) plus een controle waarbij enkel de achtergrond overblijft, om te testen of het model de tray in plaats van het brood leert.

Notebooks: `notebooks/05a_achtergrondvarianten.ipynb` (beelden maken) en `notebooks/05b_baseline.ipynb` (trainen en meten). Beide samen starten op de achtergrond: `powershell -ExecutionPolicy Bypass -File start_stap5.ps1` (voortgang in `uitvoer/status.txt` en `uitvoer/stap5.log`, uitgevoerde notebooks in `uitvoer/`). Resultaten: `resultaten/stap5_baseline.csv`, `stap5_baseline.png` en `stap5_confusion_matrix.png`.

Ontwerpkeuzes:

- Alle varianten zijn 224×224 met middengrijs (128) als opvulling; de langste zijde wordt 224 en de rest wordt aangevuld, zodat de vorm van het brood niet vervormd wordt.
- `volledig`: de hele foto. `strak`: box plus 10% marge. `neutraal`: dezelfde uitsnede maar alles buiten het (3 px vergrote) masker grijs. `controle`: de hele foto met de box (plus 10%) grijs, dus zonder brood. De box wordt gevuld en niet het masker, anders blijft het silhouet van het brood zichtbaar. Beperking: de grootte van het grijze gat verraadt iets over het brood.
- Baseline naar oefening 4 van hoofdstuk 14: MobileNetV2 met ImageNet-gewichten, bevroren basis, dropout 0.4, Adam (lr 0.001), batch 32, early stopping (patience 3) op validatie-accuracy. Uitgevoerd in PyTorch in plaats van Keras. Zonder augmentatie en met bevroren basis worden de kenmerken één keer berekend en wordt enkel de kop getraind (dezelfde uitkomst, veel sneller).
- Alle varianten en alle 5 rotaties gebruiken dezelfde splitsing, seed en hyperparameters. Gemeten op `test` (schoon) en `test_licht`.

Wat gebeurd is:

- Eerste volledige run (CPU, 5 rotaties, gemiddelde accuracy op `test` / `test_licht`): volledig 96,5% / 70,4%, strak 95,5% / 85,4%, neutraal 95,3% / 88,0%, controle (zonder brood) 76,4% / 40,5%. Kans: 2,9%.
- Lezing: de controle haalt ver boven de kans, dus de achtergrond (tray, resten op de tray, grootte van het grijze gat) bevat klasse-informatie. Foto's van dezelfde klasse zijn na elkaar opgenomen, dus ook de testblokken delen die achtergrond met train. Op `test` maakt het weinig uit welke variant je neemt, maar op `test_licht` doen `strak` en vooral `neutraal` het duidelijk beter dan `volledig`: een model dat de achtergrond meeleert generaliseert slechter naar andere belichting. Voor de verdere training liggen `strak` of `neutraal` voor de hand.
- Nog te bevestigen op de thuislaptop (kleine afwijkingen door hardware mogelijk).

## Stap 6: Training classificatiemodellen

Geplande aanpak: MobileNetV3, DenseNet-121 en VGG-16 (ImageNet-gewichten), elk met bevroren backbone, gedeeltelijke en volledige fine-tuning. Augmentatie enkel op train. Meerdere seeds/blokrotaties.

Script: `train_stap6.py`. Start vanuit de repository-root met `python onderzoek/train_stap6.py` (of vanuit `onderzoek/` met `python train_stap6.py`). Het script gebruikt alleen de CPU en standaard de `neutraal`-beelden uit stap 5, alle vijf rotaties en seed 0. De ImageNet-gewichten worden bij de eerste run gedownload. Resultaten worden per run weggeschreven naar `resultaten/stap6_classificatie.csv`; epoch- en batchvoortgang staat in de terminal en `uitvoer/stap6.log`, met de actuele status in `uitvoer/stap6_status.txt`.

Voor een korte test kan je bijvoorbeeld één model, niveau en rotatie draaien: `python onderzoek/train_stap6.py --models mobilenet_v3_large --levels frozen --rotations 0 --seeds 0 --max-epochs 1 --no-pretrained`. Kies meerdere seeds met `--seeds 0 1 2`, een andere variant met `--variant strak` of `--variant volledig`, of beperk de PyTorch-threads met `--threads 4`. Checkpoints worden standaard niet bewaard; voeg `--save-checkpoints` toe om de beste validatiegewichten per run onder `modellen/stap6/` op te slaan (vooral VGG-16 vraagt dan veel schijfruimte).

Een bestaand resultatenbestand wordt niet meer overschreven: gebruik `--resume` om verder te gaan (afgeronde runs worden overgeslagen, een onvolledige run begint opnieuw) of `--overwrite` om helemaal opnieuw te beginnen.

Fine-tuningniveaus: `frozen` = alleen de nieuwe uitvoerlaag (classifier) wordt getraind, de hele rest van het ImageNet-model blijft vast (lr 1e-3); `partial` = de classifier plus de laatste blokken van het model (MobileNetV3: laatste 3 lagen, DenseNet-121: denseblock4 en norm5, VGG-16: laatste convolutielagen vanaf laag 24) worden getraind (lr 1e-4); `full` = alle lagen worden getraind (lr 1e-4). Training: batch 8, maximaal 30 epochs, early stopping (patience 5) op validatie-accuracy, augmentatie enkel op train (spiegelen, rotatie 10°, kleurvariatie, random erasing).

Wat gebeurd is:

- Eerste run (thuislaptop, CPU, `neutraal`, seed 0, 5 rotaties): 33 van de 45 runs afgerond. MobileNetV3-Large en DenseNet-121 zijn volledig klaar (frozen, partial en full), VGG-16 frozen voor rotatie 0 t.e.m. 2. De run is onderbroken tijdens VGG-16 frozen rotatie 3 (geen foutmelding in de log, waarschijnlijk een afgesloten sessie). Checkpoints werden niet bewaard.
- Gemiddelde accuracy over de rotaties op `test` / `test_licht`: MobileNetV3 frozen 96,3% / 84,8%, partial 96,5% / 90,2%, full 98,2% / 77,3%; DenseNet-121 frozen 95,2% / 84,6%, partial 97,1% / 87,5%, full 98,2% / 81,2%; VGG-16 frozen (3 rotaties) 79,3% / 68,9%. Ter vergelijking: de baseline van stap 5 haalde 95,3% / 88,0%.
- Lezing: meer fine-tunen geeft de hoogste score op `test` maar een lagere op `test_licht` (het model past zich sterker aan de omstandigheden van de trainfoto's aan); `partial` is de beste afweging. VGG-16 presteert duidelijk slechter, mogelijk omdat lr 1e-3 met Adam te hoog is voor zijn grote classifier. Eén seed, dus verschillen van 1-2% liggen binnen de spreiding tussen rotaties (1-5%).
- Verdergaan: `python train_stap6.py --models vgg16 --resume` doet enkel de resterende VGG-16-runs. De resultaten van de rest blijven behouden.

## Stap 7: Training YOLO

Geplande aanpak: YOLO (Ultralytics) met de boxes uit stap 2, op dezelfde splitsing als de classificatie.

Script: `train_stap7.py` (CPU, `yolo11n.pt` als startgewichten, wordt bij de eerste run gedownload). Het bouwt `dataset/yolo/` op uit `dataset/clean/`, `dataset/boxes.csv` en `splits/splits.csv`: één label per foto (klasse + box van het brood, de volledige foto als invoer), harde links in plaats van kopieën, en per rotatie een lijst per set. Per rotatie wordt getraind op `train` (max 30 epochs, patience 8, imgsz 416, batch 16, standaard Ultralytics-augmentatie), de beste epoch gekozen op `val` en gemeten op `val`, `test` en `test_licht`. Resultaten: `resultaten/stap7_yolo.csv` (mAP50, mAP50-95, precision, recall, inferentietijd, modelgrootte) plus maten op beeldniveau die vergelijkbaar zijn met stap 6: accuracy, macro-F1 en zakcategorie-accuracy op basis van de box met de hoogste zekerheid, en het aandeel foto's waarvan die box de echte box voldoende overlapt (IoU ≥ 0,5). Getrainde modellen komen in `modellen/stap7/` (niet in git). Met `--resume` worden afgeronde rotaties overgeslagen en een onderbroken training gaat verder vanaf de laatste epoch.

Wat gebeurd is:

- Script aangemaakt en getest met een korte run; de volledige run moet nog uitgevoerd worden (tijdsschatting: ongeveer 3 tot 4 minuten per epoch op de werklaptop-CPU).
- Start samen met de rest van VGG-16 op de achtergrond: `powershell -ExecutionPolicy Bypass -File start_stap6_7.ps1` (voortgang in `uitvoer/daemon_status.txt`, `uitvoer/stap7.log` en `uitvoer/stap6.log`).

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
