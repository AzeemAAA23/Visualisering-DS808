# Wind, solar and data centres

Dashboard fra projektet i DS808 Visualisering, SDU, lavet med Energinet som samarbejdspartner. Det er ikke et officielt Energinet-værktøj.

Dashboardet viser, hvor ofte og hvornår vind og sol ikke dækker elforbruget i DK1 West og DK2 East i 2030 og 2035, og hvor meget nye datacentre øger underskuddet. Datacentrene følger Energistyrelsens prognose AF26, og den tidligere, højere AF25 kan vælges til sammenligning. Hver beregning kan vises med vejret fra 2022, 2023, 2024 eller 2025.

## Sådan starter du det

Det kræver Python 3.10 eller nyere. De beregnede data ligger allerede i mappen, så der skal ikke hentes noget.

1. Åbn en terminal i denne mappe og installer pakkerne:

   ```
   pip install -r requirements.txt
   ```

2. Start dashboardet:

   ```
   python src/app.py
   ```

   På Mac kan det hedde `python3` i stedet for `python`.

3. Åbn http://127.0.0.1:8050 i browseren.

Bruger du Spyder, kan du køre det sådan (ret stien til, hvor mappen ligger):

```
import os; os.chdir("/sti/til/ds808_dashboard"); %run src/app.py
```

Luk konsollen for at stoppe dashboardet, før du starter det igen.

## Dashboardets fire paneler

1. **Deficit through the year:** hvornår på året og døgnet der er underskud.
2. **Size of the deficits:** hvor store underskuddene er, og hvor mange timer der kun er over en given størrelse på grund af nye datacentre.
3. **Hour by hour:** vind, sol og forbrug time for time i en valgt periode.
4. **Weather years:** hvor meget resultatet afhænger af vejret.

Antagelser og kilder står under "Sources & assumptions" øverst til højre i dashboardet.

## Beregne data forfra (valgfrit)

Kun nødvendigt, hvis data eller antagelser skal ændres:

```
python src/fetch_data.py    # henter timedata 2022-2025 fra Energi Data Service til data/raw
python src/prepare.py       # renser data og beregner vind, sol og residualforbrug
python src/scenarios.py     # beregner scenarier og nøgletal ud fra config/scenarier.yaml
```

## Mapper

```
src/app.py               dashboardet (Dash og Plotly)
src/assets/              Energinet-logo og skrifttypen Barlow (SIL Open Font License)
src/scenarios.py         scenarieberegning
src/prepare.py           rensning af timedata
src/fetch_data.py        henter timedata
config/scenarier.yaml    prognosetal fra AF26 og AF25
data/processed/          beregnede data, som dashboardet læser
data/raw/                tom: fetch_data.py lægger rådata her
```

Kilder: Energinet, Energi Data Service (CC BY 4.0). Energistyrelsen, Analyseforudsætninger til Energinet 2025 og 2026 (AF25 og AF26).
