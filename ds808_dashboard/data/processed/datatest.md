# Datatest: underskudstimer pr. scenarie

## Automatiske tjek

- OK   ingen manglende værdier
- OK   vind og sol er aldrig negative
- OK   VE = havvind + landvind + sol i hver time
- OK   residuallast = forbrug − vind − sol i hver time
- OK   underskud ≤ forbrug i hver time
- OK   datacenterforbruget er konstant i alle timer i hvert scenarie
- OK   årsproduktionen pr. vejrår = AF26-målet (største afvigelse 0.000 %)
- OK   med datacentervækst er der aldrig færre underskudstimer end uden
- OK   månedssøjler og søjler pr. time summer til årstallet

## Underskudstimer

|               |   ('2030', 'AF25') |   ('2030', 'AF26') |   ('2030', 'Uden datacentervækst') |   ('2035', 'AF25') |   ('2035', 'AF26') |   ('2035', 'Uden datacentervækst') |   ('Historisk', 'Faktisk') |
|:--------------|-------------------:|-------------------:|-----------------------------------:|-------------------:|-------------------:|-----------------------------------:|---------------------------:|
| ('DK1', 2022) |               3520 |               3412 |                               3213 |               3304 |               3016 |                               2564 |                       6542 |
| ('DK1', 2023) |               3649 |               3542 |                               3342 |               3402 |               3132 |                               2711 |                       6419 |
| ('DK1', 2024) |               3444 |               3350 |                               3150 |               3230 |               2994 |                               2651 |                       6251 |
| ('DK1', 2025) |               3430 |               3313 |                               3080 |               3183 |               2942 |                               2518 |                       6815 |
| ('DK2', 2022) |               6575 |               6549 |                               6449 |               6725 |               6455 |                               5797 |                       8545 |
| ('DK2', 2023) |               6607 |               6575 |                               6477 |               6743 |               6542 |                               5816 |                       8431 |
| ('DK2', 2024) |               6634 |               6609 |                               6515 |               6765 |               6554 |                               5873 |                       8634 |
| ('DK2', 2025) |               6538 |               6501 |                               6380 |               6622 |               6388 |                               5719 |                       8719 |

## Datacentrenes effekt sammenlignet med vejrets

Effekt = underskudstimer med datacentervækst minus uden. Vejrspredning = forskellen mellem det bedste og værste vejrår uden datacentervækst. Er effekten på niveau med eller større end vejrspredningen, er datacentrenes betydning tydelig.

- AF26, DK1, 2030: +199 til +233 underskudstimer (gns. 208); vejrspredning 262 timer; underskudsenergi +12 %
- AF26, DK1, 2035: +343 til +452 underskudstimer (gns. 410); vejrspredning 193 timer; underskudsenergi +35 %
- AF26, DK2, 2030: +94 til +121 underskudstimer (gns. 103); vejrspredning 135 timer; underskudsenergi +10 %
- AF26, DK2, 2035: +658 til +726 underskudstimer (gns. 684); vejrspredning 154 timer; underskudsenergi +28 %
- AF25, DK1, 2030: +294 til +350 underskudstimer (gns. 314); vejrspredning 262 timer; underskudsenergi +20 %
- AF25, DK1, 2035: +579 til +740 underskudstimer (gns. 669); vejrspredning 193 timer; underskudsenergi +59 %
- AF25, DK2, 2030: +119 til +158 underskudstimer (gns. 133); vejrspredning 135 timer; underskudsenergi +14 %
- AF25, DK2, 2035: +892 til +928 underskudstimer (gns. 912); vejrspredning 154 timer; underskudsenergi +43 %

## Kapacitetstjek (højeste time på tværs af vejrår)

Timer over kapaciteten er klippet, og energien er fordelt på de øvrige timer (årssum uændret). Mangler kapaciteten, er der ikke klippet: tjek selv maks mod AF26.

| omraade   |   maalaar | teknologi   |   maks_foer_MW |   kapacitet_MW |   maks_efter_MW |   flyttet_energi_pct |
|:----------|----------:|:------------|---------------:|---------------:|----------------:|---------------------:|
| DK1       |      2030 | havvind     |           3453 |           2858 |            2858 |                 2.53 |
| DK1       |      2030 | landvind    |           5691 |           5407 |            5407 |                 0.02 |
| DK1       |      2030 | sol         |          20913 |          16489 |           16489 |                 0.9  |
| DK1       |      2035 | havvind     |           6190 |           4958 |            4958 |                 3.49 |
| DK1       |      2035 | landvind    |           6781 |           6144 |            6144 |                 0.09 |
| DK1       |      2035 | sol         |          21601 |          17139 |           17139 |                 0.83 |
| DK2       |      2030 | havvind     |           1462 |           1264 |            1264 |                 1.92 |
| DK2       |      2030 | landvind    |            789 |            764 |             764 |                 0    |
| DK2       |      2030 | sol         |           8299 |           7445 |            7445 |                 0.21 |
| DK2       |      2035 | havvind     |           2762 |           2254 |            2254 |                 3.62 |
| DK2       |      2035 | landvind    |           1053 |            929 |             929 |                 0.15 |
| DK2       |      2035 | sol         |           8626 |           7795 |            7795 |                 0.17 |