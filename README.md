# frb-rfi-clean

Pipeline per la rimozione degli RFI (in particolare impulsivi, di durata ~ms) da
dati SIGPROC filterbank, prima della ricerca di FRB con Heimdall + FETCH.

## Contenuto attuale

| File | Scopo |
|---|---|
| `tools/fil_cut.py` | info e tagli di filterbank grandi senza caricarli in memoria (solo libreria standard) |
| `tools/make_noise_fil.py` | filterbank di solo rumore noto, con l'header di un file reale (per calibrare l'S/N su Heimdall) |
| `injection/plan_injections.py` | pianifica una campagna di iniezione (`.params`, `injections.csv`, `campaign.json`) ed eventualmente la esegue |
| `injection/completeness_plan.py` | campagna di completezza: scansioni in S/N, larghezza (a flusso o S/N fisso), DM e DM x larghezza, mescolate in piu' realizzazioni |
| `injection/run_realization.sh` | una realizzazione sul cluster: iniezione nel file originale, step 1-4, ricerca dopo ogni step |
| `injection/recover.py` | associa candidati e burst iniettati: completezza, S/N recuperato, falsi candidati per file |
| `injection/inject_frb.py` | iniettore di FRB in un solo passaggio, a blocchi; scrive il catalogo di verità `*.truth.csv` |
| `tools/rfi_survey.py` | censimento degli RFI (qualsiasi banda, tsamp, nbits 1-32): statistiche per canale, eventi impulsivi a DM 0 in banda intera e sottobande, periodicità (radar, DME), canali sospetti, grafici |
| `tools/rfi_clean.py` | **primo stadio di pulizia**: maschera dei canali, normalizzazione per canale che segue i salti di guadagno, sostituzione delle celle tempo-frequenza con varianza anomala, veto di dispersione per non toccare i segnali dispersi |
| `tools/rfi_periodic.py` | **step 2**: sottrazione canale per canale delle componenti periodiche (default 50 Hz e armoniche) |
| `tools/rfi_impulses.py` | **step 3**: rimozione degli impulsi a DM 0 (radar, impulsi a banda intera o parziale) con veto di dispersione |
| `tools/rfi_commonmode.py` | **step 4**: sottrazione del rumore di modo comune (segnale comune a tutti i canali), ultimo passo prima della ricerca |
| `tools/rfi_pipeline.py` | **pipeline completa** (step 1 -> 2 -> 3 -> 4) con un solo comando: file intermedi gestiti, log e riassunto unico |
| `tools/plot_cand.py` | ispezione di un candidato dal filterbank (profilo, spettri dinamici dedisperso e a DM 0, piano DM-tempo), anche su piu' file affiancati |
| `tools/plot_dynspec.py` | spettri dinamici (in conteggi o in sigma), serie temporali e spettri di uno o piu' file, uno sotto l'altro con lo stesso asse dei tempi e la stessa scala di colori (DM, finestra, risoluzione, canali, inizio a scelta) |
| `frbclean/` | pacchetto: I/O SIGPROC a blocchi (`sigproc.py`), survey (`survey.py`), step 1 (`clean.py`), step 2 (`periodic.py`), ricerca a singolo impulso semplificata per i test (`minisearch.py`) |
| `docs/report_no0004/` | report LaTeX sull'osservazione ag278m_mc_no0004 e script di analisi riproducibile |

Documentazione (in inglese, solo con dati sintetici): sorgenti in `docs/source/`, configurazione Read the Docs in
`.readthedocs.yaml`; per costruirla in locale `pip install -r docs/requirements.txt` e
`sphinx-build -b html docs/source docs/_build/html`.

Dipendenze: `numpy`, `scipy`, `matplotlib` per i grafici (`pytest` per i test).
Installazione opzionale come pacchetto: `pip install -e .`

## Censimento degli RFI

```bash
python3 tools/rfi_survey.py osservazione.fil --out survey_osservazione/
```

Un solo passaggio sul file (circa 2.5x più veloce del tempo reale per 256 canali a 16 µs
su 4 core). Prodotti in `survey_osservazione/`:

- `summary.json` – riassunto: eventi/ora sopra varie soglie di S/N, frazione di tempo occupata,
  eventi per larghezza e per frazione di banda, i 20 eventi più forti, canali sospetti, periodicità
- `events.csv` – un evento per riga: tempo, larghezza, S/N (banda intera e massimo sulle sottobande),
  sottobande colpite (in ordine di frequenza crescente)
- `periodicity.csv` – periodicità nella serie a DM 0 e nei treni di eventi (tutti e solo a banda larga);
  per i treni di eventi il periodo è affinato con il test di Rayleigh
- `flagged_channels.txt` – canali sospetti in formato `min max` (come il flag file di FRB_HF_Finder)
- `channels.png`, `dynspec.png`, `events.png`, `zerodm.png` – grafici diagnostici
- `survey.npz` – dati grezzi del survey (statistiche per blocco e canale, spettri dinamici ridotti,
  serie a DM 0 a ~1 ms)

Opzioni utili: `--tmax 120` (solo i primi 120 s), `--max-width 0.064`, `--nsub 32`, `--thresh 6`.

```bash
python3 -m pytest -q tests
```

## Calibrazione dell'S/N su Heimdall

1. `tools/make_noise_fil.py --like obs.fil --out noise.fil --duration 600 --bandpass-from-data`
2. `injection/plan_injections.py --fil noise.fil --outdir calib --nfrb 300 --snr 6:40 --dm ... --width ... --run --smear`
3. Heimdall sul file iniettato, poi associazione dei candidati a `*.truth.csv` e fit
   `S/N_heimdall = pendenza * S/N_modello + offset`.
4. Le campagne successive usano `--snr-calib PENDENZA,OFFSET`.

## Pulizia (primo stadio)

```bash
python3 tools/rfi_clean.py osservazione.fil osservazione_clean.fil
```

L'output ha lo stesso header e lo stesso numero di bit e va passato a Heimdall al posto dell'originale.
Per dati a 8 bit l'output ha media 128 e deviazione standard 8 (dinamica di +-16 sigma).
Accanto all'output vengono scritti `osservazione_clean.fil.clean.json` (riassunto: canali mascherati,
salti di livello trovati, frazione di celle sostituite, eventi protetti dal veto) e `.clean.npz`
(livello e rumore per canale nel tempo, maschera).

Passaggi (tre letture del file):

1. **Salti di livello**: filtro a gradino sulle serie a DM 0 di 16 sottobande (risoluzione 0.5 ms),
   con test di persistenza (il nuovo livello deve restare per almeno 0.2 s, a 0.1 s di distanza), così
   un burst non viene scambiato per un salto.
2. **Livello e rumore per canale** su finestre da 0.2 s che non attraversano i salti; media e
   deviazione standard clippate; mediana mobile su 5 finestre dentro ogni segmento. Maschera
   automatica dei canali con gli stessi criteri del survey (oppure `--mask-file`, `--mask-chans`).
   Due aggiunte, **disattivate di default** (la campagna di completezza misura la versione senza; da
   validare in un lavoro successivo):
   - **più passaggi** (`--mask-passes 3`): dal secondo, il riferimento locale del rumore (mediana
     dei canali vicini) esclude i canali già mascherati, così un blocco largo di RFI non nasconde i canali
     ai suoi bordi. I criteri globali (kurtosis, outlier) non vengono ripetuti: escludere le code ne
     restringerebbe la sigma robusta a ogni passaggio, mascherando a cascata;
   - **RFI intermittente** (`--mask-pct 90`): oltre alla mediana nel tempo si usa la kurtosis
     superata da almeno il 10% dei blocchi da 4 s (e da almeno 3 blocchi), così un RFI presente in una
     minoranza dei blocchi non sfugge, mentre un singolo episodio resta alla sostituzione delle celle.
     Con i default (`--mask-passes 1 --mask-pct 0`) l'output è identico a quello della versione precedente.
   Le statistiche per blocco (rumore, kurtosis, outlier) sono salvate nel `.npz` di diagnostica.
3. **Pulizia**: normalizzazione, poi celle da 8 ms per canale con varianza (dalle differenze tra
   campioni consecutivi, insensibile ai segnali lisci) oltre 6 sigma robuste vengono sostituite con
   rumore; se più di metà dei canali è anomala si sostituisce l'intero intervallo. Prima di sostituire
   un evento che coinvolge almeno il 2% dei canali si applica un **veto di dispersione**: se il segnale
   è più forte a un DM tra 15 e 1500 che a DM 0, le celle lungo la traccia dispersa non vengono toccate.

Validazione (test in `tests/test_clean.py` e verifiche su file con le specifiche di Medicina):
salti di guadagno, lampi di rumore e glitch del tipo osservato in ag278m_mc_no0004 non producono più
candidati; gli FRB iniettati (0.05-50 ms, S/N 12-1000, DM 30-500) conservano l'S/N entro -6%/+10%
(il guadagno viene dalla normalizzazione, che dà a tutti i canali lo stesso peso).
Gli impulsi radar a DM 0 **non** sono ancora rimossi (secondo stadio).

## Step 2: RFI periodico (automatico)

```bash
python3 tools/rfi_periodic.py step1.fil step2.fil              # ricerca automatica
python3 tools/rfi_periodic.py step1.fil step2.fil --freq 50    # solo le frequenze indicate
```

1. **Analisi**: spettro della serie a DM 0 a risoluzione nativa (fino a Nyquist, senza aliasing),
   righe oltre 8 volte il continuo (frequenza interpolata), raggruppamento in famiglie armoniche
   scegliendo la fondamentale che spiega piu' righe oltre il caso (es. 50 Hz e 166.67 Hz -> 16.667 Hz),
   affinamento della frequenza a stadi (spostamento del profilo piegato nel tempo).
2. **Test di dispersione**: i 4 quarti di banda vengono piegati e confrontati; una famiglia con
   ritardi compatibili con DM >= 2 (es. una pulsar) **non viene sottratta**; anche le famiglie per
   cui il test non e' conclusivo non vengono sottratte (prudenza) e sono segnalate.
3. **Sottrazione**: per ogni canale e tratto (>= 200 periodi) il profilo medio clippato **a
   risoluzione nativa** viene sottratto in base alla fase: tutte le armoniche fino a Nyquist, senza
   creare righe nuove. Arrotondamento stocastico per uscite intere.
4. **Verifica**: spettro dell'output; se restano famiglie sottraibili si ripete (default 2 iterazioni).

Prodotti: `step2.fil.periodic.json` (righe prima/dopo, famiglie, test di dispersione, decisioni),
`step2.fil.periodic_spectrum.png` e `.npz` (spettro prima/dopo).

Validazione (`tests/test_periodic.py`): con RFI a 50 Hz e un treno di impulsi a 166.67 Hz viene trovata la
fondamentale comune 16.667 Hz e restano solo le righe di una pulsar (DM 40) che viene riconosciuta e
lasciata intatta; gli FRB hanno lo stesso S/N (>= 95%) del file senza RFI; su dati senza periodicita'
l'output e' identico all'input. Su 60 s con le specifiche di Medicina (256 canali, 16 us): 190 righe
prima, 0 dopo, 37 s di calcolo.

### Diagnostica delle righe periodiche

```bash
python3 tools/rfi_survey.py step1.fil --out survey_step1/ --spectrum
python3 tools/rfi_survey.py step2.fil --out survey_step2/ --spectrum
python3 tools/compare_spectra.py survey_step1/ survey_step2/ --labels "step 1" "step 2" --out confronto/
```

Con `--spectrum` il survey calcola anche lo spettro di potenza della serie a DM 0 (banda intera e 16
sottobande; media degli spettri dei blocchi con finestra di Hann; fino a 2 kHz, risoluzione ~0.24 Hz
con blocchi da 4.19 s) e produce `spectrum.png`, `spectrum_lines.csv` (righe oltre 10 volte il continuo,
con la famiglia armonica n x f0) e `spectrum.npz`. `compare_spectra.py` sovrappone due spettri, ne fa il
rapporto e, per ogni riga del primo, riporta la frazione di potenza (sopra il continuo) rimasta nel secondo.

## Step 3: impulsi a DM 0

```bash
python3 tools/rfi_impulses.py step2.fil step3.fil
python3 tools/rfi_impulses.py step2.fil step3.fil --thresholds 10 8 6 5
```

1. **Rivelazione** sulle serie a DM 0 della banda intera e di 16 sottobande, boxcar da 1 campione a
   32 ms, con **soglia iterativa** (default 8 poi 6): la sigma robusta di ogni serie viene ristimata
   escludendo i tratti gia' oltre soglia.
2. **Veto di dispersione** per ogni evento:
   - un evento piu' stretto di meta' della dispersione a DM 15 nella serie in cui e' visto non puo'
     essere un FRB a DM >= 15: e' RFI;
   - altrimenti si cerca una traccia dispersa che passi per l'evento, sommando le serie delle
     sottobande su una griglia di DM (0-1000) e di larghezze; l'evento e' protetto se il miglior S/N a
     DM >= 15 supera di 1.05 volte quello a DM < 15, e' almeno 7, e lungo la traccia almeno il 40% delle
     sottobande ha S/N > 2 (un FRB e' esteso in frequenza; una traccia che raccoglie poche sottobande
     forti e' un'altra RFI attraversata per caso). Per gli eventi a banda parziale si usano solo le
     sottobande non colpite.
   Ogni impulso disgiunto e' un evento a se': in un gruppo di rilevamenti sovrapposti (treni di
   impulsi radar, coppie a 38 ms) si prendono i boxcar in ordine di S/N scartando quelli sovrapposti a
   uno gia' preso. Un evento sulla traccia dispersa di un evento gia' protetto dello stesso gruppo e'
   protetto anch'esso (i pezzi di un FRB visto a DM 0 in piu' sottobande).
3. **Sostituzione** con rumore del solo rettangolo tempo x sottobande colpite, al **livello locale**:
   per ogni canale primo quartile + 0.674 sigma dei campioni ai due lati del rettangolo, interpolato
   linearmente (l'RFI aggiunge solo potenza: il primo quartile resta quello del fondo finche' gli
   impulsi vicini occupano meno di ~3/4 del tempo); cosi' un impulso su un fondo rialzato non lascia un
   "buco" con bordi netti (che dedisperso creerebbe nuovi candidati). Il rettangolo viene esteso
   finche' le righe adiacenti hanno ancora segnale nelle sottobande sostituite: i bordi di un impulso
   possono essere sfasati tra sottobande, e un bordo rimasto fuori diventerebbe un nuovo impulso di
   1-2 campioni. Tutti gli altri campioni restano identici all'input.

Prodotti: `step3.fil.impulses.json` (eventi rimossi/protetti, frazione di dati sostituita) e
`step3.fil.impulses_events.csv`.

Validazione (`tests/test_impulses.py` e griglia DM x larghezza su dati sintetici con radar a banda intera
e parziale e impulsi stretti): eventi a DM 0 ridotti di circa l'88%, 0.1-0.4% dei dati sostituiti,
nessuna modifica su rumore puro. **Limite**: un FRB abbastanza brillante da essere visto a DM 0 e'
protetto se la sua larghezza e' al massimo ~0.7 volte lo sweep del suo DM (con 64 MHz a 1.4 GHz:
~4 ms a DM 30 e 50, tutte le larghezze fino a 16 ms a DM >= 100); oltre, e per DM < 20, puo' essere
rimosso. Su treni di impulsi sintetici simili al radar A reale (3 gruppi di 6 impulsi) restano 0 impulsi
su 54 (prima della correzione per-impulso: 46 su 54).
Gli FRB deboli, non rivelati a DM 0, non vengono toccati.

## Pipeline completa con un solo comando

```bash
python3 tools/rfi_pipeline.py /data/obs/x_processed.fil /data/CLEAN/obs/        # output: /data/CLEAN/obs/x_processed.fil
python3 tools/rfi_pipeline.py in.fil out.fil --keep --step3-args="--thresholds 10 8 6"
python3 tools/rfi_pipeline.py in.fil out.fil --tmax 60                           # prova sui primi 60 s
```

Esegue gli step 1-4 nell'ordine e scrive, accanto all'output, la cartella `OUTPUT.pipeline/` con
`pipeline.json` (comando, versione del codice, tempi e numeri principali di ogni step), il log di ogni
step (`stepN.log`) e la sua diagnostica (`stepN.clean.json`, `stepN.periodic.json`, ...). I file
intermedi sono grandi quanto l'input: senza `--keep` ne esistono al massimo due alla volta. Si ferma
al primo step che fallisce, indicando il log. Il risultato e' identico a quello degli strumenti
lanciati a mano uno dopo l'altro (`tests/test_pipeline.py`). Le opzioni dei singoli step si passano
con `--stepN-args="..."` (con il segno `=`, perche' il valore inizia con un trattino).

## Step 4: rumore di modo comune

```bash
python3 tools/rfi_commonmode.py step3.fil step4.fil                 # accoppiamento stimato per canale
python3 tools/rfi_commonmode.py step3.fil step4.fil --mode zerodm   # filtro a DM zero (g = 1)
```

Il pilota della campagna di iniezione ha mostrato che, anche dopo gli step 1-3, Heimdall misura sui
dati reali circa meta' dell'S/N atteso (0.43-0.62, contro 1.08 su rumore bianco), perche' il rumore e'
fortemente correlato tra i canali: la serie a DM 0 a banda intera ha un rumore 4.4 volte quello atteso
per canali indipendenti a 1 ms e 17 volte a 65 ms. Lo step 4, per ogni blocco di 4 s, normalizza i
canali, calcola il modo comune m(t) (media su tutti i canali attivi), stima per regressione
l'accoppiamento g_c di ogni canale (a 1 ms, con m calcolato senza il canale stesso) e sottrae g_c m(t).
Il livello di ogni canale e' la sua media nel blocco, interpolata in modo continuo tra i blocchi: con la
mediana (prima versione) la differenza media-mediana dei canali, tipica di dati interi con RFI positivo,
veniva sottratta come uno scalino diverso per blocco e canale, visibile come strisce nello spettro
dinamico. I canali mascherati restano identici.

Va applicato **dopo** lo step 3: richiede canali normalizzati e mascherati (step 1) e azzera la serie a
DM 0 su cui lavorano gli step 2 e 3 (che inoltre tolgono gli impulsi a banda parziale, che una
sottrazione della media trasformerebbe in impronte negative negli altri canali). Un FRB perde circa la
frazione larghezza / sweep del proprio segnale: trascurabile per burst stretti, grande per burst larghi
a basso DM (simili al modo comune stesso).

Prodotti: `step4.fil.commonmode.json` (eccesso di rumore a DM 0 prima e dopo; lo stesso per la
differenza tra meta' alta e meta' bassa della banda, che misura la correlazione residua; guadagni) e
`step4.fil.commonmode.npz`.

Validazione (`tests/test_commonmode.py`, dati sintetici con modo comune rosso ed eccesso 6 a DM 0):
burst di 1 ms a DM 30-700 da S/N 2-6 a 10.4-12.4 (senza modo comune 11-12.7); 4 ms recuperati da DM 100;
16 ms ancora ridotti a DM <= 100 (4.5-9 contro 28-30), ma molto meglio che senza step 4 (0.3-1.6); su
rumore bianco l'S/N resta invariato. Tempo: circa 1 s per secondo di dati a 256 canali e 16 us.

## Campagna di completezza

```bash
# 1. piano: 49 punti x 40 burst, distribuiti in 4 realizzazioni del file intero (min 2 s tra burst)
python3 injection/completeness_plan.py --fil ORIGINALE.fil --outdir camp --seed 1
# 2. per ogni realizzazione (sul cluster): iniezione, ricerca di confronto con IQRM,
#    step 1-4, ricerca dopo ogni step (aggiungere "presto" per il ramo rfifind di FRB_HF_Finder)
STEPS="orig iqrm step1 step2 step3 step4" \
    bash injection/run_realization.sh ORIGINALE.fil camp/real_01.params /data/.../camp_r01 1
# 3. associazione e resoconto
python3 injection/recover.py match --plan camp/plan.csv --realization 1 --step orig R/orig \
    --step iqrm R/iqrm --step step1 R/step1 --step step2 R/step2 \
    --step step3 R/step3 --step step4 R/step4 --out camp/matched_r01.csv
python3 injection/recover.py report --matched 'camp/matched_r*.csv' --out camp/report
```

Scansioni: **A** S/N (w = 1 ms, DM 250); **B** larghezza a flusso fisso (DM 250; il flusso e' scelto in modo
che il burst piu' largo, 32 ms, abbia S/N 7, `--fluence-snr-min`; l'S/N scende con la larghezza come per un
burst reale); **C** larghezza a S/N fisso
(20, DM 250: ogni perdita e' un danno della pipeline); **D** DM (w = 1 ms, S/N 20); **E** DM 30, 50, 100
x larghezza 2-16 ms (S/N 20), la zona a rischio dello step 3. Per ogni step: completezza (S/N > 8,
DM > 28, come in produzione) con intervallo di Wilson, S/N di Heimdall / S/N atteso (anche sotto
soglia, da `*_all.cand`), frazione classificata da FETCH, e per ogni file cercato i **falsi
candidati** (selezionati e non associati ad alcun burst), in totale e con FETCH >= 0.5 e >= 0.7.
Con un file di solo rumore (`tools/make_noise_fil.py`, `STEPS=orig`) si ottengono la completezza
ideale e la calibrazione dell'S/N su Heimdall.

Ricerche di confronto (`STEPS` con `presto` e/o `iqrm`), sul file iniettato e prima della pulizia:
`presto` usa `FRB_HF_Finder.py --do_rfifind PRESTO` (rfifind; in Heimdall sono esclusi solo i canali,
`-zap_chans`, non gli intervalli di tempo mascherati), `iqrm` usa `--do_rfifind IQRM` (canali sostituiti
da iqrm_apollo su tutto il file). Lo script le esegue tramite un collegamento al file iniettato e cancella
il file riscritto da IQRM. Attenzione: `FRB_HF_Finder.py` passa a `iqrm_apollo_cli` `-s` = numero totale di
campioni, cioe' un solo blocco per tutto il file (maschera statica), e per MC/NT una soglia di 1 sigma. Per il
confronto con IQRM come raccomandato da Morello et al. (blocchi di ~1 s, soglia 3, raggio 10% dei canali) usare
`iqrmr` in `STEPS` (`IQRM_BLOCK`, `IQRM_ARGS`, `IQRM_BIN` per cambiare blocco, opzioni ed eseguibile).

