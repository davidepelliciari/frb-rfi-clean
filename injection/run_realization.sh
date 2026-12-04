#!/bin/bash
# run_realization.sh - una realizzazione della campagna di completezza:
#   iniezione nel file ORIGINALE -> ricerca; [ricerche di confronto PRESTO / IQRM sul file iniettato];
#   step 1 -> ricerca; step 2 -> ricerca; step 3 -> ricerca; step 4 -> ricerca.
#
# Uso:
#   bash run_realization.sh ORIGINALE.fil real_01.params WORKDIR [SEED]
#
# Struttura prodotta (adatta a FRB_HF_Finder.py --proc_path):
#   WORKDIR/orig/OBS/NOME.fil   WORKDIR/step1/OBS/NOME.fil   WORKDIR/step2/...   ...   WORKDIR/step4/...
#   WORKDIR/truth.csv           catalogo dei burst iniettati
#   WORKDIR/logs/*.log          output di ogni passo
# OBS e' la cartella del file originale; NOME e' il suo nome, con il suffisso _processed.fil se manca:
# FRB_HF_Finder.py analizza solo i file *_processed.fil (di almeno 1 MB). I prodotti della ricerca restano in
# WORKDIR/<step>/OBS/ (come in produzione), i .json/.csv della pulizia accanto ai .fil.
#
# Per risparmiare disco, ogni .fil viene cancellato appena e' stato usato dallo step successivo e
# dalla ricerca (picco: due file). KEEP=1 li conserva tutti.
#
# Variabili d'ambiente:
#   CODE    cartella di rfine (default: quella di questo script/..)
#   FINDER  comando di ricerca SENZA --proc_path (default: quello di produzione qui sotto)
#   KEEP    1 = non cancellare i .fil intermedi
#   NPROC   processi per gli step di pulizia (default 1; l'output non dipende da questo numero)
#   IQRM_BIN, IQRM_ARGS, IQRM_BLOCK   eseguibile, opzioni e blocco [s] per "iqrmr"
#   RFICLEAN_BIN, RFICLEAN_ARGS       eseguibile e opzioni per "rficlean"
#   STEPS   ricerche da fare (default "orig step1 step2 step3 step4"). Oltre agli step:
#             presto  ricerca sul file iniettato con FRB_HF_Finder --do_rfifind PRESTO (rfifind -> canali
#                     esclusi in Heimdall con -zap_chans; i tempi mascherati non sono applicati)
#             iqrm    ricerca con --do_rfifind IQRM (canali sostituiti da iqrm_apollo, nuovo .fil). NB:
#                     FRB_HF_Finder passa a iqrm_apollo -s = numero totale di campioni, cioe' UN SOLO
#                     blocco per tutto il file (maschera statica), e per MC/NT soglia 1 sigma
#             iqrmr   IQRM "raccomandato" (Morello et al.): iqrm_apollo lanciato direttamente su blocchi di
#                     IQRM_BLOCK secondi (default 1) con IQRM_ARGS (default "-t 3 -k 5 -r noise" e raggio
#                     -m pari al 10% dei canali); poi la ricerca normale sul file prodotto
#             rficlean  RFIClean (Maan et al. 2021: periodico nel dominio di Fourier, impulsi nella serie a
#                     banda intera, righe a banda stretta) con RFICLEAN_ARGS (default: le opzioni di esempio
#                     dell'autore, "-t 8192 -ft 5 -st 10 -rt 4 -white"); poi la ricerca normale
#             zerodm  filtro a DM zero classico (Eatough et al. 2009): rfi_commonmode.py --mode zerodm sul file
#                     iniettato (g = 1 per tutti i canali); poi la ricerca normale
#             zap_X   ricerca sul file iniettato con i canali elencati in $ZAP_DIR/zap_X.txt esclusi in Heimdall
#                     (FRB_HF_Finder --flag_file: una riga "primo ultimo" per intervallo di canali, nell'ordine
#                     del file; almeno due righe). Serve per provare liste di canali, es. da rfifind
#           Se STEPS non contiene step1..step4 ci si ferma dopo le ricerche sul file iniettato (es.
#           STEPS=orig per il file di riferimento di solo rumore). Campagna completa:
#           STEPS="orig presto iqrm step1 step2 step3 step4".
set -euo pipefail

if [ $# -lt 3 ]; then
    sed -n '2,24p' "$0"; exit 1
fi
ORIG=$(readlink -f "$1"); PARAMS=$(readlink -f "$2"); WORK=$3; SEED=${4:-1}
CODE=${CODE:-$(readlink -f "$(dirname "$0")/..")}
FINDER=${FINDER:-"python /home/ageminardi/GEM_FRB/FRB_Finder/FRB_HF_Finder.py --telescope MC --boxcar_max 8192 --gold_prob 0.7 --snr_cut 8 --fetch_model a --gpu_id 1 --NOT_mv_analysed --NOT_slack --dm_low 25 --dm_high 700"}
KEEP=${KEEP:-0}
NPROC=${NPROC:-1}
PY="env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3"   # per gli step di pulizia
IQRM_BIN=${IQRM_BIN:-/home/ageminardi/iqrm_apollo/build/iqrm_apollo/iqrm_apollo_cli}
IQRM_BLOCK=${IQRM_BLOCK:-1.0}
RFICLEAN_BIN=${RFICLEAN_BIN:-rficlean}
RFICLEAN_ARGS=${RFICLEAN_ARGS:-"-t 8192 -ft 5 -st 10 -rt 4 -white"}
ZAP_DIR=${ZAP_DIR:-$(dirname "$PARAMS")}
STEPS=${STEPS:-"orig step1 step2 step3 step4"}
OBS=$(basename "$(dirname "$ORIG")"); NAME=$(basename "$ORIG")
[[ "$NAME" == *_processed.fil ]] || NAME="${NAME%.fil}_processed.fil"
mkdir -p "$WORK/logs"; WORK=$(readlink -f "$WORK")
for s in orig $STEPS step1 step2 step3 step4; do mkdir -p "$WORK/$s/$OBS"; done
f() { echo "$WORK/$1/$OBS/$NAME"; }
log() { echo "[$(date '+%F %T')] $*"; }

search() {   # ricerca sullo step $1 (eventuali opzioni in piu' per FRB_HF_Finder dopo il nome)
    local s=$1; shift
    log "ricerca su $s $*"
    $FINDER --proc_path "$WORK/$s/" "$@" > "$WORK/logs/search_$s.log" 2>&1
    if ! find "$WORK/$s" -name '*_all_candidates.csv' | grep -q .; then
        log "ERRORE: la ricerca su $s non ha prodotto *_all_candidates.csv (vedi $WORK/logs/search_$s.log)"
        exit 1
    fi
}

baseline() { # ricerca di confronto $1 (presto|iqrm) sul file iniettato, tramite un collegamento
    local s=$1 opt=$2
    [[ " $STEPS " == *" $s "* ]] || return 0
    ln -sf "$(f orig)" "$(f "$s")"
    search "$s" --do_rfifind "$opt"
    rm -f "$(f "$s")" "$WORK/$s/$OBS/"*_IQRM.fil     # collegamento e file riscritto da IQRM
}

drop() {     # cancella il .fil dello step $1 (salvo KEEP=1)
    [ "$KEEP" = "1" ] || { rm -f "$(f "$1")"; log "cancellato $(f "$1")"; }
}

log "realizzazione: $PARAMS -> $WORK (codice in $CODE)"
log "iniezione"
python3 "$CODE/injection/inject_frb.py" --fil "$ORIG" --params "$PARAMS" --out "$(f orig)" \
    --truth "$WORK/truth.csv" --seed "$SEED" -q > "$WORK/logs/inject.log" 2>&1
[[ " $STEPS " == *" orig "* ]] && search orig
baseline presto PRESTO
baseline iqrm IQRM
for s in $STEPS; do
    [[ "$s" == zap_* ]] || continue
    zf=$(readlink -f "$ZAP_DIR/$s.txt")
    [ -s "$zf" ] || { log "ERRORE: manca il file dei canali $ZAP_DIR/$s.txt"; exit 1; }
    [ "$(grep -c . "$zf")" -ge 2 ] || { log "ERRORE: $zf deve avere almeno due righe"; exit 1; }
    ln -sf "$(f orig)" "$(f "$s")"
    search "$s" --flag_file "$zf"
    rm -f "$(f "$s")"
done
if [[ " $STEPS " == *" iqrmr "* ]]; then
    read -r NCH NBLK NCH10 < <(python3 -c "
import sys; sys.path.insert(0, '$CODE')
from rfine.sigproc import Filterbank
fb = Filterbank('$(f orig)'); n = max(64, int(round($IQRM_BLOCK / fb.tsamp)))
print(fb.nchans, n, max(1, int(round(0.1 * fb.nchans))))")
    ARGS=${IQRM_ARGS:-"-m $NCH10 -t 3 -k 5 -r noise"}
    log "IQRM raccomandato: $IQRM_BIN $ARGS -s $NBLK (blocchi di $IQRM_BLOCK s) -f $NCH"
    "$IQRM_BIN" $ARGS -s "$NBLK" -f "$NCH" -i "$(f orig)" -o "$(f iqrmr)" > "$WORK/logs/iqrmr.log" 2>&1
    search iqrmr
    rm -f "$(f iqrmr)"
fi
if [[ " $STEPS " == *" rficlean "* ]]; then
    log "RFIClean: $RFICLEAN_BIN $RFICLEAN_ARGS"
    "$RFICLEAN_BIN" $RFICLEAN_ARGS -ps "$WORK/logs/rficlean.ps" -o "$(f rficlean)" "$(f orig)" \
        > "$WORK/logs/rficlean.log" 2>&1
    [ -s "$(f rficlean)" ] || { log "ERRORE: RFIClean non ha prodotto $(f rficlean) (vedi $WORK/logs/rficlean.log)"; exit 1; }
    search rficlean
    rm -f "$(f rficlean)"
fi
if [[ " $STEPS " == *" zerodm "* ]]; then
    log "filtro a DM zero classico"
    $PY "$CODE/tools/rfi_commonmode.py" "$(f orig)" "$(f zerodm)" --mode zerodm --nproc "$NPROC" > "$WORK/logs/zerodm.log" 2>&1
    search zerodm
    rm -f "$(f zerodm)"
fi
if [[ ! " $STEPS " =~ \ step[1-4]\  ]]; then
    drop orig; log "fatto (solo ricerche sul file iniettato)"; exit 0
fi

log "step 1"
$PY "$CODE/tools/rfi_clean.py" "$(f orig)" "$(f step1)" --nproc "$NPROC" > "$WORK/logs/step1.log" 2>&1
drop orig
[[ " $STEPS " == *" step1 "* ]] && search step1

log "step 2"
$PY "$CODE/tools/rfi_periodic.py" "$(f step1)" "$(f step2)" --nproc "$NPROC" > "$WORK/logs/step2.log" 2>&1
drop step1
[[ " $STEPS " == *" step2 "* ]] && search step2

log "step 3"
$PY "$CODE/tools/rfi_impulses.py" "$(f step2)" "$(f step3)" --nproc "$NPROC" > "$WORK/logs/step3.log" 2>&1
drop step2
[[ " $STEPS " == *" step3 "* ]] && search step3

log "step 4"
$PY "$CODE/tools/rfi_commonmode.py" "$(f step3)" "$(f step4)" --nproc "$NPROC" > "$WORK/logs/step4.log" 2>&1
drop step3
[[ " $STEPS " == *" step4 "* ]] && search step4
drop step4

log "fatto. Associazione:"
echo "python3 $CODE/injection/recover.py match --plan PIANO/plan.csv --realization N \\"
for s in $STEPS; do echo "    --step $s $WORK/$s \\"; done
echo "    --impulses step3 $WORK/step3/$OBS/$NAME.impulses_events.csv --out PIANO/matched_rNN.csv"
