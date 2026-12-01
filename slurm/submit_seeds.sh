#!/bin/bash
# Submits every ensemble/train.py run that is missing (no .done) for seeds 0-4 on the four domains:
#   - trained arms, each seed: pct lm_pct knn_pct dawin dawin_cov adaptive nonlinear he, adaptive's feature
#     ablations (adaptive_dist adaptive_top3 adaptive_ent adaptive_dist_ent; no +PCT), and
#     dawin dawin_cov adaptive nonlinear he +PCT (seed s loads the PCT of seed s)
#   - no randomness, once: fixed, drozdov; drozdov+pct once per PCT seed
# Per domain and seed: one array of the arms without PCT (pct first, so the +PCT array can wait for it),
# one for he (after the n-gram features), one for the +PCT arms. Only sbatch runs here (login-node safe).
#
#   bash slurm/submit_seeds.sh                       # everything
#   DRY_RUN=1 DOMAIN_IDS="0" SEEDS="0" bash slurm/submit_seeds.sh
set -eo pipefail
REPO=/work/nvme/bcyi/eergun/silo-lm
cd "$REPO"
SEEDS=${SEEDS:-"0 1 2 3 4"}
DOMAIN_IDS=${DOMAIN_IDS:-"0 1 2 3"}
SPECS=("Enron_Emails /work/hdd/bcyi/eergun/silo-knn 8 enron" "cc-news /work/nvme/bcyi/eergun/silo-knn-ccnews 9 ccnews"
       "Wikipedia_(en) /work/hdd/bcyi/eergun/silo-knn-wiki 31 wiki" "Github /work/hdd/bcyi/eergun/silo-knn-github 39 github")
BASE_ARMS="pct lm_pct knn_pct dawin dawin_cov adaptive nonlinear adaptive_dist adaptive_top3 adaptive_ent adaptive_dist_ent"
PCT_ARMS="dawin dawin_cov adaptive nonlinear drozdov he"

submit() {   # submit <job name> <dependency or ""> <export> <arms...>; prints the job id
    local name=$1 dep=$2 exp=$3; shift 3
    local args=(--parsable --job-name="$name" --array=0-$(( $# - 1 )) --export="$exp,ARMS=$*")
    [ -n "$dep" ] && args+=(--dependency="$dep")
    if [ -n "$DRY_RUN" ]; then
        echo "sbatch ${args[*]} slurm/ensemble_train.slurm" >&2
        echo "DRY$RANDOM"
    else
        sbatch "${args[@]}" slurm/ensemble_train.slurm
    fi
}

missing() {   # missing <out dir> <suffix> <arms...>: the arms whose run <arm><suffix> has no .done
    local out=$1 suffix=$2; shift 2
    for arm in "$@"; do [ -f "$out/$arm$suffix/.done" ] || echo -n "$arm "; done
}

NGRAM_JOB=""
need_ngram=""
for d in $DOMAIN_IDS; do
    set -- ${SPECS[$d]}
    [ -f "$2/out/pythia-1.4B/ensemble/$1/cache/ngram.done" ] || need_ngram="$need_ngram,$d"
done
if [ -n "$need_ngram" ]; then
    if [ -n "$DRY_RUN" ]; then NGRAM_JOB=DRYNGRAM; echo "sbatch --array=${need_ngram#,} slurm/ensemble_ngram.slurm" >&2
    else NGRAM_JOB=$(sbatch --parsable --array=${need_ngram#,} slurm/ensemble_ngram.slurm); fi
    echo "n-gram features: job $NGRAM_JOB (domains ${need_ngram#,})"
fi

for d in $DOMAIN_IDS; do
    set -- ${SPECS[$d]}
    SUBSET=$1 WORK=$2 LAST=$3 TAG=$4
    OUT=$WORK/out/pythia-1.4B/ensemble/$SUBSET
    EXP="ALL,SUBSET=$SUBSET,WORK=$WORK,LAST_IDX=$LAST"
    NG_DEP=""
    [[ ",$need_ngram," == *",$d,"* ]] && NG_DEP="afterok:${NGRAM_JOB}_$d"
    for s in $SEEDS; do
        SUFFIX=""; [ "$s" = "0" ] || SUFFIX="-seed$s"
        base=$(missing "$OUT" "$SUFFIX" $BASE_ARMS)
        [ "$s" = "0" ] && base="$base$(missing "$OUT" "" fixed drozdov)"
        PCT_DEP=""
        if [ -n "$base" ]; then
            jid=$(submit "ens-$TAG-s$s" "" "$EXP,SEED=$s" $base)
            echo "$SUBSET seed $s: $jid [$base]"
            [[ " $base" == *" pct "* ]] && PCT_DEP="afterok:${jid}_0"   # pct is first when present
        fi
        if [ -n "$(missing "$OUT" "$SUFFIX" he)" ]; then
            jid=$(submit "ens-$TAG-s$s-he" "$NG_DEP" "$EXP,SEED=$s" he)
            echo "$SUBSET seed $s: $jid [he]"
        fi
        withp=$(missing "$OUT" "+pct$SUFFIX" $PCT_ARMS)
        if [ -n "$withp" ]; then
            dep=$(echo "$PCT_DEP,$( [[ " $withp" == *" he "* ]] && echo "$NG_DEP")" | sed 's/^,*//; s/,*$//')
            jid=$(submit "ens-$TAG-s$s-pct" "$dep" "$EXP,SEED=$s,USE_PCT=1" $withp)
            echo "$SUBSET seed $s: $jid [+pct: $withp] after ${dep:-nothing}"
        fi
    done
done
