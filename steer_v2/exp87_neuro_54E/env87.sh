# source env87.sh <ukb|hcp|abcd>        V1 inputs (left central sulcus) on the Neurospin workstation
A=/neurospin/dico/cmendoza/ALMA_V0_derivates_2026; D=/neurospin/dico/data/deep_folding/current; P=/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program; c=${1:-ukb}
case $c in ukb) d=UkBioBank40; q=UKB;; hcp) d=hcp; q=HCP;; abcd) d=ABCD; q=ABCD;; esac
export STEER_NEURO_SIDE=left STEER_NEURO_COHORT=$c STEER_NEURO_CHAMPO_DATASET_DIR=$D/datasets/$d STEER_NEURO_ALMA_DATASET_DIR=$A/${q}_crops STEER_NEURO_CHAMPO_CKPT=$D/models/Champollion_V1_after_ablation_latent_256/SC-sylv_left/name09-39-51_74/logs/best_model_weights.pt STEER_NEURO_ALMA_CKPT=$P/Output_train_ALMA_V0/S.C.-sylv._left_ConvNet_WholeBrain_full/ConvNet_final.ckpt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
