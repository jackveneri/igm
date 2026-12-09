#!/bin/bash -l
#
# Resolution test of the nunatak experiment on Alex (NHR@FAU): dx = 125 m
# (n = 121 over the same 15 km), two vertical resolutions, three variants.
#
#   case A: horizontal refinement only   rock Nz 21, ice Nz 11  (slope*dx/dz ~ 2)
#   case B: horizontal and vertical      rock Nz 41, ice Nz 21  (slope*dx/dz ~ 4)
#   variants: on (ice horizontal diffusion), off (~processes.enthalpy_hdiff),
#             rock1d (bedrock_thermal.horizontal=False)
#
# Array index 0-5 -> (case, variant). Submit from anywhere with
#   mkdir -p $WORK/outputs/nunatak_refined
#   sbatch $WORK/igm/tests/test_enthalpy/horizontal_diffusion/jobs/nunatak_refined.sh
# or a subset, e.g. only case B: sbatch --array=3-5 ...
#
#SBATCH --job-name=nunatak_refined
#SBATCH --array=0-5
#SBATCH --gres=gpu:a100:1
#SBATCH --time=12:00:00
#SBATCH --output=/home/saturn/gwgi/gwgi114h/outputs/nunatak_refined/%x-%A_%a.out
#SBATCH --export=NONE

unset SLURM_EXPORT_ENV

module load python/3.12-base
conda activate igm

CASES=(A A A B B B)
VARIANTS=(on off rock1d on off rock1d)
CASE=${CASES[$SLURM_ARRAY_TASK_ID]}
VARIANT=${VARIANTS[$SLURM_ARRAY_TASK_ID]}

case $CASE in
  A) RES=(processes.bedrock_thermal.Nz=21 processes.enthalpy.numerics.Nz=11) ;;
  B) RES=(processes.bedrock_thermal.Nz=41 processes.enthalpy.numerics.Nz=21) ;;
esac
case $VARIANT in
  on) VAR=() ;;
  off) VAR=("~processes.enthalpy_hdiff") ;;
  rock1d) VAR=(processes.bedrock_thermal.horizontal=False) ;;
esac

NAME=nunatak_${CASE}_${VARIANT}
RUN_DIR=$WORK/outputs/nunatak_refined/$NAME
echo "Job $SLURM_ARRAY_JOB_ID task $SLURM_ARRAY_TASK_ID: $NAME on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

cd "$WORK/igm/tests/test_enthalpy/horizontal_diffusion" || exit 1
igm_run +experiment=nunatak \
  inputs.nunatak.n=121 \
  "${RES[@]}" \
  "${VAR[@]}" \
  processes.enthalpy_hdiff.max_substeps=200 \
  processes.bedrock_thermal.max_substeps=800 \
  processes.time.end=20000 \
  processes.time.save=500 \
  "outputs.write_ncdf.vars_to_save=[thk,topg,usurf,T,omega,T_rock,z_rock,T_bed,q_rock,basal_melt_rate]" \
  outputs.write_ncdf.output_file=$NAME.nc \
  hydra.run.dir=$RUN_DIR
status=$?

nvidia-smi --query-compute-apps=pid,used_memory --format=csv
echo "igm_run exit $status; output: $RUN_DIR/$NAME.nc"
exit $status
