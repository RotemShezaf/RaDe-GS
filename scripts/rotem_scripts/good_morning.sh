
snode -N
srun --nodelist=gipdeep12 --gres=gpu:4 --time=20:00:00 --pty bash
conda activate geo_splat
cd RaDe-GS/GenerateData

srun --nodelist=gipdeep11 --gres=gpu:1 --time=18:00:00 --pty bash
