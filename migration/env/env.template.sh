# Settings of this machine.  restore.sh writes a filled copy to <root>/env.sh; the scripts of migration/ read that copy.
# Nothing secret belongs here (put tokens in your shell or in ~/.config).

# The prefix of every path in the plans and tools.  /mnt/umm/users/yinbaiqiao when that name points to the new folder
# (restore.sh --link), else the new folder itself (restore.sh --relocate).
export B=@B@

# The local job queue (migration/local/local_jobs.py)
export VAGEN_LOCAL_JOBS=$B/local_jobs
export VAGEN_LOCAL_GPUS=0,1,2,3,4,5,6,7
# The card of the RL run's render service.  RL takes 8 cards for the trainer and one more for this.  With eight cards
# only, name one of them here (it is then shared: lower plan rl.renderer_workers until it fits), or run the service on
# another machine (README, section 5).
export VAGEN_LOCAL_RENDERER_CARD=
# export VAGEN_LOCAL_PORT=8915

# Compilers of the job script (install_compilers.sh puts them there; these are its defaults)
export TRAIN_CC=$B/.conda/envs/probe-spatial/bin/x86_64-conda-linux-gnu-gcc
export TRAIN_CXX=$B/.conda/envs/probe-spatial/bin/x86_64-conda-linux-gnu-g++
