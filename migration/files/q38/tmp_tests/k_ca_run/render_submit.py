"""pilot_sco.py with the container image swapped in memory: wc-dev:260617 is gone from the registry (its jobs never start).
    cd $CA; $PY -B $K/render_submit.py submit --pilot OUT --pool h800 --priority HIGH      (same arguments as pilot_sco.py)
No tracked file changes."""
import os, sys
CA = "/mnt/umm/users/yinbaiqiao/VAGEN-Lite-q38-ca"
sys.path.insert(0, CA)
from data_gen.interiorgs_v10 import pilot_sco
OLD, NEW = ("registry.cn-fz-01.fjscms.com/ccr_fj2/wc-dev:" + t for t in ("260617", "cci-20261125070041"))
if os.path.realpath(pilot_sco.__file__) != CA + "/data_gen/interiorgs_v10/pilot_sco.py" or pilot_sco.IMAGE != OLD:
    raise SystemExit("REFUSE: %s / %s" % (pilot_sco.__file__, pilot_sco.IMAGE))
if sys.argv[1:2] not in (["submit"], ["status"]):
    raise SystemExit("REFUSE: submit and status only")
pilot_sco.IMAGE = NEW
pilot_sco.main()
