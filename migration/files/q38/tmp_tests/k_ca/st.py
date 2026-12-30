import json,sys
sys.path.insert(0,"/mnt/umm/users/yinbaiqiao/VAGEN-Lite-q38-ca")
from data_gen.interiorgs_v10 import job_sco
for j in sys.argv[1:]:
    try: print(j, job_sco.describe(j).get("state"))
    except Exception as e: print(j, "ERR", type(e).__name__)
