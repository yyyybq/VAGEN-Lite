import json
d=json.load(open("/mnt/umm/users/yinbaiqiao/q38/tmp_tests/k_s0b/plans_final/s20261019/plan.json"))
d.pop("note",None); s=json.dumps(d,indent=1); print(s[:6500])
