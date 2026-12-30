import json,collections,re
c=collections.Counter(); a=collections.Counter(); outside=collections.Counter()
for l in open("/mnt/umm/users/yinbaiqiao/models_runs/sft_v10_newformat_20261024/rows.jsonl"):
    r=json.loads(l)
    for o in r["target_object"]["objects"]:
        c[re.split(r" (?:next to|in the|in|on|near|by|closest) ",o["ref"])[0]]+=1; a[o.get("ref_method")]+=1
        if o.get("ref_method") not in ("unique_label","anchor"): outside[o["ref"]]+=1
print(len(c),a); print([k for k in c if k.endswith("s")]); print([k for k in c if len(k.split())>3 or not k.startswith("the ")][:40]); print(outside.most_common(8))
