import sys,json,collections
sys.path.insert(0,sys.argv[1])
from data_gen.interiorgs_v10.delta_think import scan
rows={}
for l in open("/mnt/umm/users/yinbaiqiao/models_runs/sft_v10_newformat_20261024/rows.jsonl"):
    r=json.loads(l); rows[r["task_id"]]=r
n=collections.Counter(); bad=collections.Counter(); words=[]; shown=collections.Counter(); K=int(sys.argv[3])
for l in open(sys.argv[2]+"/plans.jsonl"):
    p=json.loads(l)
    if not p["ok"]: continue
    r=rows[p["task_id"]]
    for t in p["think"]:
        words.append(len(t.split())); n["turns"]+=1
        for f in scan(t,r["task_description"]): bad[f]+=1
    f=p["task_type"]
    if shown[f]<K or (p["blocked"] and shown["b"]<1):
        shown[f]+=1; shown["b"]+=bool(p["blocked"])
        print("==",f,"blocked at",p["blocked"]["turn"] if p["blocked"] else None,"|",r["task_description"])
        for m,t in zip(p["moves"],p["think"]): print("  ",m,t)
words.sort(); print(n,bad.most_common(10)); print("words",words[0],words[len(words)//10],words[len(words)//2],words[9*len(words)//10],words[-1])
