#!/bin/bash
# derive nt_submit.py from k_tce1s2_nt/submit_hi_tce1s2.py by named replacements and show the difference
S=/mnt/umm/users/yinbaiqiao/q38/tmp_tests/k_tce1s2_nt/submit_hi_tce1s2.py; D=/mnt/umm/users/yinbaiqiao/q38/tmp_tests/k_ca_run/nt_submit.py
/mnt/umm/users/yinbaiqiao/q38/envs/verl/bin/python -I -B - "$S" "$D" <<'PYEOF'
import sys
s = open(sys.argv[1]).read()
def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (a[:60], s.count(a)); s = s.replace(a, b)
rep('K = Path("/mnt/umm/users/yinbaiqiao/q38/tmp_tests/k_tce1s2_nt")', 'if len(sys.argv) < 2 or not sys.argv[1].startswith("Q38CA"):\n    raise SystemExit("usage: nt_submit.py NAME [--check] RUN   (NAME: the folder of k_ca_nt_runs)")\nK = Path("/mnt/umm/users/yinbaiqiao/q38/tmp_tests/k_ca_nt_runs") / sys.argv.pop(1)')
rep('(K / "tce1s2_nt_spec.json")', '(K / "spec.json")')
rep('MARKS = [("k_tce1s2/prereg_pushed.txt", "3031c89cfc7a1ada563eb2304a87b84717e8cc87", "v2.5")]', 'MARKS = [("k_ca_run/prereg_pushed.txt", "e3b5ee1987dba3d3af0edd5aea81216e3c152e3b", "v2.6")]')
i = s.index('"""', 3) + 3
s = '"""Submit one prepared near-transfer job of the continuous-action weights (nt_weight.sh): k_tce1s2_nt/submit_hi_tce1s2.py\nwith the copy, the spec and the registration mark changed (nt_submit_make.sh); image swapped in memory, priority HIGH.\n\n    python -I -B nt_submit.py NAME --check RUN | nt_submit.py NAME RUN\n"""' + s[i:]
open(sys.argv[2], "w").write(s)
PYEOF
diff "$S" "$D" | cut -c1-200 | tail -n 22; grep -n "tce1s2\|3031c89" "$D"; sed -n '/live = \[/,$p' "$D" | grep -v "startup\|env" | cut -c1-180
