import json
from pathlib import Path
from lab import kernel,test
r=json.loads(Path("repro-local.json").read_text(encoding="utf-8"))
assert r["selfTest"]["ok"] and r["selfTest"]["tests"]==23
assert r["sha256"]=="8137cdf0949444f5e7cec215befc9391d768701c9dafc5f93adcf3d0e58ba708"
dot=kernel()
test(dot)
m=r["weights"]
assert len(m)==27 and all(len(row)==27 for row in m)
for i in range(27):
    t=[int(k==i) for k in range(27)]
    assert [dot(row,t) for row in m]==[row[i] for row in m]
assert (r["correct"],r["total"])==(16,39)
print("PASS: 729 native/JS logits; fixture 16/39")
