exec(open("presentation/_readme_gen.py", encoding="utf-8").read().replace('exec(open("presentation/_readme_text.py", encoding="utf-8").read())', ""))
exec(open("presentation/_readme_text1.py", encoding="utf-8").read())
exec(open("presentation/_readme_text2.py", encoding="utf-8").read())

s = open("README.md", encoding="utf-8").read()
i_ar = s.index("## Architecture"); i_qs = s.index("## Quick start"); i_fl = s.index("## End-to-end flows")
head = s[:i_fl]; flows = s[i_fl:i_ar]; tail = s[i_qs:]
i_res = head.index("## Results at a glance")
head = head[:i_res] + TOC + "\n" + head[i_res:]
head = head.rstrip() + "\n\n" + ONEPAGE + "\n"
route = '''### How events are routed to flows

```mermaid
flowchart TB
    E(["Held-out OOS event"]) --> N{"N_i"}
    N -- "at least 25" --> F1["Flow 1<br/>warm, strong evidence"]
    N -- "1 to 24" --> F2["Flow 2<br/>warm, thin evidence"]
    N -- "0" --> F3["Flow 3<br/>cold-start"]
    E --> SP{"alternatives out of stock<br/>at the node: top quartile?"}
    SP -- yes --> F4["Flow 4<br/>stock pressure"]
    E --> CF{"unguarded content-only<br/>AEP@5 at most 0.2?"}
    CF -- yes --> F5["Flow 5<br/>look-alikes not equivalent"]
```

Flows 1–3 partition the events by history; flows 4 and 5 are orthogonal cuts, so one event can belong to a history flow and to flow 4 and/or 5.
The seven pipeline stages measured in each flow are the ones documented in [Stage-by-stage flows](#stage-by-stage-flows).

'''
marker = "Populations overlap (a cold-start event can also be under stock pressure).\n"
assert marker in flows
flows = flows.replace(marker, marker + "\n" + route, 1)
out = head + ARCH + "\n" + STAGES + "\n" + flows.rstrip() + "\n\n" + MODELS + "\n" + METRICS + "\n" + tail.rstrip() + "\n\n" + PRESENT
open("README.md", "w", encoding="utf-8").write(out)
print(len(out.splitlines()), "lines")
