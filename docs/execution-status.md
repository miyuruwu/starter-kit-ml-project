# Execution status

Run artifacts are written to `results/`, which Git ignores. To note how a run can
be reproduced, add a record in this format:

```text
date: YYYY-MM-DD
policy: transfer
version: supervisory PID A2'
command: python -m smart_buildings.evaluate ...
score: ...
notes: ...
```
