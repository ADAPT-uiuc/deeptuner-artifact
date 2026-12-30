# WACO schedule generators

WACO's own SuperSchedule generators, unchanged, one per kernel:

| Kernel | Script |
|---|---|
| SpMM | `SpMM_SuperSchedule_Generator.py` |
| SDDMM | `SDDMM_SuperSchedule_Generator.py` |
| SpMV | `SpMV_SuperSchedule_Generator.py` |

```sh
export WACO_HOME=...                                  # holds dataset/<matrix>.csr
python SpMM_SuperSchedule_Generator.py MATRIX_LIST    # one matrix name per line
```

Each script draws 100 distinct schedules per matrix and writes them to `config/<matrix>.txt`, one per line:

```
isplit ksplit jsplit rankorder(6 names) i1f i0f k1f k0f paridx parnum parchunk
2 8 2 i1 i0 k1 k0 j1 j0 1 1 0 1 i1 48 8
```

SpMV has no `jsplit` and orders four names (`i1 i0 k1 k0`).

| Field | Meaning |
|---|---|
| `isplit`, `ksplit`, `jsplit` | split sizes of the three index variables |
| `rankorder` | the loop order over the split variables |
| `i1f`, `i0f`, `k1f`, `k0f` | the format flag (0 or 1) of each of the sparse operand's four levels |
| `paridx`, `parnum`, `parchunk` | the parallel loop, its thread count and its OpenMP chunk size |

`generate_test_schedules.py` is an earlier adaptation of the SpMM script. Nothing imports it.
DeepTuner's runs draw schedules from the same space through `deeptuner/waco/generator_space.py`.
