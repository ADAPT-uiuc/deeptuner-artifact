"""Halide's table rows by quantity id, each over the retrained Adams 2019 baseline and over the shipped weights."""
from decimal import ROUND_HALF_UP, Decimal

KS = (1, 5, 10)
ARMS = ("DT-I", "DT-U")
NOT_YET = "not recorded yet"
PRINTED = {"DT-I": (0.99, 1.12, 1.11), "DT-U": (None, None, 0.94)}


def printed(v):
    """A printed value to two decimals, a half rounded up as a reader rounds it (0.855 gives 0.86)."""
    return str(Decimal(str(v)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def rows(system, get, main="paper"):
    """[(block, model, over, cells, n)]; get(id) -> {"value", "n"} or None; main: the models' block, a TITLES key."""
    def speedups(arm, what):
        got = [get(f"{system}.{arm}.{what}.top{k}") for k in KS]
        if not any(got):
            return None, ""
        n = next(x for x in got if x).get("n", "")
        return [f"{x['value']:.2f}" if x else "-" for x in got], "" if n == "" else f"{n:.0f}"

    out = []
    for arm in ARMS:
        (retrained, n), (shipped, m) = speedups(arm, "over_retrained"), speedups(arm, "over_baseline")
        if retrained is None and shipped is None:
            continue
        out.append((main, arm, "retrained", retrained or [NOT_YET], n))
        out.append((main, arm, "printed", [printed(v) if v else "-" for v in PRINTED[arm]], ""))
        out.append((main, arm, "shipped", shipped or [NOT_YET], m))
    cells, n = speedups("retrained", "over_baseline")
    if cells:
        out.append(("baseline", "retrained", "shipped", cells, n))
    return out


TITLES = {"paper": "DeepTuner's models", "trained": "the models trained here",
          "baseline": "the retrained Adams 2019 baseline"}
