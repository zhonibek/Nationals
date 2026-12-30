"""Where is the gap in loudness between LayerNorm per cell and LayerNorm per 32 cells? Needs PyTorch to open the weights; no network is run, 10 seconds.

    python paper/loudness_gap.py                    # writes paper/data/loudness-gap.json

Loudness is what one opened wall adds, divided by the size of the drive of the cells that receive the maze. The size of the drive is a product of four factors:

    level     the level of the loud cells: the 95th percentile of the activity in the two bottom layers, all that a cell of the bottom layer hears
    shape     the root mean square of the activity, divided by that level: smaller if more cells are quiet
    weights   the size of the recurrent weights that reach the bottom layer: the drive that unrelated signals of size one would give
    fit       what is left: how well the signals of neighbouring cells add up, compared with unrelated ones of the same size (for random signals it is 1.00 +- 0.01)

The drive contains the input as well. `heard` is the size of the input alone, over the 512 small mazes of the exchange, so that this part can be taken out.

A look, not a check, made after the verdict of the exchange (2026-12-30). It joins the records of the silence check (wall, drive) with those of the
exchange (level, shape) for the same 80 networks and reads the weights from the packets of the reading check. build_listen.py turns the factors into shares."""
import json
import math
import statistics as st
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from nglattice import exchange, heldout  # noqa: E402


def records(path: Path) -> dict:
    return {(e["study"], e["run"]): e for e in json.loads(path.read_text(encoding="utf-8"))["entries"]}


def main() -> None:
    runs, networks = HERE.parent / "runs", []
    usual, exchanged = records(runs / "silence/out/silence/measures.json"), records(runs / "exchange/out/measure/measures.json")
    mazes = torch.from_numpy(np.concatenate([x for x, _ in exchange.build(exchange.SMALL).values()]))
    with tempfile.TemporaryDirectory() as scratch, torch.no_grad():
        for group, study, run_dir in exchange.networks(runs / "reading", scratch, ("layernorm", "territory")):
            model, record, digest = heldout.load_model(run_dir, "cpu")
            a, b = usual[study, run_dir.name], exchanged[study, run_dir.name]
            assert digest == a["modelSha256"] == b["modelSha256"]
            mean = lambda e, key, get: st.fmean(get(s) for s in e[key].values())
            wall, drive = mean(a, "silence", lambda s: s["wallAdds"]), mean(a, "silence", lambda s: s["drive"])
            open_cell = model.encode.weight.detach().double().numpy()[:, 0, 0, 0]
            assert abs(math.sqrt(np.mean((open_cell - open_cell.mean()) ** 2)) - wall) < 1e-5
            kernel = model.neighbours.weight.detach().double().numpy()[:, :, 1:]  # its own layer and the one above; below there is nothing
            weights = math.sqrt(((kernel - kernel.mean(0, keepdims=True)) ** 2).sum() / len(kernel))
            level, shape = mean(b, "sets", lambda s: s["top"]), mean(b, "sets", lambda s: math.sqrt(np.mean(np.square(s["profile"]))))
            entering = model.encode(mazes).double()
            heard = float((entering - entering.mean(1, keepdim=True)).pow(2).mean().sqrt())
            factors = {"wall": wall, "drive": drive, "level": level, "shape": shape, "weights": weights, "fit": drive / (level * shape * weights), "heard": heard}
            networks.append({"group": group, "seed": record["seed"], **{k: round(v, 6) for k, v in factors.items()}})
    (HERE / "data" / "loudness-gap.json").write_text(json.dumps({"networks": networks}, indent=0) + "\n", encoding="utf-8", newline="\n")
    print({g: sum(n["group"] == g for n in networks) for g in ("layernorm", "territory")})


if __name__ == "__main__":
    main()
