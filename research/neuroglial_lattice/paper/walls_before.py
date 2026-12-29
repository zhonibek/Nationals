"""How many of the walls that are about to change do the bottom layers show with their new status before the change? Needs PyTorch, a minute on a CPU.

    python paper/walls_before.py                    # writes paper/data/walls-before.json

The reading check says that 64 ticks after a change the bottom layers of the failing networks show 0.76 of the changed walls with their new status. This is
the floor of that measure: the same reading (each cell by the nearer of two means, that of open cells and that of walls, on the old maze), just before the
change. A look, not a check: the first eight LayerNorm networks of the reading check's packet, 32 mazes of each kind."""
import json
import statistics as st
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from nglattice import heldout, reading  # noqa: E402


def main() -> None:
    torch.set_num_threads(6)
    sets, networks = reading.build(32), []
    with tempfile.TemporaryDirectory() as scratch:
        with zipfile.ZipFile(HERE.parent / "runs/reading/reading-layernorm-packet.bin") as z:
            z.extractall(scratch, [n for n in z.namelist() if n.startswith("models/")])
        found = sorted(Path(scratch).glob("models/astro-confirm-*/run-*/run.json"))[:8]
        for path in found:
            model, record, _ = heldout.load_model(path.parent, torch.device("cpu"))
            assert record["variant"] == "leaky-layernorm"
            before, after = [], []
            for x_np, _ in sets.values():
                x = torch.from_numpy(x_np)
                opened, new = x[:, 0] > 0.5, x.roll(-1, 0)[:, 0] > 0.5

                def inject(maze):
                    e = model.encode(maze).unsqueeze(2)
                    return torch.cat([e, e.new_zeros(len(maze), e.shape[1], model.config.depth - 1, *maze.shape[-2:])], 2)

                def shown(h):
                    view = h[:, :, :reading.BOTTOM].flatten(1, 2).permute(0, 2, 3, 1)
                    says = (view - middle[0]).pow(2).sum(-1) < (view - middle[1]).pow(2).sum(-1)
                    return float((says == new)[opened != new].double().mean())

                with torch.no_grad():
                    older, newer = inject(x), inject(x.roll(-1, 0))
                    h = torch.zeros_like(older)
                    for _ in range(reading.CHANGE):
                        h, _state = model.tick(h, older, None)
                    old = h[:, :, :reading.BOTTOM].flatten(1, 2).permute(0, 2, 3, 1)
                    middle = [old[mask].mean(0) for mask in (opened, ~opened)]
                    before.append(shown(h))
                    for _ in range(reading.READ_AT):
                        h, _state = model.tick(h, newer, None)
                    after.append(shown(h))
            networks.append({"seed": record["seed"], "beforeTheChange": round(st.fmean(before), 4), "ticks64After": round(st.fmean(after), 4)})
            print(networks[-1], flush=True)
    (HERE / "data" / "walls-before.json").write_text(json.dumps({"mazes": 2 * 32, "networks": networks}, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
