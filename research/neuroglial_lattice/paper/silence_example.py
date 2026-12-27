"""One maze seen by one network of each kind: the activity of every cell, for the figure on silence. Needs PyTorch, a minute on a CPU.

    python paper/silence_example.py                 # writes paper/data/silence-example.json

Nothing is picked by eye: from each kind of network the one whose loudness in the silence check is the median of its kind (the lower of the
two middle ones), and the first maze of the reading check's first set. The figure itself is drawn by build_listen.py."""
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
from nglattice import heldout, reading, silence  # noqa: E402

KINDS = ("layernorm", "territory", "astro", "onecell")


def main() -> None:
    torch.set_num_threads(4)
    entries = json.loads((HERE.parent / "runs/silence/out/silence/measures.json").read_text(encoding="utf-8"))["entries"]
    x, y = reading.build(8)["read-in"]
    out = {"maze": x[0].astype(int).tolist(), "path": y[0].astype(int).tolist(), "networks": {}}
    with tempfile.TemporaryDirectory() as scratch:
        for name in silence.PACKETS:
            with zipfile.ZipFile(HERE.parent / f"runs/reading/{name}-packet.bin") as z:
                z.extractall(scratch, [n for n in z.namelist() if n.startswith("models/")])
        for kind in KINDS:
            group = sorted((e for e in entries if e["group"] == kind), key=lambda e: silence.value(e, "loudness"))
            e = group[(len(group) - 1) // 2]
            model, record, _ = heldout.load_model(Path(scratch) / "models" / e["study"] / e["run"], torch.device("cpu"))
            with torch.no_grad():
                encoded = model.encode(torch.from_numpy(x)).unsqueeze(2)
                sound = torch.cat([encoded, encoded.new_zeros(len(x), encoded.shape[1], model.config.depth - 1, *x.shape[-2:])], 2)
                h, total = torch.zeros_like(sound), 0.0
                state = model.astro.init_state(h) if model.astro is not None else None
                for t in range(1, reading.CHANGE + 1):
                    h, state = model.tick(h, sound, state)
                    if t > reading.CHANGE - reading.WINDOW:
                        total = total + h.pow(2).mean(1).sqrt() / reading.WINDOW
            out["networks"][kind] = {"study": e["study"], "run": e["run"], "seed": record["seed"], "loudness": silence.value(e, "loudness"),
                                     "quiet": silence.value(e, "quiet"), "activity": np.round(total[0].numpy(), 4).tolist()}
            print(kind, e["study"], e["run"], round(out["networks"][kind]["loudness"], 3), "median", round(st.median(silence.value(g, "loudness") for g in group), 3))
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data/silence-example.json").write_text(json.dumps(out), encoding="utf-8")


if __name__ == "__main__":
    main()
