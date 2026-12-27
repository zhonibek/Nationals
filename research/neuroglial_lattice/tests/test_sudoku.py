import math
import unittest

import numpy as np

try:
    import torch
    import torch.nn.functional as F

    from nglattice import sudoku as s
except ImportError:
    torch = None


def valid(grid):
    return all(sorted(np.asarray(grid)[unit].tolist()) == list(range(1, 10)) for unit in s.UNITS)


def small(seeds=(1, 2, 3), pool="cell", gain=1.0, channels=8):
    return s.Networks(seeds, channels, pool, gain)


@unittest.skipIf(torch is None, "needs PyTorch")
class PuzzleTests(unittest.TestCase):
    def test_numbering(self):
        self.assertTrue((s.UNITS.sum(1) == 9).all() and (s.UNITS.sum(0) == 3).all())
        self.assertTrue((s.UNITS[18:, :] == (np.arange(81) // 9 == np.arange(9)[:, None])).all())
        self.assertEqual(sorted(zip(s.ROW.tolist(), s.COLUMN.tolist())), [(r, c) for r in range(9) for c in range(9)])
        box = lambda i: (s.ROW[i] // 3, s.COLUMN[i] // 3)
        self.assertTrue(all(box(9 * b + k) == box(9 * b) for b in range(9) for k in range(9)))

    def test_a_known_sudoku(self):
        # The puzzle of the Wikipedia article, row by row; singles solve it.
        rows = "530070000600195000098000060800060003400803001700020006060000280000419005000080079"
        answer = "534678912672195348198342567859761423426853791713924856961537284287419635345286179"
        order = s.ROW * 9 + s.COLUMN
        board, solution = (torch.tensor([[int(t[i]) for i in order]]) for t in (rows, answer))
        depth, grid = s.rounds(board)
        self.assertTrue(bool((grid == solution).all()) and valid(grid[0]) and int(depth[0]) > 1)
        self.assertEqual(int(s.rounds(solution)[0][0]), 0)
        hole = solution.clone(); hole[0, 40] = 0
        self.assertEqual(int(s.rounds(hole)[0][0]), 1)
        self.assertEqual(int(s.rounds(torch.zeros(1, 81, dtype=torch.long))[0][0]), -1)

    def test_puzzles_are_right_and_repeat(self):
        for low, high in ((1, 8), (9, 16)):
            boards, solutions, depths = s.make_puzzles(5, 12, low=low, high=high)
            self.assertEqual((boards.shape, solutions.shape, depths.shape), ((12, 81), (12, 81), (12,)))
            self.assertTrue(all(valid(g) for g in solutions) and ((boards == 0) | (boards == solutions)).all())
            self.assertTrue(((depths >= low) & (depths <= high)).all())
            depth, grid = s.rounds(torch.from_numpy(boards).long())
            self.assertTrue((depth.numpy() == depths).all() and (grid.numpy() == solutions).all())
            again = s.make_puzzles(5, 12, low=low, high=high)
            self.assertEqual(s.fingerprint(*again), s.fingerprint(boards, solutions, depths))

    def test_symmetric_copies(self):
        boards, solutions, depths = (torch.from_numpy(v).long() for v in s.make_puzzles(6, 10))
        u = torch.rand(4, 10, 34, generator=torch.Generator().manual_seed(0))
        x, y = s.copies(boards.expand(4, -1, -1), solutions.expand(4, -1, -1), u)
        self.assertTrue(all(valid(g) for g in y.flatten(0, 1)) and bool(((x == 0) | (x == y)).all()))
        self.assertTrue(torch.equal(s.rounds(x.flatten(0, 1))[0].view(4, 10), depths.expand(4, -1)))
        self.assertFalse(torch.equal(x[0], x[1]))
        self.assertTrue(torch.equal((x > 0).sum(-1), (boards > 0).sum(-1).expand(4, -1)))
        same, _ = s.copies(boards, solutions, torch.cat([torch.arange(9.), torch.arange(12.), torch.arange(12.), torch.zeros(1)]).expand(10, -1) / 20)
        self.assertTrue(torch.equal(same, boards))  # sorted numbers move nothing


@unittest.skipIf(torch is None, "needs PyTorch")
class NetworkTests(unittest.TestCase):
    def test_drive_is_own_row_column_box_and_board(self):
        nets = small()
        h, x = torch.rand(3, 2, 81, 8), torch.randint(0, 10, (3, 2, 81))
        got = nets.drive(h, nets.encode(x))
        u = torch.as_tensor(s.UNITS, dtype=torch.float32)
        for n in range(3):
            for b in range(2):
                want = h[n, b] @ nets.own[n] + nets.digit[n][x[n, b]] + nets.digit_bias[n] + nets.bias[n]
                for weight, part in ((nets.row, u[:9]), (nets.column, u[9:18]), (nets.box, u[18:])):
                    want = want + part.T @ (part @ h[n, b]) / 3 @ weight[n]
                self.assertLess(float((got[n, b] - want).detach().abs().max()), 1e-5)

    def test_pools(self):
        v = torch.randn(2, 3, 81, 8) * 3 + 1
        for name, cells in s.POOLS.items():
            nets = small((1, 2), name)
            with torch.no_grad():
                nets.scale.copy_(torch.rand_like(nets.scale)); nets.shift.copy_(torch.rand_like(nets.shift))
                groups = v.view(2, 3, 81 // cells, cells * 8)
                want = (groups - groups.mean(-1, keepdim=True)) / (groups.var(-1, keepdim=True, unbiased=False) + 1e-5).sqrt()
                self.assertLess(float((nets.norm(v) - (want.view_as(v) * nets.scale + nets.shift)).abs().max()), 1e-4)

    def test_gain_scales_the_board_only(self):
        quiet, loud = small(), small(gain=4.0)
        x = torch.randint(0, 10, (3, 2, 81))
        self.assertTrue(torch.allclose(loud.encode(x), 4 * quiet.encode(x)))
        h = torch.rand(3, 2, 81, 8)
        self.assertTrue(torch.allclose(loud.drive(h, 0 * quiet.encode(x)), quiet.drive(h, 0 * quiet.encode(x))))

    def test_side_by_side_is_the_same_as_alone(self):
        nets, x = small(pool="box"), torch.randint(0, 10, (3, 4, 81))
        h = nets.blank(4)
        for _ in range(5):
            h = nets.tick(h, nets.encode(x))
        for n in range(3):
            alone = nets.one(n)
            self.assertTrue(all(torch.equal(a[0], b[n]) for a, b in zip(alone.parameters(), nets.parameters())))
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(small((n + 1,), "box").parameters(), alone.parameters())))
            g = alone.blank(4)
            for _ in range(5):
                g = alone.tick(g, alone.encode(x[n:n + 1]))
            self.assertLess(float((alone.read(g) - nets.read(h)[n:n + 1]).detach().abs().max()), 1e-5)
        parts = [{"config": nets.one(n).config(), "seed": nets.seeds[n], "state_dict": nets.one(n).state_dict()} for n in range(3)]
        back = s.load(parts, "cpu")
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(back.parameters(), nets.parameters())) and back.seeds == nets.seeds)

    def test_optimizer_is_adamw_with_clipping_for_every_network(self):
        torch.manual_seed(0)
        for size in (0.01, 10.0):  # below and above the clipping threshold
            a = [torch.nn.Parameter(torch.randn(2, 4, 3)), torch.nn.Parameter(torch.randn(2, 1, 5))]
            rates, mine = torch.tensor([1e-3, 3e-3]), None
            singles = [[torch.nn.Parameter(p[n].detach().clone()) for p in a] for n in range(2)]
            library = [torch.optim.AdamW(ps, lr=float(rates[n]), weight_decay=0.0) for n, ps in enumerate(singles)]
            mine = s.Adam(a, rates)
            for _ in range(5):
                grads = [torch.randn_like(p) * size for p in a]
                for p, g in zip(a, grads):
                    p.grad = g.clone()
                norms = mine.step()
                for n in range(2):
                    for p, g in zip(singles[n], grads):
                        p.grad = g[n].clone()
                    self.assertAlmostEqual(float(torch.nn.utils.clip_grad_norm_(singles[n], 1.0)), float(norms[n]), places=3)
                    library[n].step()
            for n in range(2):
                self.assertTrue(all(torch.allclose(p[n], q, atol=1e-6) for p, q in zip(a, singles[n])))

    def test_training_learns_and_networks_do_not_mix(self):
        boards, solutions, _ = s.make_puzzles(7, 40)
        pool = tuple(torch.from_numpy(v).long() for v in (boards, solutions))
        sets = {"in": tuple(v[:8] for v in pool)}
        runs = {}
        for used in (0.0, 0.5):
            for seeds in ((1, 2), (2,)):
                nets, lines = small(seeds), []
                result = s.fit(nets, used, 3, [1e-3], pool, sets, lines.append, batch=4, draw_every=2)
                self.assertEqual((result["status"], result["steps"], result["finite"]), ("completed", 3, [True] * len(seeds)))
                self.assertEqual([r["kind"] for r in lines], ["train", "eval"])
                self.assertEqual(len(result["usual"]["in"]["4T"]["solved"]), len(seeds))
                runs[used, seeds] = nets
            together, alone = runs[used, (1, 2)], runs[used, (2,)]
            self.assertTrue(all(torch.allclose(p[1], q[0], atol=1e-6) for p, q in zip(together.parameters(), alone.parameters())))
        self.assertFalse(torch.allclose(runs[0.0, (2,)].own, runs[0.5, (2,)].own, atol=1e-9))
        self.assertTrue(math.isfinite(float(sum(p.sum() for p in together.parameters()))))

    def test_change_of_the_puzzle(self):
        nets = small((1, 2), "box", channels=16)
        boards, solutions, _ = s.make_puzzles(8, 7)
        x, y = (torch.from_numpy(v).long() for v in (boards, solutions))

        def by_hand(net, first, sounds, h=None):
            h, total = net.blank(1) if h is None else h, 0
            for t, sound in enumerate(sounds):
                h = net.tick(h, sound)
                total = total + (net.read(h).softmax(-1) if t >= len(sounds) - s.WINDOW else 0)
            return h, total.argmax(-1)[0, 0] + 1

        with torch.no_grad():
            nets.out.mul_(5)
            right = torch.stack([torch.stack([by_hand(nets.one(n), None, [nets.one(n).encode(x[i][None, None])] * 20)[1] for i in range(7)]) for n in range(2)])
            y = right[0].clone(); y[3] = 0  # what the first network says from a blank state is called right, but for puzzle 3
            r = s.change(nets, x, y, chunk=3, before=20, after=20)
            self.assertEqual(r["solved"]["blank"][0].tolist(), [True, True, False, True, True, True, True])
            self.assertEqual({t: v.shape for t, v in r["solved"].items()}, {t: (2, 7) for t in s.TREATMENTS})
            net = nets.one(1)
            for i in range(7):
                sound = [net.encode(x[j % 7][None, None]) for j in (i, i + 1, i + 2)]
                h, _ = by_hand(net, None, [sound[0]] * 20)
                for name, first in (("used", sound[1]), ("loud", sound[1] * 4), ("shaken", sound[2] * 4)):
                    got = by_hand(net, None, [first] * 16 + [sound[1]] * 4, h)[1]
                    self.assertEqual(bool((got == y[(i + 1) % 7]).all()), bool(r["solved"][name][1, i]))
            self.assertTrue(all(len(v) == 2 and all(0 <= a <= 1 for a in v) for v in (*r["shown"].values(), r["oldDigits"])))
            self.assertEqual((sorted(r["shown"]), len(r["loudness"])), (sorted(s.TREATMENTS), 2))
            self.assertTrue(all(0 <= b <= a < 1 for a, b in zip(r["quiet"], r["belowQuarter"])))
            loud = small((1, 2), "box", gain=4.0, channels=16)
            self.assertTrue(np.allclose(s.change(loud, x, y, before=14, after=14)["oneDigitAdds"], 4 * np.array(r["oneDigitAdds"])))


if __name__ == "__main__":
    unittest.main()
