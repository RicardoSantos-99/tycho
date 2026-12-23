import os
import sys

# The package next to this folder, from wherever the tests are run.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import doctest
import importlib.util
import math
import random
import struct
import tempfile
import threading
import time
import unittest
import warnings
import unittest.mock

from tycho import Atom, Run, State, metric_name
from tycho import etf, run as run_module, state as state_module
from tycho.etf import decode, encode, frame, read_frames

A = Atom
HAS_TORCH = importlib.util.find_spec("torch") is not None


def load_tests(loader, tests, ignore):
    tests.addTests(doctest.DocTestSuite(etf))
    tests.addTests(doctest.DocTestSuite(run_module))
    tests.addTests(doctest.DocTestSuite(state_module))
    return tests


def recorded(path):
    """The events of a recording, with its headers."""
    return [decode(data) for data in read_frames(path, 0)[0]]


class Files(unittest.TestCase):
    """What happens to the file when something goes wrong around it."""

    def setUp(self):
        self.path = os.path.join(tempfile.mkdtemp(), "run.tycho")

    def content(self):
        with open(self.path, "rb") as f:
            return f.read()

    def train(self, name="a", epochs=2):
        run = Run(name, path=self.path, git=False, every=1).start(epochs=epochs)
        for _ in range(epochs):
            run.step(loss=1.0)
            run.epoch(validation_loss=1.0)
        return run

    def test_a_last_frame_that_is_not_all_there(self):
        self.train("first").done()
        whole = self.content()
        events = len(recorded(self.path))
        for cut in (1, 4, 40):
            with open(self.path, "wb") as f:
                f.write(whole[:-cut])
            self.train("second").done()
            frames = recorded(self.path)
            # All but the last event of the first one, then all of the second.
            self.assertEqual(len(frames), 2 * events - 1)
            self.assertEqual([f[2][A("run")] for f in frames if f[0] == "tycho_recording"],
                             ["first", "second"])

    def test_the_same_run_started_again(self):
        run = self.train(epochs=3)  # it failed here, and the cell runs again
        run.start(epochs=1)
        run.step(loss=2.0)
        run.epoch()
        run.done()
        frames = recorded(self.path)
        last = max(i for i, f in enumerate(frames) if f[0] == "tycho_recording")
        steps = [f[2][A("step")] for f in frames[last + 1:] if f[2][A("type")] == "step"]
        self.assertEqual(steps, [1])
        # One that goes on counts on, in a process of its own too.
        other = Run("a", path=self.path, git=False, every=1)
        other.start(epochs=1, epoch=3, steps_per_epoch=4).step(loss=2.0)
        self.assertEqual(recorded(self.path)[-1][2][A("step")], 13)
        other.done()
        run.start(epochs=1, epoch=1)
        run.step(loss=2.0)
        self.assertEqual(recorded(self.path)[-1][2][A("step")], 2)
        run.done()

    def test_a_file_that_is_something_else(self):
        for content in (b"some notes", b"", b"\x00\x00\x00\x04\x83\x77\x01a"):
            with open(self.path, "wb") as f:
                f.write(content)
            if content:
                with self.assertRaisesRegex(ValueError, "not a recording"):
                    self.train()
                self.assertEqual(self.content(), content)
            else:
                self.train().done()

    def test_a_full_disk_does_not_stop_the_training(self):
        run = self.train()
        sink = run._sinks[0]
        file = sink.file

        class Full:
            """Takes a few bytes more, and then nothing."""

            def write(self, data):
                file.write(data[:7])
                return 7

            def close(self):
                file.close()

        kept = len(recorded(self.path))
        sink.file = Full()
        with self.assertWarnsRegex(RuntimeWarning, "stopped recording"):
            self.assertTrue(run.step(loss=1.0))
        self.assertTrue(run.epoch(validation_loss=1.0))
        run.done()
        self.assertEqual(etf.ending(self.path), (os.path.getsize(self.path),) * 2)
        self.assertEqual(len(recorded(self.path)), kept)

    def test_a_damaged_file_is_not_one_with_its_last_write_cut(self):
        self.train()
        with open(self.path, "rb") as f:
            data = f.read()
        step = max(1, len(data) // 4000)
        for at in range(1, len(data), step):  # cut there, and then appended to
            with open(self.path, "wb") as f:
                f.write(data[:at] + data)
            try:
                whole, size = etf.ending(self.path)
            except ValueError as error:
                self.assertRegex(str(error), "damaged at byte|not a recording")
            else:
                self.assertLess(size - whole, 516)
        for at in range(1000, len(data), step):  # and just cut
            with open(self.path, "wb") as f:
                f.write(data[:at])
            self.assertEqual(etf.ending(self.path)[1], at)

    def test_the_first_process_of_several_writes(self):
        def train_as(**env):
            with unittest.mock.patch.dict(os.environ, {k: str(v) for k, v in env.items()}):
                run = self.train()
                # Each reads the requests: one that stopped alone would leave the others
                # waiting for it.
                with open(self.path + ".control", "ab") as f:
                    f.write(frame((A("tycho_control"), "a", A("stop"))))
                self.assertFalse(run._sinks[0].poll(True)[0] is None)
                run.done()

        train_as(WORLD_SIZE=2, RANK=0)
        events = len(recorded(self.path))
        self.assertGreater(events, 4)
        train_as(WORLD_SIZE=2, RANK=1)
        train_as(LOCAL_RANK=1)
        self.assertEqual(len(recorded(self.path)), events)

        # Once torch.distributed is on, it knows.
        class Distributed:
            is_initialized = staticmethod(lambda: True)
            get_rank = staticmethod(lambda: 3)

        torch = type(sys)("torch")
        torch.distributed = Distributed
        with unittest.mock.patch.dict(sys.modules, {"torch": torch}):
            self.assertFalse(run_module._is_first_process())
        self.assertTrue(run_module._is_first_process())


class Store:
    """torch.distributed's store, as far as the processes of a training share requests."""

    def __init__(self):
        self.d, self.lock = {}, threading.Lock()

    def set(self, key, value):
        with self.lock:
            self.d[key] = value

    def get(self, key):
        with self.lock:
            return self.d[key]

    def add(self, key, n):
        with self.lock:
            self.d[key] = self.d.get(key, 0) + n
            return self.d[key]

    def check(self, keys):
        with self.lock:
            return all(k in self.d for k in keys)


class DistributedTest(unittest.TestCase):
    """The processes of a distributed training, as threads that meet at every step (as
    DDP's all-reduce makes them): requests apply at the same step in each."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "d.tycho")

    def tearDown(self):
        self.dir.cleanup()

    def test_every_process_applies_a_request_at_the_same_step(self):
        processes = 3
        store, meet = Store(), threading.Barrier(processes)
        logs = [[] for _ in range(processes)]
        errors = []

        def train(rank):
            opt = Optimizer(0.1)
            # Only the first writes; the others' files are never read.
            path = self.path if rank == 0 else self.path + ".%d" % rank
            run = Run("d", path=path, every=2, git=False)
            run.start(epochs=4, steps_per_epoch=30, optimizer=opt)
            run._sync = run_module._Sync(store, rank, "d", "tycho/d/1/")
            try:
                for _ in range(4):
                    for _ in range(30):
                        meet.wait(timeout=5)  # the all-reduce of the step
                        time.sleep(0.005 * (1 + rank))  # not in step otherwise
                        logs[rank].append(("step", run.steps + 1, opt.param_groups[0]["lr"]))
                        if not run.step(loss=1.0):
                            logs[rank].append(("stop", run.steps))
                            return
                    meet.wait(timeout=5)
                    began = time.monotonic()
                    go = run.epoch(loss=1.0)
                    logs[rank].append(("epoch", run.steps, time.monotonic() - began > 0.2))
                    if not go:
                        logs[rank].append(("stop", run.steps))
                        return
            except threading.BrokenBarrierError:
                errors.append("process %d waited for the others in vain" % rank)
                meet.abort()
            finally:
                run.done()

        threads = [threading.Thread(target=train, args=(r,)) for r in range(processes)]
        for t in threads:
            t.start()

        def at_step(n):
            while not any(e[0] == "step" and e[1] >= n for e in logs[0]):
                time.sleep(0.005)

        at_step(10)
        control(self.path, "d", (A("change"), b"a", (A("learning_rate"), 0.02)))
        at_step(25)
        control(self.path, "d", A("pause"))
        time.sleep(0.4)
        control(self.path, "d", A("resume"))
        at_step(70)
        control(self.path, "d", A("stop"))
        for t in threads:
            t.join(20)
        self.assertEqual(errors, [])
        self.assertTrue(all(log == logs[0] for log in logs), [log[-3:] for log in logs])
        rates = [e[2] for e in logs[0] if e[0] == "step"]
        self.assertEqual(sorted(set(rates)), [0.02, 0.1])
        self.assertEqual(logs[0][-1][0], "stop")
        self.assertLess(logs[0][-1][1], 120)
        # One event of each, from the first process only.
        changes = [m for (_, _, m) in events(self.path)[1:] if m["type"] == "change"]
        self.assertEqual([(c["change"], c.get("value")) for c in changes],
                         [("learning_rate", 0.02), ("pause", None), ("resume", None)])
        self.assertEqual(events(self.path)[-1][2]["status"], "halted")

    def test_at_the_end_of_an_epoch_the_others_wait_for_the_first(self):
        store = Store()
        runs = []
        for rank in range(2):
            run = Run("e", path=self.path if rank == 0 else self.path + ".1", git=False)
            run.start(epochs=2, steps_per_epoch=1)
            run._sync = run_module._Sync(store, rank, "e", "tycho/e/1/")
            run.step(loss=1.0)
            runs.append(run)
        first, other = runs
        # Asked while the first waited for Tycho's decision on the epoch: the first
        # applies it there, the other as it ends that epoch too.
        control(self.path, "e", A("stop"))
        self.assertFalse(first.epoch(loss=1.0))
        self.assertFalse(other.epoch(loss=1.0))
        self.assertEqual((first.steps, other.steps), (1, 1))
        for run in runs:
            run.done()

    def test_the_first_without_a_run(self):
        # Every process but the first was given its Run: they go on, with a warning.
        run = Run("alone", path=self.path, git=False)
        run.start(epochs=1)
        run._sync = run_module._Sync(Store(), 1, "alone", "tycho/alone/1/")
        with unittest.mock.patch.object(run_module._Sync, "_alone", 0.2):
            with self.assertWarns(RuntimeWarning):
                self.assertTrue(run.epoch(loss=1.0))
        self.assertIsNone(run._sync)
        self.assertTrue(run.step(loss=1.0))
        run.done()

    @unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
    def test_torch_distributed(self):
        # Two real processes (torch.distributed over gloo, on the CPU), the second with a
        # Stop it cannot read but from the first.
        script = os.path.join(self.dir.name, "train.py")
        with open(script, "w") as f:
            f.write(TORCHRUN % {"package": os.path.dirname(os.path.dirname(os.path.abspath(
                __file__))), "path": self.path})
        import subprocess

        port = str(29500 + random.randrange(400))
        p = subprocess.Popen([sys.executable, "-m", "torch.distributed.run", "--nproc_per_node",
                              "2", "--master_port", port, script], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while not any(m.get("type") == "step" and m.get("step", 0) >= 20
                          for (_, _, m) in (events(self.path)[1:] if os.path.exists(self.path)
                                            else [])):
                self.assertIsNone(p.poll(), p.stdout.read() if p.poll() is not None else "")
                time.sleep(0.05)
            # Each read apart from the others would take each at its own step.
            for i, lr in enumerate([0.05, 0.04, 0.03, 0.02]):
                control(self.path, "dist", (A("change"), b"%d" % i, (A("learning_rate"), lr)))
                time.sleep(0.3)
            control(self.path, "dist", A("stop"))
            out, _ = p.communicate(timeout=30)
        finally:
            if p.poll() is None:  # a process waiting for the others forever, and its group
                os.killpg(p.pid, 9)
        self.assertEqual(p.returncode, 0, out.decode())
        ends = []
        for rank in (0, 1):
            with open("%s.end%d" % (self.path, rank)) as f:
                ends.append(f.read())
        # The same step, the same rate, the same weights.
        self.assertEqual(ends[0].split()[2:], ends[1].split()[2:])
        self.assertIn("0.02", ends[0])


TORCHRUN = """
import sys, time
sys.path.insert(0, %(package)r)
import torch, torch.distributed as dist, tycho
dist.init_process_group("gloo")
torch.manual_seed(0)
model = torch.nn.parallel.DistributedDataParallel(torch.nn.Linear(4, 1))
opt = torch.optim.SGD(model.parameters(), lr=0.1)
time.sleep(0.12 * dist.get_rank())  # their reads of the control file half a poll apart
run = tycho.Run("dist", path=%(path)r, every=2, git=False)
run.start(epochs=1000, optimizer=opt)
torch.manual_seed(dist.get_rank())
for step in range(100000):
    x = torch.randn(8, 4)
    loss = model(x).pow(2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    time.sleep(0.002 * (1 + dist.get_rank()))
    if not run.step(loss=loss):
        break
run.done()
weights = sum(float(p.double().sum()) for p in model.parameters())
# Each in its own file: two prints on one output may come mixed.
with open("%%s.end%%d" %% (%(path)r, dist.get_rank()), "w") as f:
    f.write(" ".join(map(str, ["end", dist.get_rank(), run.steps, opt.param_groups[0]["lr"],
                                 repr(weights)])))
dist.destroy_process_group()
"""


class Optimizer:
    def __init__(self, lr):
        self.param_groups = [{"lr": lr}, {"lr": lr * 10}]


class Scheduler:
    def __init__(self):
        self.base_lrs = [0.1, 1.0]


# A line fitted by SGD, in plain Python: what the branches of what_if need of a model and
# an optimizer (state_dict, load_state_dict, param_groups).
DATA = [(x / 50, 3 * x / 50 + 1 + random.Random(x).gauss(0, 0.3)) for x in range(-100, 100)]
VALIDATION = [(x / 10, 3 * x / 10 + 1) for x in range(-10, 10)]


class Line:
    def __init__(self):
        self.w, self.b = 0.0, 0.0

    def state_dict(self):
        return {"w": self.w, "b": self.b}

    def load_state_dict(self, d):
        self.w, self.b = d["w"], d["b"]

    def loss(self, data):
        return sum((self.w * x + self.b - y) ** 2 for x, y in data) / len(data)


class Sgd:
    def __init__(self, lr):
        self.param_groups = [{"lr": lr}]

    def state_dict(self):
        return {"param_groups": [dict(g) for g in self.param_groups]}

    def load_state_dict(self, d):
        self.param_groups = [dict(g) for g in d["param_groups"]]


def fit_epoch(model, opt, run):
    order = list(DATA)
    random.shuffle(order)
    for i in range(0, len(order), 20):
        batch = order[i:i + 20]
        gw = sum(2 * (model.w * x + model.b - y) * x for x, y in batch) / len(batch)
        gb = sum(2 * (model.w * x + model.b - y) for x, y in batch) / len(batch)
        lr = opt.param_groups[0]["lr"]
        model.w, model.b = model.w - lr * gw, model.b - lr * gb
        if not run.step(loss=model.loss(batch)):
            break


def events(path):
    frames, _ = read_frames(path, 0)
    return [decode(f) for f in frames]


def control(path, run, action):
    with open(path + ".control", "ab") as f:
        f.write(frame((A("tycho_control"), run, action)))


class EtfTest(unittest.TestCase):
    def test_round_trip(self):
        term = (A("x"), 1, -7, 2**70, -(2**40), 1.5, "é", b"\xff\x00", [], [1, [2]],
                {A("k"): {"s": None}}, True, False, None, tuple(range(300)))
        self.assertEqual(decode(encode(term)), term)
        self.assertEqual(decode(encode("a" * 5000)), "a" * 5000)  # compressed
        self.assertEqual(encode(1.0, compress=False)[:2], bytes([131, 70]))

    def test_floats_erlang_lacks(self):
        self.assertEqual(decode(encode([float("nan"), float("inf"), float("-inf")])),
                         ["nan", "infinity", "neg_infinity"])

    def test_partial_frames_wait(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "f")
            with open(p, "wb") as f:
                f.write(frame(1) + frame(2)[:5])
            frames, offset = read_frames(p, 0)
            self.assertEqual([decode(x) for x in frames], [1])
            self.assertEqual(read_frames(os.path.join(d, "none"), 3), ([], 3))


class RunTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "sub", "r.tycho")

    def tearDown(self):
        self.dir.cleanup()

    def test_examples(self):
        run = Run("ex", path=self.path, git=False)
        run.start(epochs=2)
        # Logits and one-hot labels, a probability of 0 (its margin is bounded), an index.
        ex = run.examples([[0, 1, 0], [1, 0, 0]], logits=[[0.0, 2.0, 0.0], [-50.0, 50.0, 0.0]],
                          index=(4, 9))
        self.assertEqual(ex["label"], [1, 0])
        self.assertEqual(ex["predicted"], [1, 1])
        self.assertEqual(ex["index"], [4, 9])
        self.assertAlmostEqual(ex["p"][0], math.exp(2) / (math.exp(2) + 2))
        self.assertAlmostEqual(ex["margin"][0], 2.0)
        self.assertAlmostEqual(ex["margin"][1], math.log(1e-7))
        self.assertAlmostEqual(ex["confidence"][1], 1.0)
        run.epoch(loss=1.0)
        run.done()

        _, m, meta = events(self.path)[2]
        self.assertEqual((m, meta["type"], meta["epoch"]), ({}, "examples", 0))
        self.assertEqual(meta["examples"]["index"], [4, 9])
        self.assertEqual(meta["examples"]["label"], [1, 0])

        for bad in [dict(), dict(probs=[[1.0, 0.0]], logits=[[1.0, 0.0]])]:
            with self.assertRaisesRegex(ValueError, "probs= or logits="):
                run.examples([0], **bad)
        with self.assertRaisesRegex(ValueError, "rows of probabilities"):
            run.examples([0, 1], probs=[[0.5, 0.5]])
        with self.assertRaisesRegex(ValueError, "out of the 2 classes"):
            run.examples([2], probs=[[0.5, 0.5]])
        with self.assertRaisesRegex(ValueError, "index"):
            run.examples([0], probs=[[0.5, 0.5]], index=[1, 2])
        # Scores that are not probabilities; the one column of a sigmoid, and its logit.
        with self.assertRaisesRegex(ValueError, "logits="):
            run.examples([0, 1], probs=[[-1.0, 2.0], [0.1, 0.9]])
        self.assertEqual([round(p, 4) for p in run.examples([0, 1], probs=[0.2, 0.9])["p"]],
                         [0.8, 0.9])
        self.assertAlmostEqual(run.examples([1], logits=[[2.0]])["p"][0], 1 / (1 + math.exp(-2)))
        self.assertEqual(run.examples([0], probs=[[0.33, 0.33]])["p"], [0.5])
        # One column is the index; several that are not one-hot are no class.
        self.assertEqual(run.examples([[1], [0]], probs=[[0.5, 0.5]] * 2)["label"], [1, 0])
        for bad in [[1, 1, 0], [0.3, -2.0, 1.5], [0, 0, 0]]:
            with self.assertRaisesRegex(ValueError, "3 columns that are not one-hot"):
                run.examples([bad], probs=[[0.2, 0.3, 0.5]])

    def test_what_if(self):
        def training(path, what_if=None):
            model, opt = Line(), Sgd(0.01)
            run = Run("base", path=path, git=False)
            run.start(epochs=4, steps_per_epoch=10, optimizer=opt)

            def epoch(r):
                fit_epoch(model, opt, r)
                return {"validation_loss": model.loss(VALIDATION)}

            out, result = [], None
            for e in range(4):
                m = epoch(run)
                out.append(m["validation_loss"])
                run.epoch(**m)
                if what_if is not None and e == 1:
                    result = run.what_if(what_if, epoch, {"model": model, "optimizer": opt},
                                         seeds=3, epochs=2)
            run.done()
            return out, result

        # The training itself has no change: the same epoch function serves both.
        base = Run("x", path=self.path + ".x")
        self.assertEqual((base.change, base.role, base.seed), ({}, None, None))
        random.seed(0)
        plain, _ = training(self.path + ".a")
        random.seed(0)
        with_it, r = training(self.path, {"lr": 0.05})
        # The training goes on as if the experiment had not happened.
        self.assertEqual(plain, with_it)
        self.assertEqual((r["id"], r["label"], r["epoch"], r["epochs"], r["metric"]),
                         (1, "learning_rate=0.05", 1, 2, "validation_loss"))
        self.assertEqual([p["seed"] for p in r["pairs"]], [1, 2, 3])
        self.assertLess(r["diff"], 0)
        self.assertGreater(r["spread"], 0)

        evs = events(self.path)
        self.assertEqual(sum(1 for e in evs if e[0] == "tycho_recording"), 1)
        starts = [m for (_, _, m) in evs[1:] if m["type"] == "start"]
        self.assertEqual(len(starts), 7)
        b = starts[1]
        self.assertEqual(b["run"], "base \u203a what if 1: learning_rate=0.05 \u00b7 seed 1")
        self.assertEqual((b["epoch"], b["epochs"], b["learning_rate"]), (2, 4, 0.05))
        self.assertEqual(b["hyperparams"]["learning_rate"], 0.05)
        w = b["forked_from"]["what_if"]
        self.assertEqual((b["forked_from"]["run"], b["forked_from"]["epoch"]), ("base", 1))
        self.assertEqual((w["experiment"], w["role"], w["seed"], w["seeds"], w["epochs"]),
                         (1, "treatment", 1, [1, 2, 3], 2))
        self.assertEqual(w["variant"], {"learning_rate": 0.05})
        self.assertEqual(starts[2]["run"], "base \u203a what if 1: placebo \u00b7 seed 1")
        fork = [m for (_, _, m) in evs[1:] if m["type"] == "change"][0]
        self.assertEqual((fork["change"], len(fork["variants"])), ("fork", 6))

        # A change that changes nothing: each treatment ends where its placebo does.
        random.seed(0)
        _, same = training(self.path + ".b", {"learning_rate": 0.01})
        self.assertTrue(all(p["treatment"] == p["placebo"] for p in same["pairs"]))

        run = Run("early", path=self.path + ".c", git=False)
        run.start()
        state = {"model": Line()}
        with self.assertRaisesRegex(RuntimeError, "after run.epoch"):
            run.what_if({"lr": 1}, lambda b: {}, state)
        run.epoch(loss=1.0)
        with self.assertRaisesRegex(ValueError, "needs a change"):
            run.what_if({}, lambda b: {}, state)
        with self.assertRaisesRegex(ValueError, "seeds"):
            run.what_if({"lr": 1}, lambda b: {}, state, seeds=1)
        with self.assertRaisesRegex(TypeError, "state_dict"):
            run.what_if({"lr": 1}, lambda b: {}, {"model": object()})
        with self.assertRaisesRegex(TypeError, "train"):
            run.what_if({"lr": 1}, None, state)
        run.done()

    def test_a_branch_that_fails_leaves_the_training_as_it_was(self):
        model, opt = Line(), Sgd(0.01)
        run = Run("base", path=self.path, git=False)
        run.start(optimizer=opt)
        fit_epoch(model, opt, run)
        run.epoch(loss=1.0)
        before = (model.w, model.b, random.getstate())

        def boom(branch):
            fit_epoch(model, opt, branch)
            raise ZeroDivisionError("in the branch")

        with self.assertRaises(ZeroDivisionError):
            run.what_if({"lr": 0.5}, boom, State(model=model, optimizer=opt))
        self.assertEqual((model.w, model.b, random.getstate()), before)
        self.assertEqual(opt.param_groups[0]["lr"], 0.01)
        run.done()
        dones = [m for (_, _, m) in events(self.path)[1:] if m["type"] == "done"]
        self.assertEqual([d["status"] for d in dones], ["failed", "completed"])

    def test_asked_from_tycho(self):
        # As Tycho.WhatIf.ask/3 sends them through the control file.
        def ask(kind, ref, change, **more):
            request = {A("ref"): ref, A("change"): {A(k): v for k, v in change.items()},
                       A("at"): None}
            request.update({A(k): v for k, v in more.items()})
            control(self.path, "base", (A("change"), ref.encode(), (A(kind), request)))

        model, opt = Line(), Sgd(0.01)
        seen = []

        def epoch(r):
            seen.append((r.name, dict(r.change)))
            fit_epoch(model, opt, r)
            return {"validation_loss": model.loss(VALIDATION)}

        run = Run("base", path=self.path, git=False)
        with self.assertRaisesRegex(ValueError, "go together"):
            run.start(train=epoch)
        with self.assertRaisesRegex(TypeError, "dict"):
            run.start(train=epoch, state=State(model=model))
        with self.assertRaisesRegex(TypeError, "state_dict"):
            run.start(train=epoch, state={"model": object()})
        run.start(epochs=6, steps_per_epoch=10, optimizer=opt, train=epoch,
                  state={"model": model, "optimizer": opt})
        ask("what_if", "r1", {"learning_rate": 0.05}, id=1, seeds=[1, 2], epochs=1)
        ask("what_if", "r2", {"learning_rate": 0.05}, id=2, seeds=2, epochs=1, at=2)

        def resume_later():
            # Asked while the training waits at the end of epoch 4: it runs there.
            time.sleep(0.2)
            ask("what_if", "r6", {"learning_rate": 0.001}, id=5, seeds=2, epochs=1)
            time.sleep(0.8)
            control(self.path, "base", A("resume"))

        for e in range(6):
            if e == 1:
                # Too late for epoch 0; and the training goes on with a change.
                ask("what_if", "r3", {"learning_rate": 0.05}, id=3, at=0)
                ask("adopt", "r4", {"learning_rate": 0.02, "noise": 0.5}, experiment=1)
                run._poll(force=True)
            if e == 3:
                # Number 1 is taken: the next one free.
                ask("what_if", "r5", {"learning_rate": 0.05}, id=1, seeds=2, epochs=1)
                run._poll(force=True)
            if e == 4:
                control(self.path, "base", A("pause"))
                run._poll(force=True)
                threading.Thread(target=resume_later).start()
            m = epoch(run)
            run.epoch(**m)
        run.done()
        self.assertEqual(opt.param_groups[0]["lr"], 0.02)
        self.assertEqual(run.change, {"learning_rate": 0.02, "noise": 0.5})

        evs = [m for (_, _, m) in events(self.path)[1:]]
        self.assertTrue(evs[0]["branchable"])
        starts = {}
        for m in evs:
            if m["type"] == "start" and "forked_from" in m:
                w = m["forked_from"]["what_if"]
                starts.setdefault(w["experiment"], (w.get("asked"), m["forked_from"]["epoch"]))
        self.assertEqual(starts, {1: ("r1", 0), 2: ("r2", 2), 4: ("r5", 3), 5: ("r6", 4)})
        changes = [(m["change"], m.get("asked"), m.get("value"), m.get("error"))
                   for m in evs if m["type"] == "change" and m["change"] != "fork"]
        self.assertEqual(changes, [
            ("what_if", "r3", None, "epoch 0 had ended when it was asked"),
            ("adopt", "r4", "learning_rate=0.02, noise=0.5", None),
            ("learning_rate", None, 0.02, None),
            ("pause", None, None, None),
            ("resume", None, None, None),
        ])
        # The branches of experiment 2 train with what the training adopted.
        two = sorted({(n, tuple(sorted(c.items()))) for n, c in seen if "what if 2:" in n})
        self.assertEqual([dict(c) for _, c in two], [
            {"learning_rate": 0.05, "noise": 0.5}, {"learning_rate": 0.05, "noise": 0.5},
            {"learning_rate": 0.02, "noise": 0.5}, {"learning_rate": 0.02, "noise": 0.5},
        ])
        # It waited a second there, and says so with its next epoch.
        held = [m.get("held") for m in evs if m["type"] == "epoch" and m["run"] == "base"]
        self.assertGreater(max(h or 0 for h in held), 0.9, held)
        # The experiment asked during the pause ran before epoch 5 of the training.
        names = [m["run"] for m in evs if m["type"] == "epoch"]
        self.assertLess(max(i for i, n in enumerate(names) if "what if 5:" in n),
                        names.index("base", len(names) - 2))

    def test_asked_of_a_training_that_cannot_branch(self):
        run = Run("plain", path=self.path, git=False)
        run.start()
        self.assertNotIn("branchable", events(self.path)[1][2])
        run._apply((A("what_if"), {A("ref"): "r", A("change"): {A("lr"): 0.1}}))
        run._apply((A("what_if"), "not a request"))
        run.epoch(loss=1.0)
        run.done()
        errors = [m.get("error") for (_, _, m) in events(self.path)[1:] if m["type"] == "change"]
        self.assertEqual(errors, ["this training cannot be asked: give train= and state= "
                                  "to start()"])

    def test_the_end_of_an_epoch_waits_for_tycho(self):
        sink = object.__new__(run_module._Pythonx)
        sink.box = run_module._Box("r")
        began = time.monotonic()
        sink.await_decision(3)  # Tycho never answered: no wait
        self.assertLess(time.monotonic() - began, 0.05)
        sink.box.push("run", [], -1)
        threading.Timer(0.15, lambda: sink.box.push("pause", [("learning_rate", 0.1)], 0)).start()
        sink.await_decision(0)
        self.assertGreater(time.monotonic() - began, 0.1)
        self.assertEqual((sink.box.status, sink.box.changes), ("pause", [("learning_rate", 0.1)]))
        wait, run_module._DECISION_WAIT = run_module._DECISION_WAIT, 0.1
        try:
            sink.await_decision(1)  # no answer: it stops waiting, for good
        finally:
            run_module._DECISION_WAIT = wait
        self.assertIsNone(sink.box.decided)

    def test_loss_spikes(self):
        run = Run("fl", path=self.path, git=False)
        run.start(epochs=2, steps_per_epoch=30, flight={"keep": 1, "window": 20})
        for i in range(1, 61):
            loss = 10.0 if i in (25, 27, 55) else 1.0 + (i % 5) / 10
            run.step(loss=loss)
            if i % 30 == 0:
                run.epoch()
        run.done()

        evs = [(m, meta) for (_, m, meta) in events(self.path)[1:]]
        spikes = [(m, meta) for m, meta in evs if meta["type"] == "spike"]
        # Step 27 is too close to 25; 55 is the second spike, beyond keep.
        self.assertEqual([meta["step"] for _, meta in spikes], [25, 55])
        (m, first), (_, second) = spikes
        self.assertEqual((m["loss"], first["epoch"], first["median"]), (10.0, 0, 1.2))
        self.assertAlmostEqual(first["ratio"], 10.0 / 1.2)
        self.assertEqual(len(first["window"]), 20)  # the steps before, as many as window
        self.assertEqual(first["flight"], {"index": 24})
        self.assertEqual((second["epoch"], second["flight"]), (1, None))

        findings = [meta for _, meta in evs if meta["type"] == "findings"]
        self.assertEqual([f["source"] for f in findings], ["flight", "flight"])
        self.assertTrue(all(f["wait"] for f in findings))
        self.assertEqual([f["findings"][0]["title"] for f in findings],
                         ["Loss spike at step 25", "2 loss spikes, the last at step 55"])
        self.assertIn("spikes at steps 25, 55.", findings[1]["findings"][0]["detail"])
        # The events Tycho decides on, numbered in order: the start, the spike, the
        # end of the epoch, the second spike, the end of the next.
        self.assertEqual([meta["decide"] for _, meta in evs if "decide" in meta],
                         [1, 2, 3, 4, 5])
        self.assertEqual([meta["type"] for _, meta in evs if "decide" in meta],
                         ["start", "findings", "epoch", "findings", "epoch"])

        for flight, error in [("x", TypeError), ({"model": object()}, ValueError),
                              ({"loss": len}, ValueError), ({"factor": 1}, ValueError),
                              ({"window": 10}, ValueError), ({"keep": -1}, ValueError),
                              ({"model": object(), "loss": 3}, TypeError),
                              ({"windo": 50}, ValueError)]:
            with self.assertRaises(error, msg=repr(flight)):
                Run("x", path=self.path, git=False).start(flight=flight)

    def test_a_hard_batch_now_and_then_is_not_a_spike(self):
        # A classifier late in training: most batches 0.02, one in seven 0.1 (5 times
        # the median, the usual), and one step at 2.
        run = Run("skew", path=self.path, git=False)
        run.start(flight=True)
        for i in range(1, 201):
            run.step(loss=2.0 if i == 150 else 0.1 if i % 7 == 0 else 0.02)
        run.done()
        spikes = [meta for (_, _, meta) in events(self.path)[1:] if meta["type"] == "spike"]
        self.assertEqual([meta["step"] for meta in spikes], [150])

    @unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
    def test_answers_of_several_columns(self):
        import torch
        from tycho.flight import explain

        torch.manual_seed(0)
        model, x = torch.nn.Linear(4, 3), torch.randn(5, 4)
        answers = lambda y, loss: [(e["target"], type(e["prediction"])) for e in
                                   read(explain(model, loss, (x, y)))["examples"]]
        mse, ce = torch.nn.functional.mse_loss, torch.nn.functional.cross_entropy
        read = lambda r: {str(k): [{str(a): b for a, b in e.items()} for e in v]
                          if str(k) == "examples" else v for k, v in r.items()}
        self.assertEqual(answers(torch.eye(3)[[2, 0, 1, 1, 0]], ce),
                         [(c, int) for c in [2, 0, 1, 1, 0]])
        # Three numbers a row are not one class.
        self.assertEqual(answers(torch.randn(5, 3), mse), [(None, type(None))] * 5)

    @unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
    def test_loss_spikes_taken_apart(self):
        import torch

        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Tanh(),
                                    torch.nn.Dropout(0.5), torch.nn.Linear(8, 1))
        model[2].eval()  # kept in eval mode by the training: it stays so
        opt = torch.optim.SGD(model.parameters(), lr=0.05)
        w = torch.tensor([[1.0], [-2.0], [0.5], [3.0]])
        loss_fn = torch.nn.functional.mse_loss
        run = Run("pt", path=self.path, git=False)
        run.start(epochs=1, steps_per_epoch=40,
                  flight={"model": model, "loss": loss_fn, "keep": 2})
        for i in range(40):
            x = torch.randn(16, 4)
            y = x @ w
            if i in (30, 36):
                y[5] = y[5] * 10 + 40  # a target typed wrong
            loss = loss_fn(model(x), y)
            opt.zero_grad()
            loss.backward()
            grads = [p.grad.clone() for p in model.parameters()]
            # Before optimizer.step(): the weights are those the step starts from.
            # The rows' indices in the data, as a shuffled training knows them.
            run.step(loss=loss.item(),
                     batch=(x, y, torch.arange(16) + 100 * i) if i != 36 else None)
            self.assertEqual([m.training for m in model], [True, True, False, True])
            for p, g in zip(model.parameters(), grads):
                self.assertTrue(torch.equal(p.grad, g))  # .grad as the training left it
            opt.step()
        run.epoch()
        run.done()

        spikes = [meta for (_, _, meta) in events(self.path)[1:] if meta["type"] == "spike"]
        self.assertEqual([s["step"] for s in spikes], [31, 37])
        x = spikes[0]["flight"]["explained"]
        self.assertEqual((spikes[0]["flight"]["index"], x["n"], len(x["examples"])), (30, 16, 16))
        shares = {e["row"]: e["share"] for e in x["examples"]}
        self.assertAlmostEqual(sum(shares.values()), 1.0, places=4)
        self.assertEqual(max(shares, key=shares.get), 5)
        self.assertGreater(shares[5], 0.5)
        self.assertGreater(x["examples"][5]["loss"], 10 * x["median_loss"])
        self.assertEqual((x["examples"][5]["row"], x["examples"][5]["index"]), (5, 3005))
        self.assertEqual(sorted(layer["name"] for layer in x["layers"]), ["0", "3"])
        self.assertEqual(spikes[1]["flight"],
                         {"index": 36, "error": "no batch: give batch=(x, y) to run.step()"})

        # In forward mode, the same shares as a backward pass per example (the lengths of
        # the largest only); and a model forward mode cannot go through takes that way.
        from tycho import flight as flight_module

        batch = (torch.randn(16, 4), torch.randn(16, 1) * 3)
        fast = flight_module.explain(model, loss_fn, batch)["examples"]
        along = flight_module._along
        flight_module._along = lambda *args: 1 / 0
        try:
            slow = flight_module.explain(model, loss_fn, batch)["examples"]
        finally:
            flight_module._along = along
        for f, b in zip(fast, slow):
            self.assertAlmostEqual(f["share"], b["share"], places=4)
            self.assertTrue(f["norm"] is None or abs(f["norm"] - b["norm"]) < 1e-4)
        self.assertEqual(sum(f["norm"] is None for f in fast), 16 - flight_module._NORMS)
        self.assertNotIn(None, [b["norm"] for b in slow])

        # A loss it cannot apply: the spike says why, and the training goes on.
        run = Run("bad", path=self.path + "2", git=False)
        run.start(flight={"model": model, "loss": lambda p, t: p.foo})
        for i in range(30):
            run.step(loss=1.0 if i not in (21, 27) else 9.0,
                     batch=(torch.randn(2, 4), torch.zeros(2, 1), [7] if i == 27 else None))
        run.done()
        spikes = [meta for (_, _, meta) in events(self.path + "2")[1:]
                  if meta["type"] == "spike"]
        self.assertIn("AttributeError", spikes[0]["flight"]["error"])
        self.assertEqual(spikes[1]["flight"]["error"],
                         "ValueError: batch: 1 indices for 2 rows")

    def test_through_a_recording_it_waits_for_its_follower(self):
        run = Run("fw", path=self.path, git=False)
        run.start(epochs=3, steps_per_epoch=1)
        began = time.monotonic()
        run.step(loss=1.0)
        self.assertTrue(run.epoch())  # no follower has answered: no wait
        self.assertLess(time.monotonic() - began, 0.1)

        # A follower (Tycho.Remote.tail) answers: the start and epoch 0 decided.
        control(self.path, "fw", (A("decided"), 2))
        run.step(loss=1.0)

        def decide():
            control(self.path, "fw", A("stop"))  # the decision's request, then the answer
            control(self.path, "fw", (A("decided"), 3))

        threading.Timer(0.15, decide).start()
        began = time.monotonic()
        self.assertFalse(run.epoch())  # it waited for the answer, and saw the stop
        self.assertGreater(time.monotonic() - began, 0.1)

        wait, run_module._DECISION_WAIT = run_module._DECISION_WAIT, 0.1
        try:
            run = Run("fw2", path=self.path + "2", git=False)
            run.start(epochs=2)
            control(self.path + "2", "fw2", (A("decided"), 1))
            run.step(loss=1.0)
            run._poll(force=True)
            run.epoch()  # no answer: it stops waiting, for good
            self.assertIsNone(run._sinks[0].decided)
        finally:
            run_module._DECISION_WAIT = wait
        run.done()

    @unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
    def test_where_it_trains(self):
        import torch

        # The device of the weights, not the devices this machine has.
        opt = torch.optim.SGD(torch.nn.Linear(2, 1).parameters(), lr=0.1)
        run = Run("cpu", path=self.path, git=False)
        run.start(optimizer=opt)
        run.done()
        self.assertEqual(events(self.path)[0][2]["backend"], "torch (cpu)")

    def test_events_as_attach_emits_them(self):
        opt = Optimizer(0.01)
        run = Run("py", path=self.path, every=2, hyperparams={"lr": 0.01, "obj": object()},
                  git=False)
        run.start(epochs=2, steps_per_epoch=4, optimizer=opt)
        for e in range(2):
            for s in range(4):
                self.assertTrue(run.step(loss=1.0 / (e * 4 + s + 1), acc=s / 4))
            run.epoch(val_loss=0.3, val_acc=0.8)
        run.done()

        evs = events(self.path)
        header = evs[0]
        self.assertEqual(header[0], "tycho_recording")
        self.assertEqual(header[1], 2)
        self.assertEqual(header[2]["run"], "py")
        self.assertEqual(header[2]["started_at"]["__struct__"], "Elixir.DateTime")

        kinds = [m["type"] for (_, _, m) in evs[1:]]
        self.assertEqual(kinds, ["start", "step", "step", "epoch", "step", "step", "epoch", "done"])
        _, _, start = evs[1]
        self.assertEqual((start["epochs"], start["iterations"], start["learning_rate"]), (2, 4, 0.01))
        self.assertEqual(start["hyperparams"]["lr"], 0.01)
        self.assertIsInstance(start["hyperparams"]["obj"], str)

        m, _, meta = evs[2][1], None, evs[2][2]
        self.assertAlmostEqual(m["loss"], (1 + 1 / 2) / 2)
        # The mean of the steps, as the loss: not the last one's.
        self.assertEqual(m["accuracy"], 0.125)
        self.assertEqual((meta["step"], meta["epoch"]), (2, 0))

        epoch, meta = evs[4][1], evs[4][2]
        self.assertAlmostEqual(epoch["loss"], sum(1 / i for i in range(1, 5)) / 4)
        self.assertEqual((epoch["validation_loss"], epoch["validation_accuracy"]), (0.3, 0.8))
        self.assertEqual((meta["epoch"], meta["step"]), (0, 4))
        self.assertEqual(evs[7][2]["epoch"], 1)
        self.assertEqual((evs[-1][2]["status"], evs[-1][2]["epoch"]), ("completed", 1))
        # Times go up from the start.
        ts = [t for (t, _, _) in evs[1:]]
        self.assertEqual(ts, sorted(ts))

    def test_a_loop_that_goes_on_after_a_stop_is_told(self):
        run = Run("on", path=self.path, git=False)
        run.start(epochs=5)
        run.step(loss=1.0)
        control(self.path, "on", A("stop"))
        run._poll(force=True)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertFalse(run.step(loss=1.0))
            self.assertFalse(run.epoch())  # the end of the epoch it was stopped in
        with self.assertWarnsRegex(RuntimeWarning, "both loops have to end"):
            self.assertFalse(run.epoch())
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # once
            self.assertFalse(run.epoch())
        run.done()

    def test_requests_from_the_control_file(self):
        opt, sched = Optimizer(0.1), Scheduler()
        checkpoints = []
        run = Run("ctl", path=self.path, git=False, on_checkpoint=checkpoints.append)
        # Before the run: not for it.
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        control(self.path, "ctl", A("stop"))
        run.start(epochs=3, optimizer=opt, scheduler=sched)
        self.assertTrue(run.check())

        control(self.path, "other", A("stop"))
        control(self.path, "ctl", (A("change"), b"id1", (A("learning_rate_by"), 0.5)))
        control(self.path, "ctl", (A("change"), b"id1", (A("learning_rate_by"), 0.5)))
        # As TrainViz (Tycho's name before) wrote its requests.
        with open(self.path + ".control", "ab") as f:
            f.write(frame((A("train_viz_control"), "ctl",
                           (A("change"), b"id2", (A("checkpoint"), "overfitting")))))
        run._poll(force=True)
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 0.05)
        self.assertAlmostEqual(opt.param_groups[1]["lr"], 0.5)
        self.assertEqual(sched.base_lrs, [0.05, 0.5])
        self.assertEqual(checkpoints, ["overfitting"])

        # Paused: step waits until resumed; then stopped.
        control(self.path, "ctl", A("pause"))
        later = threading.Timer(0.4, lambda: control(self.path, "ctl", A("resume")))
        later.start()
        began = time.monotonic()
        run._poll(force=True)
        self.assertTrue(run.step(loss=1.0))
        self.assertGreater(time.monotonic() - began, 0.3)
        control(self.path, "ctl", A("stop"))
        run._poll(force=True)
        self.assertFalse(run.step(loss=1.0))
        run.done()

        changes = [m for (_, _, m) in events(self.path)[1:] if m["type"] == "change"]
        self.assertEqual([(c["change"], c.get("value"), c.get("reason")) for c in changes],
                         [("learning_rate", 0.05, None), ("checkpoint", None, "overfitting"),
                          ("pause", None, None), ("resume", None, None)])
        self.assertEqual(events(self.path)[-1][2]["status"], "halted")

    def test_a_change_it_cannot_make(self):
        run = Run("no", path=self.path, git=False)
        run.start()
        run._apply((A("learning_rate"), 0.1))
        run._apply(A("checkpoint"))
        run.done()
        errors = [m.get("error") for (_, _, m) in events(self.path)[1:] if m["type"] == "change"]
        self.assertTrue(all(errors) and len(errors) == 2)

    def test_context_manager_and_nan(self):
        with self.assertRaises(RuntimeError):
            with Run("cm", path=self.path, every=1, git=False) as run:
                run.step(loss=float("nan"))
                raise RuntimeError("boom")
        evs = events(self.path)
        self.assertEqual(evs[2][1]["loss"], "nan")
        self.assertEqual(evs[-1][2]["status"], "failed")

    def test_a_new_rate_keeps_the_groups_proportions(self):
        opt = Optimizer(0.1)
        run = Run("groups", path=self.path, git=False)
        run.start(optimizer=opt)
        run._apply((A("learning_rate"), 0.05))
        self.assertEqual([g["lr"] for g in opt.param_groups], [0.05, 0.5])
        self.assertEqual(run.learning_rate(), 0.05)
        with self.assertRaises(ValueError):
            run.done("finished")
        run.done()

    def test_which_way_a_metric_is_better(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.tycho")
            run = Run("m", path=path, modes={"val/moves": "min"}, git=False)
            run.start(epochs=1)
            run.epoch(val_moves=3)
            run.done()
            metas = [f[2] for f in events(path)[1:]]  # after the header
            self.assertEqual(len(metas), 3)
            for meta in metas:
                self.assertEqual(meta[A("modes")], {"validation_moves": A("min")})
            # Without it, nothing is added to the events.
            run = Run("n", path=path, git=False)
            run.start(epochs=1)
            run.done()
            self.assertNotIn(A("modes"), events(path)[-1][2])
        for wrong in ({"moves": "lower"}, "min"):
            with self.assertRaises(ValueError):
                Run("m", path="m.tycho", modes=wrong)

    def test_metric_names(self):
        self.assertEqual([metric_name(n) for n in ["val_loss", "eval_loss", "val/acc", "train_loss",
                                                   "acc", "f1"]],
                         ["validation_loss", "validation_loss", "validation_accuracy", "loss",
                          "accuracy", "f1"])

    def test_odd_requests_are_refused_with_what_was_expected(self):
        refused = [
            (lambda: Run(None, path=self.path), "a run needs a name"),
            (lambda: Run("", path=self.path), "a run needs a name"),
            (lambda: Run("a", path=self.path, every=0), "every: a number of steps"),
            (lambda: Run("a", path=self.path, every="x"), "every: a number of steps"),
            (lambda: Run("a", path=self.path, hyperparams=[1]), "hyperparams: a dict"),
            (lambda: Run("a", path=self.path, on_checkpoint=3), "on_checkpoint: a function"),
            (lambda: Run("a", path=self.dir.name), "got a folder"),
            (lambda: Run("a", pid=object()), "pid= sends the events through Pythonx"),
            (lambda: Run("a", path=self.path, git=False).start(epochs=0), "epochs: a number"),
            (lambda: Run("a", path=self.path, git=False).start(steps_per_epoch=-5),
             "steps_per_epoch: a number"),
            (lambda: Run("a", path=self.path, git=False).start(optimizer=3), "optimizer: a PyTorch"),
            # A loss of each example, not their mean: once dropped without a word.
            (lambda: Run("a", path=self.path, git=False).step(loss=[0.5, 0.2]), "loss: one number"),
            (lambda: Run("a", path=self.path, git=False).epoch(val_acc=[1, 2]),
             "val_acc: one number"),
            (lambda: Run("a", path=self.path, git=False).start(model=3), "model: a PyTorch module"),
            (lambda: Run("a", path=self.path, git=False).examples([2.7], probs=[[0.1, 0.2, 0.7]]),
             "labels: class indices"),
            (lambda: Run("a", path=self.path, git=False).examples([0], probs=[[[0.5, 0.5]]]),
             "a row of numbers per example"),
        ]
        for f, message in refused:
            with self.assertRaises((ValueError, TypeError, RuntimeError)) as caught:
                f()
            self.assertIn(message, str(caught.exception))

        run = Run("w", path=self.path, git=False)
        run.start()
        run.epoch(loss=1.0)
        with self.assertRaisesRegex(ValueError, "a learning rate is a number above 0"):
            run.what_if({"lr": -1}, lambda b: {}, {"line": Line()})
        with self.assertRaisesRegex(TypeError, "seeds: a number of pairs"):
            run.what_if({"lr": 0.1}, lambda b: {}, {"line": Line()}, seeds=2.5)
        run.done()

    def test_what_comes_after_the_end_goes_nowhere(self):
        run = Run("end", path=self.path, every=1, git=False)
        run.start()
        run.done()
        with self.assertWarnsRegex(RuntimeWarning, "is done"):
            run.step(loss=1.0)
        run.epoch(loss=1.0)
        self.assertEqual([m["type"] for (_, _, m) in events(self.path)[1:]], ["start", "done"])

    def test_needs_a_destination(self):
        with self.assertRaises(ValueError):
            Run("x")


if __name__ == "__main__":
    unittest.main()
