# A training on another machine

The training runs on a GPU box, in a script or an `iex` session; the notebook runs on a
laptop. `Tycho.Remote` brings the training's events into the notebook, where every
widget draws them as if the training ran there, and sends Pause and Stop back.

## Through a node

Start the training in a distributed node, with a cookie:

```bash
# on the GPU box
elixir --name train@gpu-box.local --cookie secret train.exs
```

`train.exs` is an ordinary training with `Tycho.Axon.attach/2`. In the notebook
(whose Livebook runtime is a node too), render the widgets, then follow:

```elixir
Tycho.Kino.Progress.new()
Tycho.Kino.Health.new()
Tycho.Remote.follow(:"train@gpu-box.local", cookie: :secret)
```

A forwarder on the GPU box sends each event to the notebook, which emits it again. Both
machines must reach each other (epmd on port 4369 and the distribution ports; an SSH
tunnel or a VPN works), and both need the same Tycho.

If the connection drops, the follower tries again every two seconds. Events in between
are lost, unless the training is recorded (next section): measured with a connection cut
for six seconds, 19 of 52 events did not arrive live, and all 52 arrived through the
recording, none twice. A Pause or Stop pressed while the node cannot be reached is sent
as soon as it is back, and the log says so.

## Through a recording

A recorded training (`record:` of `Tycho.Axon.attach/2`, or `Tycho.record/2`)
can be read while it is written. From a folder both machines see (NFS, sshfs, a synced
folder):

```elixir
Tycho.Remote.tail("/mnt/gpu-box/runs/big.tycho")
```

or through the node, with the path on the GPU box's disk:

```elixir
Tycho.Remote.follow(:"train@gpu-box.local", recording: "runs/big.tycho")
```

Reading starts at the beginning of the file's last recording session (`from: :start`
reads every session, `from: :end` only what comes next). A notebook opened an hour into
the training still draws the whole curve, and through the node a dropped connection
resumes where it left off. A recording deleted and written again at the same path is
read again from its start.

## Pause and Stop

Whatever calls `Tycho.Control.request/2` reaches the followed trainings: the buttons
of `Tycho.Kino.Progress`, the automatic stop of `Tycho.Kino.Health`, a
`Tycho.Search` ending a trial. Through a node, the request is applied there. Through
a recording, it is written to `<path>.control`, next to the recording; the recorder on
the GPU box reads that file every half second and applies it. The training sees it at
its next step, as if the button had been pressed over there. Through a node that is at
once; through the file, within the half second the recorder takes to read it: a training
that turned NaN was halted by `Tycho.Kino.Health` here at the step it turned, through the
node, and 20 steps of 15 ms later through the file.

A request goes only to the runs a follower has brought here: pausing a training of the
notebook's own node does not pause one with the same name on the GPU box.

The training says when it is held and when it goes on: a pause asked on its own machine, or by
somebody else who follows it, shows in `Tycho.Kino.Progress` here too.

## Two machines, or a run with the same name as one here

`:as` renames a followed run here, and the requests for the new name go to the original:

```elixir
Tycho.Remote.follow(:"train@gpu-a", run: "big", as: "big on A")
Tycho.Remote.follow(:"train@gpu-b", run: "big", as: "big on B")
Tycho.Kino.Compare.new()
```

Each event also carries `:remote`, the node or the path it came from.

## What crosses the network

An event with metrics is a few hundred bytes. An epoch event with weights carries the
whole model: for a hundred million parameters, 400 MB per epoch. So `follow/2` leaves
the weights on the node unless asked, and sends their count (`:params_count`) instead.
What the widgets need decides:

| Widgets | Need |
| --- | --- |
| Progress, Health, Compare, Runs, Performance, Seeds, Race | metrics only (the default) |
| Regression, Examples, Decision, Confusion, Embeddings, Samples, Attribution, Landscape, Sharpness | every layer: `params: true` |
| Histograms, GradientFlow, Network, Conv | the layers they draw: `params: ["dense_0", ...]` or `true` |

A recording holds what it was told to keep: record with `params: false` to keep the
weights out of the file (and off a shared folder). `tail/2` reads what is there, and
`params: false` drops the weights after reading.

## Where it stands

`Tycho.Remote.status/1` returns the source, whether it is connected, how many events
it has emitted, and the runs seen. Following the same node or path again replaces the
previous follower, so re-evaluating a cell does not double the events;
`Tycho.Remote.stop/1` ends it.

[`remote.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/remote.livemd) runs all of this on one computer: a second node plays the GPU
box.
