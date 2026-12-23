#!/bin/sh
# Tycho compiles, without a warning, with none of its optional dependencies (Axon,
# Kino): what a script that reads recordings may hold; and with Kino but not Axon: what a
# notebook with a Python training holds (notebooks/python.livemd). Builds a throwaway
# project that depends on this checkout.
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
mkdir -p "$dir/lib"
cat > "$dir/mix.exs" <<EOF
defmodule Bare.MixProject do
  use Mix.Project
  def project, do: [app: :bare, version: "0.1.0", deps: [{:tycho, path: "$root"}]]
end
EOF
cd "$dir"
# A loss spike as a training in Python sends it, taken apart already: read without Axon.
spike='e = fn r, s -> %{row: r, index: 10 + r, loss: s * 9, share: s, norm: s, target: 1.0, prediction: 2.0, input: []} end
spike = %{step: 30, epoch: 0, loss: 9.0, median: 1.0, ratio: 9.0,
  flight: %{index: 3, explained: %{n: 4, examples: [e.(0, 0.1), e.(1, 0.8), e.(2, 0.05), e.(3, 0.05)], median_loss: 0.9, layers: []}}}
true = Tycho.Flight.explain(spike).text =~ "example 11 alone 80%"'
# A training written by hand, asked what a change would have done.
loop='train = fn s, run ->
  step = run.hyperparams.lr * (1 + 0.1 * :rand.uniform())
  {Nx.multiply(s, 1 - step), %{"loss" => Nx.mean(Nx.abs(s))}}
end
loop = Tycho.Loop.new(train, Nx.tensor([1.0, -2.0]), run: "hand", epochs: 4, hyperparams: [lr: 0.1])
fork = Tycho.Fork.start(loop)
[branch] = Tycho.Fork.fork(fork, [[lr: 0.2]], at: 1)
e = Tycho.WhatIf.ask(fork, [lr: 0.3], at: 1, epochs: 2, seeds: 3)
%Nx.Tensor{} = Tycho.Loop.run(loop)
%{^branch => %Nx.Tensor{}} = Tycho.Fork.await(fork, 10_000)
%{verdict: :helped, n: 3} = Tycho.WhatIf.await(fork, e.id, 10_000)
false = Code.ensure_loaded?(Axon)
true = (try do Tycho.Fork.start(run: "x", build: & &1, data: []) rescue e in ArgumentError -> e.message =~ "is not installed" end)'
# One whose loss jumps at step 30, by the third row of its batch: taken apart with its own functions.
jump='x = Nx.tensor([[1.0], [2.0], [3.0], [-1.0]])
predict = fn w, x -> Nx.multiply(x, w.a) end
mse = fn y, p -> Nx.mean(Nx.pow(Nx.subtract(y, p), 2)) end
train = fn w, run ->
  for i <- 1..40 do
    y = if i == 30, do: Nx.tensor([[1.1], [2.1], [90.0], [-1.1]]), else: Nx.multiply(x, 1.1)
    Tycho.Loop.step(run, %{"loss" => mse.(y, predict.(w, x))}, batch: {x, y}, params: w)
  end
  {w, %{"loss" => 1.0}}
end
jumps = Tycho.Flight.collect(run: "jump")
Tycho.Loop.run(Tycho.Loop.new(train, %{a: Nx.tensor(1.0)}, run: "jump", epochs: 1, flight: true))
[jump] = Tycho.Flight.spikes(jumps)
%{step: 30, batch: 29, examples: [%{row: 2} | _], carry: %{k: 1}} = Tycho.Flight.explain(jump, predict, mse)'
mix deps.get > /dev/null
mix deps.compile > /dev/null 2>&1 || true
if ! out=$(mix deps.compile tycho --force 2>&1); then
  echo "$out"
  exit 1
fi
if echo "$out" | grep -q "warning:"; then
  echo "$out"
  echo "Tycho compiles with warnings without its optional dependencies"
  exit 1
fi
mix run -e 'true = is_pid(Tycho.Python.listen(path: false))' > /dev/null
mix run -e "$spike" > /dev/null
mix run -e "$loop" > /dev/null
mix run -e "$jump" > /dev/null
echo "Tycho compiles and runs without Axon and Kino"

cat > "$dir/mix.exs" <<EOF
defmodule Bare.MixProject do
  use Mix.Project
  def project do
    [app: :bare, version: "0.1.0",
     deps: [{:tycho, path: "$root"}, {:kino, "~> 0.19"}]]
  end
end
EOF
mix deps.get > /dev/null
mix deps.compile > /dev/null 2>&1 || true
if ! out=$(mix deps.compile tycho --force 2>&1); then
  echo "$out"
  exit 1
fi
if echo "$out" | grep -q "warning:"; then
  echo "$out"
  echo "Tycho compiles with warnings with Kino and without Axon"
  exit 1
fi
mix run -e 'true = Code.ensure_loaded?(Tycho.Kino.WhatIf) and not Code.ensure_loaded?(Axon)' > /dev/null
mix run -e "$spike"'
true = Code.ensure_loaded?(Tycho.Kino.Flight)
try do
  Tycho.Kino.Flight.new(model: :m, loss: :l)
rescue
  e in ArgumentError -> true = e.message =~ "a loss of Axon, which is not here"
end' > /dev/null
mix run -e "$jump"'
%Kino.JS.Live{} = Tycho.Kino.Flight.new(run: "jump", model: predict, loss: mse)' > /dev/null
mix run -e "$loop"'
%Kino.JS.Live{} = Tycho.Kino.WhatIf.new(fork, changes: [[lr: 0.3]])
%Kino.JS.Live{} = Tycho.Kino.Fork.new(fork, variants: [[[lr: 0.3]]])' > /dev/null
echo "Tycho compiles and runs with Kino, without Axon"
