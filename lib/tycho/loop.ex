defmodule Tycho.Loop do
  @moduledoc """
  A training you wrote yourself, told one epoch at a time: so that it can be forked
  (`Tycho.Fork`), asked "what if?" (`Tycho.WhatIf`) and stopped, as one of `Axon.Loop` is.

  > #### Experimental {: .warning}
  >
  > Its functions and options may still change in a 0.x version.

  To branch from the end of an epoch, a training has to be something that can be started
  there again: a state, and a function that trains one epoch from it. Nothing else is asked:
  the state is any term (weights and the optimizer's state, a population, a game), and the
  function is yours.

      train = fn state, run ->
        lr = run.hyperparams.learning_rate
        {x, y} = shuffle(data, Tycho.Loop.key(run))

        {params, loss} = my_epoch(state.params, x, y, lr)
        {%{state | params: params}, %{"loss" => loss, "validation_loss" => validate(params)}}
      end

      loop =
        Tycho.Loop.new(train, %{params: params},
          run: "base",
          epochs: 30,
          hyperparams: [learning_rate: 1.0e-2],
          params: & &1.params
        )

      fork = Tycho.Fork.start(loop)
      Tycho.WhatIf.ask(fork, [learning_rate: 3.0e-3], at: 12, epochs: 3, seeds: 3)
      Tycho.Kino.WhatIf.new(fork, changes: [[learning_rate: 3.0e-3]])

      Tycho.Loop.run(loop)

  `run/2` trains every epoch, emits the events the widgets listen to (`:start`, `:epoch`,
  `:change`, `:checkpoint`, `:done`: no `Tycho.emit/2` of yours is needed) and returns the
  final state. Without a fork it is a plain way to have a hand-written training followed,
  paused and stopped.

  ## The function

  `train.(state, run)` returns `{state, metrics}`: the state after the epoch and its
  measurements (numbers or scalar tensors). `run` says which training this is, as the same
  function trains the base and every branch:

    * `run.hyperparams`: the `:hyperparams` given, with the branch's change. **Read there
      what can change**: a value written in the function is the same in every branch. Only
      what is declared in `:hyperparams` can be changed;
    * `run.epoch`, from 0, and `run.epochs`, how many there are;
    * `run.name`;
    * `run.seed`: in a branch of `Tycho.WhatIf`, the seed of its pair, else `nil`. It seldom
      needs to be read: see "Randomness".

  ## What lives in the state

  Some settings are not read at every epoch: an optimizer of `Polaris.Optimizers` keeps its
  learning rate in its own state, and another optimizer needs another state. `:on_change` is
  called once, when a setting changes, with the state and the new values:

      on_change: fn
        state, %{learning_rate: lr} ->
          %{state | optimizer: put_elem(state.optimizer, 0, %{scale: Nx.tensor(-lr)})}

        state, _ ->
          state
      end

  ## Randomness

  A treatment and its placebo have to see the same luck, and each pair its own. Before each
  epoch of a branch of `Tycho.WhatIf`, `:rand` is seeded from its seed and the epoch
  (`Enum.shuffle/1` and `Enum.random/1` use it), and `key/1` gives an `Nx.Random` key made of
  the same. An `Nx.Random` key kept in the state is the same in every branch: use `key/1`
  instead, or fold `run.seed` into it.

  Any other branch goes on from where the base's `:rand` was, so one without a change ends as
  the base does. With `:seed` the whole training is drawn from it, and repeats. A function that
  makes its own keys from a `:seed` in `:hyperparams` reads there the seed of the branch.

  ## Steps

  Within an epoch, `step/2` after each step reports its metrics and honors **Pause** and
  **Stop** at once, not at the end of the epoch:

      Enum.reduce_while(batches, state, fn batch, state ->
        {state, loss} = my_step(state, batch, lr)

        case Tycho.Loop.step(run, %{"loss" => loss}) do
          :continue -> {:cont, state}
          :stop -> {:halt, state}
        end
      end)

  ## The flight recorder

  With `flight: true`, a step whose loss jumps is a spike (see `Tycho.Flight` for when, and for
  the options). It reads the `"loss"` of every step. Given to `step/3`, the batch of the step
  and the weights it started from are kept when it is one, and tell which examples made it:

      {new, loss} = my_step(params, {x, y}, lr)
      Tycho.Loop.step(run, %{"loss" => loss}, batch: {x, y}, params: params)

      Tycho.Kino.Flight.new(run: "base", model: &predict/2, loss: &my_loss/2)

  `predict/2` takes the weights and the inputs, and `my_loss/2` the targets and what it
  predicted; an Axon model and the name of one of its losses do as well.

  ## Where the time goes

  `Tycho.Kino.Performance` times what is between two calls of `step/2`: the getting of a batch
  and the step on it, together. `data/2` around the batches tells them apart:

      Enum.reduce_while(Tycho.Loop.data(run, batches), state, fn batch, state -> ... end)

  What the function does after its last step (a validation, a mean) is a part of its own, and
  so are the `:params` and `:gradients` of the event. The first step, which compiles, is left
  out of the others, with what comes before it. Without `step/2`, only whole epochs are timed.
  The time the training waited for the widgets, which run the model too, is told apart as well.

  ## The validation loss, row by row

  A validation loss that goes up may be overfitting, or a few rows of the validation set.
  `Tycho.Health` tells one from the other with the loss of each row, 50 of them at least. Give
  it (a tensor `{rows}` or a list of numbers, the rows always in the same order) in place of
  the mean, which is what goes out as `"validation_loss"`:

      losses = Axon.Losses.categorical_cross_entropy(y_val, predict(params, x_val), reduction: :none)
      {state, %{"loss" => loss, "validation_loss" => losses}}

  ## Changes

  Between two epochs it takes what is asked with `Tycho.Control.change/2` (from
  `Tycho.Kino.Progress`, or by a finding of `Tycho.Diagnosis`): `{:learning_rate, x}` and
  `{:learning_rate_by, f}` when `:hyperparams` has a `:learning_rate`, `:checkpoint`, and the
  branches of a fork. A checkpoint keeps the state, and `run/2` trains on from one:

      best = Tycho.Checkpoint.load("runs/base.tycho", epoch: :last)
      Tycho.Loop.run(loop, from: best)

  ## Branches

  Each branch is a process of its own, with the base's `Nx` backend and compiler: the function
  runs in several of them at once. It must not count on what only the training's process has
  (its dictionary, an `ets` table it writes to).
  """

  alias Tycho.{Checkpoint, Control}

  # The places of the counters, after the three of Run.
  @last_end 4
  @epoch_start 5
  @first 6
  @split 7
  @interval 8
  @whole 16
  @free 24
  @waited 27
  @steps_before 28
  @held 29
  @counters 32

  @enforce_keys [:train, :state, :run, :epochs]
  defstruct [
    :train,
    :state,
    :run,
    :epochs,
    :params,
    :gradients,
    :on_change,
    :baseline,
    :seed,
    :record,
    :flight,
    hyperparams: %{},
    modes: %{},
    every: 10
  ]

  defmodule Run do
    @moduledoc false
    # What the function of a Tycho.Loop is given. `counter`: the steps done, whether the
    # epoch was cut short (and, for the end of a training that failed, its epoch), and the
    # times (see "Timing").
    defstruct [
      :name,
      :epoch,
      :epochs,
      :hyperparams,
      :seed,
      :key,
      :about,
      :every,
      :counter,
      :flight
    ]
  end

  @doc """
  A training: `train` trains one epoch (see the moduledoc) from `state`, the state it starts
  from. Options:

    * `:run`: its name (required);
    * `:epochs`: how many epochs it trains (required);
    * `:hyperparams`: a map or keyword list: the settings `train` reads from
      `run.hyperparams`, which are those a branch can change;
    * `:params`: `fn state -> weights end`, for the widgets that show them and the examples of
      `Tycho.WhatIf.examples/6`. The widgets read them by layer, with Axon's names:
      `%{"dense_0" => %{"kernel" => t, "bias" => t}}`; in any other shape they stay out of the
      events, and only the function given to `examples/6` in place of a model gets them.
      Without this option that function gets the state;
    * `:gradients`: `fn state -> gradients end`, by layer as the weights of `:params`, for
      `Tycho.Kino.GradientFlow` and the checks of vanishing and exploding gradients of
      `Tycho.Health`. It is called at the end of each epoch: compute there the gradients of
      the loss on a fixed sample, a few hundred rows, or return those of the last step if the
      state keeps them (`nil` when it has none yet). Leave out the layers you do not train:
      theirs would look vanished. The guide [Without Axon](without_axon.md) has one;
    * `:validation_labels`: the right classes of the validation rows (an index or a one-hot
      row for each, or for each pixel or token), for a classifier whose function returns a
      `"validation_accuracy"`: `Tycho.Health` says when it is hardly better than always
      giving the most common class;
    * `:on_change`: `fn state, change -> state end`, see "What lives in the state";
    * `:modes`: which way a metric is better, when its name does not say (`[regret: :min]`);
    * `:flight`: the flight recorder for loss spikes, `true` or
      `[factor: 4.0, window: 50, keep: 5]`: see "The flight recorder";
    * `:every`: `step/2` emits one of every so many (default 10);
    * `:seed`: see "Randomness";
    * `:record`: a folder, a file or options, as in `Tycho.Axon.attach/2`, for the base and
      its branches (in a folder, each has a file of its own).
  """
  def new(train, state, opts) do
    Tycho.Args.options!(
      opts,
      ~w(run epochs hyperparams params gradients validation_labels on_change modes every seed record flight)a,
      "Tycho.Loop.new/3"
    )

    function!(train, 2, "the first argument must be", "fn state, run -> {state, metrics} end")
    function!(opts[:params], 1, "params: must be", "fn state -> weights end")
    function!(opts[:gradients], 1, "gradients: must be", "fn state -> gradients end")
    function!(opts[:on_change], 2, "on_change: must be", "fn state, change -> state end")

    if train == nil, do: raise(ArgumentError, "Tycho.Loop.new/3 needs a function")

    if opts[:run] in [nil, ""],
      do: raise(ArgumentError, "Tycho.Loop.new/3 needs run:, its name")

    hyperparams!(Keyword.get(opts, :hyperparams, %{}))

    unless is_integer(opts[:epochs]) and opts[:epochs] > 0,
      do:
        raise(
          ArgumentError,
          "Tycho.Loop.new/3 needs epochs:, how many to train, got: #{inspect(opts[:epochs])}"
        )

    every = Keyword.get(opts, :every, 10)

    unless is_integer(every) and every > 0,
      do: raise(ArgumentError, "every: must be a number of steps, got: #{inspect(every)}")

    unless opts[:seed] == nil or is_integer(opts[:seed]),
      do: raise(ArgumentError, "seed: must be an integer, got: #{inspect(opts[:seed])}")

    %__MODULE__{
      train: train,
      state: state,
      run: to_string(opts[:run]),
      epochs: opts[:epochs],
      hyperparams: Map.new(Keyword.get(opts, :hyperparams, %{})),
      params: opts[:params],
      gradients: opts[:gradients],
      on_change: opts[:on_change],
      baseline: baseline!(opts[:validation_labels]),
      modes: Tycho.Metric.modes!(opts[:modes], "Tycho.Loop.new/3"),
      every: every,
      seed: opts[:seed],
      flight: Tycho.Flight.prepare!(opts[:flight]),
      record: Tycho.Recorder.prepare(opts[:record], "Tycho.Loop.new/3")
    }
  end

  # What a branch changes, and Tycho.Control, name settings with atoms.
  defp hyperparams!(hyper) do
    pairs =
      cond do
        is_map(hyper) and not is_struct(hyper) -> Map.to_list(hyper)
        is_list(hyper) -> hyper
        true -> [hyper]
      end

    unless Enum.all?(pairs, &match?({k, _} when is_atom(k), &1)),
      do:
        raise(
          ArgumentError,
          "Tycho.Loop.new/3: hyperparams: must be a map or keyword list of settings named " <>
            "with atoms (learning_rate: 1.0e-2), got: #{inspect(hyper, limit: 5)}"
        )
  end

  defp baseline!(nil), do: nil

  defp baseline!(labels) do
    labels = if is_list(labels) and labels != [], do: Nx.tensor(labels), else: labels

    Tycho.Baseline.of(labels) ||
      raise ArgumentError,
            "Tycho.Loop.new/3: validation_labels: must be classes, an index (0, 1, 2...) or a " <>
              "one-hot row for each validation row, got: #{inspect(labels, limit: 5)}"
  end

  defp function!(nil, _arity, _what, _shape), do: :ok

  defp function!(f, arity, what, shape) do
    unless is_function(f, arity),
      do: raise(ArgumentError, "Tycho.Loop.new/3: #{what} #{shape}, got: #{inspect(f)}")
  end

  @doc """
  Trains, and returns the final state (or the one it had when it was stopped). Options:

    * `:from`: a checkpoint (`Tycho.Checkpoint.load/2`) of this training: it goes on from the
      epoch after it, with the hyperparameters of the loop (where they are not those it had
      then, `:on_change` is told).
  """
  def run(%__MODULE__{} = loop, opts \\ []) do
    Tycho.Args.options!(opts, [:from], "Tycho.Loop.run/2")

    case opts[:from] do
      nil ->
        go(loop, own(loop.state), %{})

      from ->
        snapshot = snapshot!(from)

        if snapshot.epoch + 1 >= loop.epochs do
          snapshot.step_state
        else
          # Kept in memory, it goes on in the default backend.
          to = &Nx.backend_copy(&1, Nx.default_backend())
          state = Checkpoint.copy(snapshot.step_state, to)
          state = changed(loop, state, differing(loop.hyperparams, snapshot.hyperparams))
          go(loop, state, Map.take(snapshot, [:epoch, :steps, :rand]))
        end
    end
  end

  defp differing(new, was),
    do: for({k, v} <- new, Map.fetch(was, k) != {:ok, v}, into: %{}, do: {k, v})

  defp snapshot!(%{state: %{loop: true} = snapshot}), do: snapshot
  defp snapshot!(%{loop: true} = snapshot), do: snapshot

  defp snapshot!(other),
    do:
      raise(
        ArgumentError,
        "from: must be a checkpoint of a Tycho.Loop, got: #{inspect(other, limit: 5)}"
      )

  @doc false
  # A branch, from the snapshot of its parent: trains `epochs` more with `change` and returns
  # its final state. `about`: name, seed, forked_from.
  def branch(%__MODULE__{} = loop, snapshot, change, about, epochs) do
    hyper = snapshot.hyperparams
    new = differing(change, hyper)
    # A loop that reads its seed from its settings gets the branch's.
    seed = if about.seed && Map.has_key?(hyper, :seed), do: %{seed: about.seed}, else: %{}

    loop = %{
      loop
      | run: about.name,
        hyperparams: hyper |> Map.merge(new) |> Map.merge(seed),
        epochs: snapshot.epoch + 1 + epochs
    }

    from = snapshot |> Map.take([:epoch, :steps, :rand]) |> Map.merge(about)
    go(loop, changed(loop, own(snapshot.step_state), new), from)
  end

  @doc false
  # The weights a state has, for the widgets and the examples of an experiment.
  def weights(%__MODULE__{params: nil}, state), do: state
  def weights(%__MODULE__{params: params}, state), do: params.(state)

  @doc false
  # A change that names what the training does not read would train as its placebo does.
  def check_change(%__MODULE__{} = loop, change) do
    known = loop.hyperparams |> Map.keys() |> Enum.sort()

    case Map.keys(change) -- [:name, :seed | known] do
      [] ->
        :ok

      unknown ->
        {:error,
         "#{loop.run} has no setting #{Enum.map_join(unknown, ", ", &inspect/1)} to change: " <>
           if(known == [],
             do: "give Tycho.Loop.new/3 the hyperparams: that its function reads",
             else: "its hyperparams: are #{Enum.map_join(known, ", ", &inspect/1)}"
           )}
    end
  end

  @doc """
  An `Nx.Random` key for this epoch of this training: its own at every epoch, the same when
  the training is repeated (it comes from `:seed`, 0 by default), and in the branches of
  `Tycho.WhatIf` the same within each pair of seeds and another in the others.

      key = Tycho.Loop.key(run)
      {x, _} = Nx.Random.shuffle(key, x)
  """
  def key(%Run{key: seed, epoch: epoch} = run) do
    key = seed |> Nx.Random.key() |> Nx.Random.fold_in(epoch)
    if run.seed, do: Nx.Random.fold_in(key, Integer.mod(run.seed + 1, 2 ** 32)), else: key
  end

  def key(other), do: not_a_run!("key/1", other)

  @doc """
  Reports a step: `metrics` (a map, or a function that gives it, called only when it goes
  out: one step of every `:every`). Returns `:stop` when the training was asked to stop, else
  `:continue`; it waits here while the training is paused.

  The function should then return what it has: the epoch is not reported, and the training
  ends with that state.

  With the flight recorder (`flight:` in `new/3`) the metrics have the `"loss"`, read at every
  step, and `taken` is what to keep of a step whose loss jumps: `:batch`, its `{x, y}`, and
  `:params`, the weights it started from (a map).
  """
  def step(run, metrics \\ %{}, taken \\ [])

  def step(%Run{counter: c} = run, metrics, taken) do
    taken!(taken)
    :counters.add(c, 1, 1)
    step = :counters.get(c, 1)
    out? = rem(step, run.every) == 0

    # Reading a loss may be waiting for the step to be computed: it is time of the step.
    numbers =
      if out? or run.flight != nil do
        metrics = if is_function(metrics, 0), do: metrics.(), else: metrics
        numbers!(metrics, "Tycho.Loop.step/2")
      end

    ended = step_ended(c)

    if run.flight do
      watch(run, step, numbers, taken)
      add(c, 2, now() - ended)
    end

    if out? do
      began = now()
      meta = %{type: :step, epoch: run.epoch, step: step, run: run.name}
      meta = Map.put(meta, :timing, timing(c, @interval))
      for i <- 0..6, do: :counters.put(c, @interval + i, 0)
      Tycho.emit(numbers, Map.merge(run.about, meta))
      add(c, 2, now() - began)
    end

    asked = now()
    answer = Control.check(run.name, %{epoch: run.epoch, step: step})
    go_on = now()
    # A pause is time of nothing.
    :counters.add(c, @epoch_start, go_on - asked)
    :counters.put(c, @last_end, go_on)
    if answer == :stop, do: :counters.put(c, 2, 1)
    answer
  end

  def step(other, _metrics, _taken), do: not_a_run!("step/2", other)

  defp taken!(taken) do
    Tycho.Args.options!(taken, ~w(batch params)a, "Tycho.Loop.step/3")

    unless match?({_, _}, taken[:batch]) or taken[:batch] == nil,
      do:
        raise(
          ArgumentError,
          "Tycho.Loop.step/3: batch: must be {x, y}, got: #{inspect(taken[:batch], limit: 3)}"
        )

    params = taken[:params]

    unless params == nil or (is_map(params) and not is_struct(params, Nx.Tensor)),
      do:
        raise(
          ArgumentError,
          "Tycho.Loop.step/3: params: must be a map of the weights the step started from, got: " <>
            inspect(params, limit: 3)
        )
  end

  ## The flight recorder (see Tycho.Flight)

  # What it has seen of the losses is kept by the process that trains.
  defp watch(%Run{counter: c} = run, step, numbers, taken) do
    unless is_map_key(numbers, "loss"),
      do:
        raise(
          ArgumentError,
          "Tycho.Loop.step/2: flight: watches the \"loss\" of each step, and the metrics have " <>
            if(numbers == %{},
              do: "none",
              else: Enum.map_join(numbers, ", ", &inspect(elem(&1, 0)))
            )
        )

    key = {__MODULE__, c, :flight}
    about = Map.merge(run.about, %{run: run.name, epoch: run.epoch, step: step})
    kept = fn -> taken(taken, step - 1 - :counters.get(c, @steps_before)) end
    seen = Process.get(key) || Tycho.Flight.none_seen()
    Process.put(key, Tycho.Flight.seen(seen, run.flight, numbers["loss"], about, kept))
  end

  defp taken(taken, index) do
    case {taken[:batch], taken[:params]} do
      {batch, params} when batch == nil or params == nil ->
        missing = if batch == nil, do: "batch: {x, y}", else: "params:, the weights before it"
        %{index: index, error: "Tycho.Loop.step/3 was not given #{missing}"}

      {batch, params} ->
        %{index: index, batch: Checkpoint.copy(batch), model_state: before(params)}
    end
  rescue
    e in RuntimeError ->
      %{index: index, error: "its batch or the weights it started from are gone (#{e.message})"}
  end

  defp before(params) do
    case Checkpoint.copy(params) do
      %{__struct__: Axon.ModelState} = state -> state
      weights -> %{data: weights}
    end
  end

  @doc """
  Times the getting of the data, for `Tycho.Kino.Performance` to show it apart from the steps
  (see "Where the time goes"). `source` is what gives the batches, a list or a stream, and
  what comes back gives the same ones; or a function without arguments that makes something (a
  shuffle, a batch), called at once, and what it returns comes back.

      for batch <- Tycho.Loop.data(run, batches), do: ...

      batch = Tycho.Loop.data(run, fn -> read_batch(i) end)
  """
  def data(%Run{counter: c}, make) when is_function(make, 0) do
    :counters.put(c, @split, 1)
    began = now()
    made = make.()
    :counters.add(c, @waited, now() - began)
    made
  end

  def data(%Run{counter: c}, source) do
    :counters.put(c, @split, 1)
    # A function of an accumulator and a reducer is an enumerable. The time is that between
    # the end of the work on an element and the coming of the next.
    fn acc, reducer ->
      Process.put({__MODULE__, c}, now())

      source
      |> Enumerable.reduce(acc, fn element, acc ->
        :counters.add(c, @waited, now() - Process.get({__MODULE__, c}))
        reduced = reducer.(element, acc)
        Process.put({__MODULE__, c}, now())
        reduced
      end)
      |> resumed(c)
    end
  end

  def data(other, _source), do: not_a_run!("data/2", other)

  # Stream.zip/2 and such take one element at a time: what they do in between is not a wait.
  defp resumed({:suspended, acc, next}, c) do
    {:suspended, acc,
     fn command ->
       Process.put({__MODULE__, c}, now())
       command |> next.() |> resumed(c)
     end}
  end

  defp resumed(done, c) do
    Process.delete({__MODULE__, c})
    done
  end

  defp not_a_run!(fun, other),
    do:
      raise(
        ArgumentError,
        "Tycho.Loop.#{fun}: the first argument is the run the function of the loop was " <>
          "given (fn state, run -> ...), got: #{inspect(other, limit: 3)}"
      )

  ## Timing

  # In the counters, in native units. For the steps since the last step event, and for those
  # of the epoch: how many, the time between them, Tycho's own part, and the wait for data;
  # then what the widgets that ran a model (Tycho.Busy) took of that wait and of the
  # computation, and the time they were at it. In @free, of the steps that no widget held, how
  # many, their wait and their computation; in @held, those of the others since the last time
  # it was settled, and the time the widgets were at it.
  defp add(c, what, n) do
    :counters.add(c, @interval + what, n)
    :counters.add(c, @whole + what, n)
  end

  # The end of a step, told apart if it is the first. Gives when.
  defp step_ended(c) do
    t = now()
    took = t - :counters.get(c, @last_end)

    if :counters.get(c, @first) == 0 do
      # At least 1: 0 is none yet.
      :counters.put(c, @first, max(took, 1))
    else
      waited = min(:counters.get(c, @waited), took)
      add(c, 0, 1)
      add(c, 1, took)
      add(c, 3, waited)
      held(c, Tycho.Busy.overlap(t - took, t), [1, waited, took - waited])
    end

    :counters.put(c, @waited, 0)
    t
  end

  defp held(c, 0, step),
    do: for({n, i} <- Enum.with_index(step), do: :counters.add(c, @free + i, n))

  defp held(c, over, step),
    do: for({n, i} <- Enum.with_index(step ++ [over]), do: :counters.add(c, @held + i, n))

  # Up to a step event or the end of an epoch, so that it is all of one of each. Asked of each
  # apart, a few slow steps were lost in the mean of a whole epoch.
  defp settle(c) do
    [free, held] =
      for from <- [@free, @held],
          do: List.to_tuple(for i <- 0..2, do: :counters.get(c, from + i))

    over = :counters.get(c, @held + 3)
    {waited, slowed} = Tycho.Busy.lost(free, held, over)
    for {n, i} <- Enum.with_index([waited, slowed, over]), do: add(c, 4 + i, n)
    for i <- 0..3, do: :counters.put(c, @held + i, 0)
  end

  defp timing(c, from) do
    settle(c)

    [steps, took, overhead, data, waited, slowed, busy] =
      for i <- 0..6, do: :counters.get(c, from + i)

    first = :counters.get(c, @first)

    %{
      steps: steps,
      compute: seconds(took - data - slowed),
      # Not told apart, it is in the time of the steps.
      data: if(:counters.get(c, @split) == 1, do: seconds(data - waited)),
      overhead: seconds(overhead),
      widgets: seconds(waited + slowed),
      busy: seconds(busy),
      first_step: if(first > 0, do: seconds(first))
    }
  end

  defp epoch_began(c) do
    t = now()
    settle(c)
    for i <- 0..6, do: :counters.put(c, @whole + i, 0)
    # What was waited for after the last step, as the rows of a validation, is of no step.
    :counters.put(c, @waited, 0)
    :counters.put(c, @steps_before, :counters.get(c, 1))
    :counters.put(c, @epoch_start, t)
    :counters.put(c, @last_end, t)
  end

  # `steps`: how many the training had done when the epoch began.
  defp epoch_timing(c, steps) do
    ended = now()
    [from, last] = for i <- [@epoch_start, @last_end], do: :counters.get(c, i)

    if :counters.get(c, 1) == steps do
      # Nothing is known but the whole of it.
      whole = seconds(ended - from)

      Map.merge(timing(c, @whole), %{
        compute: whole,
        data: nil,
        widgets: 0.0,
        busy: 0.0,
        seconds: whole,
        rest: nil
      })
    else
      Map.merge(timing(c, @whole), %{seconds: seconds(last - from), rest: seconds(ended - last)})
    end
  end

  defp timed(fun) do
    began = now()
    made = fun.()
    {seconds(now() - began), made}
  end

  defp now, do: System.monotonic_time()
  defp seconds(native), do: System.convert_time_unit(native, :native, :nanosecond) / 1.0e9

  ## Training

  # `from`: where it starts (an epoch, its steps, the state of :rand) and, for a branch, its
  # seed and what it comes from.
  defp go(loop, state, from) do
    counter = :counters.new(@counters, [])
    :counters.put(counter, 1, Map.get(from, :steps, 0))
    seed = Map.get(from, :seed)

    said = if seed, do: Map.put(loop.hyperparams, :seed, seed), else: loop.hyperparams

    c = %{
      loop: loop,
      hyper: loop.hyperparams,
      seed: seed,
      counter: counter,
      about: Tycho.Metric.put(%{hyperparams: said}, loop.modes),
      forks: []
    }

    first = Map.get(from, :epoch, -1) + 1
    # The :rand of the process is given back as it was, unless the training went on with it.
    mine = :rand.export_seed()
    borrowed = loop.seed != nil or seed != nil or from[:rand] != nil

    cond do
      from[:rand] -> :rand.seed(from.rand)
      # So that a branch can go on from it, even if the function has not used it yet.
      mine == :undefined -> :rand.seed(:exsss)
      true -> :ok
    end

    compiler = inspect(Nx.Defn.default_options()[:compiler])
    start = %{epochs: loop.epochs, iterations: nil, compiler: compiler}
    start = if from[:forked_from], do: Map.put(start, :forked_from, from.forked_from), else: start
    start = with_params(Map.merge(start, learning_rate(c)), c, state)
    if loop.record, do: Tycho.Recorder.begin(loop.record, loop.run, said)
    emit(c, :start, first, start)

    try do
      epoch(c, state, first)
    catch
      kind, reason ->
        done(c, state, :counters.get(counter, 3), :failed)
        :erlang.raise(kind, reason, __STACKTRACE__)
    after
      Process.delete({__MODULE__, counter, :flight})

      if borrowed,
        do: if(mine == :undefined, do: Process.delete(:rand_seed), else: :rand.seed(mine))
    end
  end

  defp learning_rate(%{hyper: %{learning_rate: lr}}) when is_number(lr), do: %{learning_rate: lr}
  defp learning_rate(_), do: %{}

  defp epoch(%{loop: %{epochs: epochs}} = c, state, epoch) when epoch >= epochs,
    do: done(c, state, epochs - 1, :completed)

  defp epoch(c, state, epoch) do
    if seeded?(c), do: :rand.seed(:exsss, {c.loop.seed || 0, c.seed || 0, epoch})
    :counters.put(c.counter, 2, 0)
    :counters.put(c.counter, 3, epoch)
    steps = :counters.get(c.counter, 1)
    epoch_began(c.counter)

    {state, metrics} =
      case c.loop.train.(state, for_epoch(c, epoch)) do
        {state, metrics} when is_map(metrics) or is_list(metrics) ->
          {state, metrics}

        other ->
          raise ArgumentError,
                "the function of Tycho.Loop must return {state, metrics}, got: " <>
                  inspect(other, limit: 5)
      end

    if :counters.get(c.counter, 2) == 1 do
      done(c, state, epoch, :halted)
    else
      {metrics, parts} = by_rows(metrics)
      numbers = numbers!(metrics, "the function of Tycho.Loop")
      timing = epoch_timing(c.counter, steps)
      {t_params, meta} = timed(fn -> with_params(%{}, c, state) end)
      {t_gradients, meta} = timed(fn -> with_gradients(meta, c, state) end)
      meta = if parts, do: Map.put(meta, :validation_parts, parts), else: meta

      meta =
        if c.loop.baseline, do: Map.put(meta, :baseline, c.loop.baseline), else: meta

      after_steps = %{
        params: c.loop.params && t_params,
        gradients: c.loop.gradients && t_gradients,
        validation: nil,
        memory: :erlang.memory(:total)
      }

      emit(c, :epoch, epoch, Map.put(meta, :timing, Map.merge(timing, after_steps)), numbers)

      case control(c, state, epoch) do
        {:continue, c, state} -> epoch(c, state, epoch + 1)
        {:stop, c, state} -> done(c, state, epoch, :halted)
      end
    end
  end

  defp seeded?(c), do: c.loop.seed != nil or c.seed != nil

  defp for_epoch(c, epoch) do
    %Run{
      name: c.loop.run,
      epoch: epoch,
      epochs: c.loop.epochs,
      hyperparams: c.hyper,
      seed: c.seed,
      key: c.loop.seed || 0,
      about: c.about,
      every: c.loop.every,
      counter: c.counter,
      flight: c.loop.flight
    }
  end

  defp done(c, state, epoch, status) do
    emit(c, :done, epoch, %{status: status})
    state
  end

  defp with_params(meta, %{loop: %{params: nil}}, _state), do: meta

  defp with_params(meta, %{loop: loop}, state) do
    case by_layer(loop.params.(state)) do
      nil -> meta
      params -> Map.put(meta, :params, Checkpoint.copy(params))
    end
  end

  defp with_gradients(meta, %{loop: %{gradients: nil}}, _state), do: meta

  defp with_gradients(meta, %{loop: loop}, state) do
    case loop.gradients.(state) do
      nil ->
        meta

      given ->
        gradients =
          by_layer(given) ||
            raise ArgumentError,
                  "gradients: must give the gradients by layer, as Axon names them " <>
                    "(%{\"dense_0\" => %{\"kernel\" => t, \"bias\" => t}}), got: " <>
                    inspect(given, limit: 5)

        Map.put(meta, :gradients, Checkpoint.copy(gradients))
    end
  end

  # The widgets read the weights of each layer by name: what is in another shape is left out
  # of the events (and is still what the examples of an experiment are computed with).
  defp by_layer(%{__struct__: Axon.ModelState, data: data}), do: data

  defp by_layer(%{} = params) when not is_struct(params) do
    layer? = fn {name, layer} -> is_binary(name) and is_map(layer) and not is_struct(layer) end
    if Enum.all?(params, layer?), do: params
  end

  defp by_layer(_other), do: nil

  defp emit(c, type, epoch, meta, measurements \\ %{}) do
    about = %{type: type, epoch: epoch, step: :counters.get(c.counter, 1), run: c.loop.run}
    Tycho.emit(measurements, c.about |> Map.merge(about) |> Map.merge(meta))
  end

  # The validation loss given row by row: its mean, and that of ten parts of the rows (the
  # first, the eleventh, the twenty-first... make one), as Tycho.Axon sends them. None of them
  # with fewer rows than twenty: [] says that they are too few.
  @parts 10
  @rows_of_parts 20

  defp by_rows(metrics) do
    given =
      Enum.find(metrics, fn
        {k, v} when is_atom(k) or is_binary(k) -> to_string(k) == "validation_loss" and rows?(v)
        _ -> false
      end)

    case given do
      nil ->
        {metrics, nil}

      {k, v} ->
        losses = losses!(v)
        loss = mean(losses)
        rows = length(losses)

        parts =
          cond do
            not is_number(loss) ->
              nil

            rows < @rows_of_parts ->
              []

            true ->
              losses
              |> Enum.take(rows - rem(rows, @parts))
              |> Enum.chunk_every(@parts)
              |> Enum.zip_with(&mean/1)
          end

        {Enum.map(metrics, fn {name, x} -> {name, if(name == k, do: loss, else: x)} end), parts}
    end
  end

  defp rows?(%Nx.Tensor{} = t), do: Nx.size(t) > 1
  defp rows?(v), do: is_list(v)

  defp losses!(%Nx.Tensor{} = t) do
    case Nx.shape(t) do
      {_} -> Nx.to_flat_list(t)
      {_, 1} -> Nx.to_flat_list(t)
      shape -> not_rows!(shape)
    end
  end

  defp losses!([_ | _] = v) do
    if Enum.all?(v, &(is_number(&1) or &1 in [:nan, :infinity, :neg_infinity])),
      do: v,
      else: not_rows!(v)
  end

  defp losses!(v), do: not_rows!(v)

  defp not_rows!(got),
    do:
      raise(
        ArgumentError,
        "the function of Tycho.Loop: \"validation_loss\" is one number, or the loss of each " <>
          "row (a tensor {rows} or a list of numbers), got: #{inspect(got, limit: 5)}"
      )

  defp mean(losses) do
    case losses |> Enum.reject(&is_number/1) |> Enum.uniq() do
      [] -> Enum.sum(losses) / length(losses)
      [infinite] -> infinite
      _ -> :nan
    end
  end

  defp numbers!(metrics, who) when is_map(metrics) or is_list(metrics) do
    Enum.reduce(metrics, %{}, fn
      {k, v}, acc when is_atom(k) or is_binary(k) ->
        name = to_string(k)

        if Map.has_key?(acc, name),
          do: raise(ArgumentError, "#{who}: two metrics are named #{inspect(name)}")

        Map.put(acc, name, number!(v, k, who))

      other, _acc ->
        metrics!(who, other)
    end)
  end

  defp numbers!(other, who), do: metrics!(who, other)

  defp metrics!(who, other),
    do:
      raise(
        ArgumentError,
        "#{who}: metrics are a map or keyword list of names and numbers " <>
          "(%{\"loss\" => 0.3}), got: #{inspect(other, limit: 5)}"
      )

  defp number!(%Nx.Tensor{} = t, k, who) do
    if Nx.size(t) == 1,
      do: t |> Nx.reshape({}) |> Nx.to_number(),
      else: number!(Nx.shape(t), k, who)
  end

  defp number!(v, _, _) when is_number(v) or v in [:nan, :infinity, :neg_infinity], do: v

  defp number!(v, k, who),
    do: raise(ArgumentError, "#{who}: the metric #{inspect(k)} is not a number: #{inspect(v)}")

  ## Between two epochs

  # What was asked is applied, the forks that are due start from this state, and a pause holds
  # the training here, applying what is asked meanwhile: as Tycho.Axon does.
  @hold 50

  defp control(c, state, epoch) do
    {c, state} =
      c.loop.run
      |> Control.take_changes()
      |> Enum.reduce({c, state}, &apply_change(&1, &2, epoch))

    c = send_forks(c, state, epoch)
    Control.tell(c.loop.run, %{epoch: epoch, step: :counters.get(c.counter, 1)})

    case Control.status(c.loop.run) do
      :run ->
        {:continue, c, state}

      :stop ->
        {:stop, c, state}

      :pause ->
        Control.hold(@hold)
        control(c, state, epoch)
    end
  end

  defp apply_change({kind, x}, {c, state}, epoch)
       when kind in [:learning_rate, :learning_rate_by] do
    case c.hyper do
      %{learning_rate: lr} when is_number(lr) ->
        new = if kind == :learning_rate, do: x, else: lr * x
        c = put_hyper(c, :learning_rate, new)
        state = changed(c.loop, state, %{learning_rate: new})
        emit(c, :change, epoch, %{change: :learning_rate, value: new, previous: lr})
        {c, state}

      _ ->
        error =
          "the learning rate cannot change: the hyperparams: of this Tycho.Loop have no " <>
            ":learning_rate (a number its function reads)"

        emit(c, :change, epoch, %{change: :learning_rate, error: error})
        {c, state}
    end
  end

  defp apply_change(:checkpoint, {c, state}, epoch) do
    keep(c, state, epoch, :requested)
    emit(c, :change, epoch, %{change: :checkpoint})
    {c, state}
  end

  defp apply_change({:checkpoint, reason}, {c, state}, epoch) do
    keep(c, state, epoch, reason)
    emit(c, :change, epoch, %{change: :checkpoint, reason: reason})
    {c, state}
  end

  defp apply_change({:fork, _pid, _ref, _variants, _at} = fork, {c, state}, _epoch),
    do: {%{c | forks: c.forks ++ [fork]}, state}

  defp apply_change(_other, acc, _epoch), do: acc

  defp put_hyper(c, key, value) do
    %{
      c
      | hyper: Map.put(c.hyper, key, value),
        about: put_in(c.about, [:hyperparams, key], value)
    }
  end

  defp changed(_loop, state, change) when change == %{}, do: state
  defp changed(%{on_change: nil}, state, _change), do: state
  defp changed(%{on_change: fun}, state, change), do: fun.(state, change)

  defp keep(c, state, epoch, reason) do
    snapshot = snapshot(c, Checkpoint.copy(state), epoch)
    emit(c, :checkpoint, epoch, %{reason: reason, metric: nil, checkpoint: snapshot})
  end

  defp snapshot(c, state, epoch) do
    %{
      loop: true,
      epoch: epoch,
      iteration: 0,
      max_iteration: -1,
      max_epoch: c.loop.epochs,
      step_state: state,
      hyperparams: c.hyper,
      steps: :counters.get(c.counter, 1),
      rand: :rand.export_seed()
    }
  end

  defp send_forks(c, state, epoch) do
    {due, later} =
      Enum.split_with(c.forks, fn {:fork, _, _, _, at} -> at == nil or epoch >= at end)

    for {:fork, pid, ref, variants, _at} <- due do
      snapshot = c |> snapshot(own(state), epoch) |> Map.put(:process, Tycho.Fork.process())
      send(pid, {:tycho_fork, ref, c.loop.run, snapshot})
      emit(c, :change, epoch, %{change: :fork, variants: variants})
    end

    %{c | forks: later}
  end

  # A copy of a state, each tensor on the backend it is in. A training may give back the memory
  # of its old weights (Nx.backend_deallocate/1): what it starts from is also what another
  # branch, or the next run, starts from.
  defp own(state), do: Checkpoint.copy(state, &Nx.backend_copy(&1, backend(&1)))

  # With the client and device of the default backend, when it is the tensor's.
  defp backend(%Nx.Tensor{data: %module{}}) do
    case Nx.default_backend() do
      {^module, _options} = backend -> backend
      _ -> module
    end
  end
end
