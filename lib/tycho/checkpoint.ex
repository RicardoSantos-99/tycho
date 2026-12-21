defmodule Tycho.Checkpoint do
  @moduledoc """
  The state of a training kept at an epoch: its weights and its optimizer's state, to
  use the model as it was then, or to train on from there.

      loop |> Tycho.Axon.attach(run: "adam", checkpoint: [best: "validation_loss"])

  With `:checkpoint`, `Tycho.Axon.attach/2` emits a `:checkpoint` event (see the
  options below), and a recording (`Tycho.record/2`, or `record:`) keeps it:

      Tycho.Checkpoint.list("runs/adam.tycho")
      #=> [%{epoch: 3, reason: :best, metric: {"validation_loss", 0.41}}, ...]

      best = Tycho.Checkpoint.load("runs/adam.tycho", epoch: :best)
      Axon.predict(model, Tycho.Checkpoint.model_state(best), x)

      # train on from there: the loop as built before, and 20 more epochs
      loop |> Tycho.Checkpoint.resume(best) |> Axon.Loop.run(data, %{}, epochs: 20)

  Trained on from a checkpoint, a training goes on as the one that was not stopped: the same
  losses and the same weights, to the last bit, with Adam, SGD with momentum, a learning rate
  schedule, dropout and batch normalization (on Axon 0.8 and 0.9, from the event and from the
  recording). That holds when the data comes in the same order: a stream that shuffles by a
  count of its own starts that count again. `epochs: n` is `n` more epochs, counted from the
  checkpoint's: a training of 8 resumed at epoch 3 ends where it did with `epochs: 4`.

  `epoch:` counts from 0, as the events do; the panels count from 1, so the checkpoint they
  show at epoch 4 is `epoch: 3` here.

  A checkpoint holds the whole step state of the loop (for an Adam optimizer, about
  three times the size of the weights), so `best:` keeps one each time the metric
  improves: early in a training that is almost every epoch (16 of 30 epochs in a regression
  measured). Record with `params: false` to keep the weights of the other epochs out of the
  file.

  An epoch whose metric is NaN is never the best: the best stays the last epoch that was a
  number. A training that is NaN from its first epoch keeps no best checkpoint, and a metric
  the epochs do not have keeps none either, which the training says once in the log. When the
  disk fills up, the recording keeps the checkpoints written before; a file cut or damaged
  gives those before the damage.

  ## Options of `Tycho.Axon.attach/2`

  `checkpoint: true` keeps the best epoch by the validation loss (by the loss without
  validation); `checkpoint: [best: metric, every: n]` by any metric of the epoch events
  (`"validation_accuracy"` is higher-better, as `Tycho.better?/4` says; for a metric
  of yours, say it with `modes: [regret: :min]`), and every
  `n` epochs. `Tycho.Control.change(run, :checkpoint)` (or the button of
  `Tycho.Kino.Progress`) keeps one at once, and `Tycho.Kino.Diagnosis` can keep one
  when a finding appears (its `:on` option).
  """

  @doc false
  def snapshot(state) do
    %{
      epoch: state.epoch,
      iteration: state.iteration,
      max_iteration: state.max_iteration,
      max_epoch: state.max_epoch,
      step_state: copy(state.step_state)
    }
  end

  @doc false
  # Every tensor of a state, wherever it is kept in it; `to` makes the copy.
  def copy(value, to \\ &Nx.backend_copy(&1, Nx.BinaryBackend))

  def copy(%Nx.Tensor{} = t, to), do: to.(t)

  def copy(%module{} = s, to),
    do: s |> Map.from_struct() |> copy(to) |> Map.put(:__struct__, module)

  def copy(%{} = m, to), do: Map.new(m, fn {k, v} -> {k, copy(v, to)} end)

  def copy(t, to) when is_tuple(t),
    do: t |> Tuple.to_list() |> Enum.map(&copy(&1, to)) |> List.to_tuple()

  def copy([head | tail], to), do: [copy(head, to) | copy(tail, to)]
  def copy(v, _to), do: v

  @doc """
  The checkpoints of a recording (its last run, or `run:`), oldest first, without their
  state: `%{epoch, reason, metric}`, `reason` being `:best`, `:every`, `:requested` or a
  finding's id, and `metric` the `{name, value}` it was judged by.
  """
  def list(path, opts \\ []) do
    path
    |> events(opts)
    |> Enum.map(&Map.drop(&1, [:state]))
  end

  @doc """
  A checkpoint of a recording, with its state: `epoch: :best` (default; the last kept
  for being the best), `:last`, or an epoch number. Options: `:run`. Raises when there
  is none.
  """
  def load(path, opts \\ []) do
    Tycho.Args.options!(opts, ~w(epoch run)a, "Tycho.Checkpoint.load/2")
    all = events(path, opts)
    wanted = Keyword.get(opts, :epoch, :best)

    found =
      case wanted do
        :best ->
          all |> Enum.filter(&(&1.reason == :best)) |> List.last()

        :last ->
          List.last(all)

        e when is_integer(e) ->
          all |> Enum.filter(&(&1.epoch == e)) |> List.last()

        other ->
          raise ArgumentError, "epoch: must be :best, :last or an integer, got: #{inspect(other)}"
      end

    if found do
      found
    else
      have =
        case all do
          [] ->
            " (it has none: they are kept with checkpoint: of Tycho.Axon.attach/2, the best " <>
              "only when its metric is in the epochs and is a number, not NaN)"

          _ ->
            " (it has epochs #{all |> Enum.map(& &1.epoch) |> Enum.uniq() |> Enum.join(", ")})"
        end

      raise ArgumentError, "no checkpoint #{describe(wanted)} in #{path}#{have}"
    end
  end

  defp describe(:best), do: "kept for being the best"
  defp describe(:last), do: "at all"
  defp describe(e), do: "at epoch #{e}"

  defp events(path, opts) do
    run = Tycho.Report.resolve(path, opts[:run])

    run.path
    |> Tycho.Recorder.stream(session: run.session)
    # A follower that dropped the weights (`Tycho.Remote`, `params: false`) records
    # the event without its state: not a checkpoint to load.
    |> Stream.filter(fn {_, _, meta} ->
      Map.get(meta, :type) == :checkpoint and Map.get(meta, :run) == run.name and
        is_map(Map.get(meta, :checkpoint))
    end)
    |> Enum.map(fn {_, _, meta} ->
      %{
        epoch: meta.epoch,
        reason: meta.reason,
        metric: Map.get(meta, :metric),
        state: meta.checkpoint
      }
    end)
  end

  @doc """
  The model state of a checkpoint, for `Axon.predict/4` or a new loop. Of a `Tycho.Loop`, its
  state.
  """
  def model_state(%{state: %{loop: true, step_state: state}}), do: state
  def model_state(%{loop: true, step_state: state}), do: state
  def model_state(%{state: %{step_state: %{model_state: ms}}}), do: ms
  def model_state(%{step_state: %{model_state: ms}}), do: ms

  def model_state(other),
    do:
      raise(
        ArgumentError,
        "Tycho.Checkpoint.model_state/1 takes a checkpoint, from load/2 or the checkpoint of a " <>
          ":checkpoint event, got: #{inspect(other, limit: 5)}"
      )

  if Code.ensure_loaded?(Axon.Loop.State) do
    @doc """
    The loop (built as the one that was checkpointed: same model, loss and optimizer)
    set to train on from the epoch after the checkpoint's, with its weights and its
    optimizer's state. Then `Axon.Loop.run(loop, data, %{}, epochs: n)` trains `n` more
    epochs.

    The optimizers of `Polaris.Optimizers` keep their learning rate in their state: it
    goes on at the checkpoint's, whatever the loop was built with. Change it with
    `Tycho.Control.change/2` once it runs (or start a `Tycho.Fork` branch, which
    takes the learning rate of its own loop).

    A checkpoint kept during an epoch (on request, or by a finding) resumes at the start
    of the next epoch, with the weights of the step it was kept at.
    """
    def resume(%Axon.Loop{} = loop, %{state: snapshot}), do: resume(loop, snapshot)

    def resume(%Axon.Loop{}, %{loop: true}),
      do:
        raise(ArgumentError, "a checkpoint of a Tycho.Loop goes on with Tycho.Loop.run/2, from:")

    def resume(%Axon.Loop{} = loop, %{step_state: _} = snapshot),
      do: Axon.Loop.from_state(loop, state(snapshot))

    def resume(%Axon.Loop{}, %{epoch: _, reason: _}),
      do:
        raise(
          ArgumentError,
          "Tycho.Checkpoint.resume/2: this checkpoint has no state (list/2 leaves it out): " <>
            "take it with load/2"
        )

    def resume(loop, other),
      do:
        raise(
          ArgumentError,
          "Tycho.Checkpoint.resume/2 takes an Axon loop and a checkpoint from load/2, got: " <>
            "#{inspect(loop, limit: 3)} and #{inspect(other, limit: 5)}"
        )

    @doc false
    # The loop state to start from: the epoch after the snapshot's.
    def state(snapshot) do
      %Axon.Loop.State{
        epoch: snapshot.epoch + 1,
        iteration: 0,
        max_iteration: Map.get(snapshot, :max_iteration, -1),
        step_state: snapshot.step_state,
        metrics: %{},
        times: %{}
      }
    end
  end
end
