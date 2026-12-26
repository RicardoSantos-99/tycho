if Code.ensure_loaded?(Axon) do
  defmodule Tycho.Axon do
    @moduledoc """
    Adapter for `Axon.Loop`: attaches handlers that emit `Tycho` events.

        loop |> Tycho.Axon.attach(every: 10)

    With a held-out set, every epoch also reports the validation loss and metrics, which
    `Tycho.Kino.Curves` draws against the training ones:

        loop
        |> Tycho.Axon.attach(
          model: model,
          loss: :binary_cross_entropy,
          validation: {x_val, y_val}
        )

    Options:
      * `:every`: emit metrics after every N steps (default 10). Never on every step.
      * `:params`: include the parameters in the epoch events (default `true`; `false`
        keeps only the metrics, for widgets that do not need the weights).
      * `:run`: name of this training run, added to every event; widgets created with
        the same `run:` only listen to this run.
      * `:hyperparams`: map or keyword list with this run's configuration (learning rate,
        layers...), added to every event; `Tycho.Kino.Compare` shows it in its table
        and tooltips.
      * `:modes`: which way a metric of yours is better, when its name does not say:
        `modes: [regret: :min, elo: :max]` (it holds for `validation_regret` too). Added to
        every event, so the curves, the comparisons, the best checkpoint, the runs table
        and the reports all agree, and recordings keep it. See `Tycho.better?/4` for the
        names it knows.
      * `:model` and `:loss`: the model being trained and its loss, needed by
        `:validation` and `:gradients`. `:loss` is the name of an `Axon.Losses` function
        or a `(y, predicted) -> scalar` function.
      * `:validation`: `{x, y}` tensors (or a list of `{x, y}` batches; with several inputs,
        `x` is a map of tensors, as the model takes it). At the end of each epoch the model
        is evaluated on them (inference mode: no dropout) and the epoch event gets
        `"validation_loss"` and one `"validation_<metric>"` per metric.
      * `:metrics`: validation metrics: names of `Axon.Metrics` functions,
        `{name, opts}` (e.g. `{:accuracy, sparse: true}`) or `{"label", fun}` with
        `fun.(y, predicted)`. Default `:auto`: the training metrics that exist in
        `Axon.Metrics`, with default options. Not `accuracy` when the targets have several
        labels a row: Axon's compares the most probable one with the first of the row, only.
      * `:predictions`: `true`: what the model answers for the validation rows is sent too, at
        each epoch, so that a recording has it. Its report then shows the confusion matrix, the
        calibration and where the model fails, and `Tycho.Kino.Confusion.new(run: "mnist")` and
        the like need neither the model nor the data. Of a large set some thousands of rows are
        sent (`samples: n` for another number), as are the pixels of a mask, whose
        `"validation_iou"` is measured. Of several labels a row, the `"validation_f1"` and the
        `"validation_average_precision"` are, for `Tycho.Kino.Labels`. Of an autoencoder, whose
        targets are its input, how it copies each row is sent, for `Tycho.Kino.Anomaly`, and
        `[anomalies: marks, features: names]` say which rows are anomalies, for their
        `"validation_auc"`. In place of `true`, `[classes: names]` and
        `[inputs: true, features: names, categories: map]`: the rows themselves are sent, once,
        only when asked. Of a model with several inputs, `inputs:` takes those rows, a tensor
        with the inputs side by side. `task: :regression` for numbers, when they could be read
        as classes.
        See `Tycho.Predictions`.
      * `:gradients`: `{x, y}`: also emit, at the end of each epoch, the loss gradients
        on this fixed sample, in inference mode as the validation (no dropout; batch
        normalization with its running statistics). Use a small one (a few hundred rows):
        it is computed every epoch.
      * `:timing`: measure where the time goes (default `true`; see below).
      * `:record`: record every run of the loop to disk (see `Tycho.Runs`): a folder
        (one file per run, named after `:run` and the time), a `.tycho` file, or
        `[path: ..., note: ..., tags: [...], data: x, params: false]`. The recording
        gets the run's name, hyperparameters and `:model`, and stops with the run.
      * `:forked_from`: set by `Tycho.Fork` on the loops of its branches:
        `%{run: name, epoch: e}`, carried by the `:start` event.
      * `:checkpoint`: keep the training's state at the best epoch (`true`: by the
        validation loss, or the loss), by another metric (`best: "validation_accuracy"`;
        see `:modes`) and/or every few epochs (`every: 10`), as `:checkpoint` events that a recording
        keeps. See `Tycho.Checkpoint`.
      * `:flight`: the flight recorder for loss spikes: `true`, or
        `[factor: 4.0, window: 50, keep: 5]`. A step whose loss is `factor` times the
        median of the `window` steps before it (20 at least), and above it by `factor`
        times their usual change from one step to the next, is a `:spike` event and a
        finding; the first `keep` keep their batch and the weights before the step. See
        `Tycho.Flight`.

    The options are checked when it is called, and the validation rows and the gradient
    sample go through the model, a couple of rows each, as the training starts: a mistake
    shows before the first epoch, not after it. A loop takes it once.

    The validation metrics also go into the loop state, as `Axon.Loop.validate/4` does,
    so `Axon.Loop.early_stop("validation_loss")` or `Axon.Loop.reduce_lr_on_plateau/3`
    attached **after** this adapter can monitor them.

    ## Changes while it trains

    Between two steps it applies the changes asked with `Tycho.Control.change/2` (the
    learning rate, a checkpoint now) and a fork asked by `Tycho.Fork`, and emits a
    `:change` event for each. The optimizers of `Polaris.Optimizers` with a constant
    learning rate keep it in their state (as `-learning_rate`, the first element of the
    state, which `Axon.Loop.reduce_lr_on_plateau/3` changes too): with one of those, the
    `:start` event carries `:learning_rate` and `Tycho.Kino.Progress` shows a slider.
    With a schedule, or an optimizer of another shape, the change is refused (the
    `:change` event says why). A learning rate that another handler of the loop changes is a
    `:change` event too, at the next step event or epoch.

    Besides `:step` and `:epoch`, the adapter emits `%{type: :start, epochs: n}` when the
    loop starts (with the initial `:params`, unless `params: false`) and
    `%{type: :done, status: :completed | :halted}` when it ends. On every iteration it
    checks `Tycho.Control`, so the run can be paused, resumed or stopped from outside
    (see `Tycho.Kino.Progress`).

    Axon 0.9 fires no event when the loop returns. There the `:done` event goes out after
    the last epoch or when `Tycho.Control` stops the run; if something else halts the
    loop (`Axon.Loop.early_stop/3`, your own handler), run it with `run/4` instead of
    `Axon.Loop.run/4` to get the event. On Axon 0.8 both work the same. Axon 0.9 also
    returns the loop's state where Axon 0.8 returned the weights: `model_state/1` takes
    them from either.

    The `"loss"` in the events is the mean loss of the interval: of the last `:every`
    steps in step events and of the epoch in epoch events. (Axon's own log shows the mean
    since the start of training, which lags far behind late in a run.) It is worked out from
    that mean, which has 32 bits: what is small next to all it has added up is lost in its
    rounding. A step event whose loss could be off by a tenth has none, and a later one has the
    mean of more steps (up to 1000). When that is not enough, after a batch with a loss a
    million times that of the others, say, or when the last one sent is no longer true, the
    event has in its place `meta.unread`, `%{"loss" => limit}`: all there is to know is that
    the loss is below the limit. Other
    training metrics are Axon's running averages over the epoch.

    ## Timing

    Step and epoch events carry `meta.timing`, read by `Tycho.Kino.Performance`
    (seconds, from `System.monotonic_time/0` at Axon's events; nothing is added to the
    measurements, so curves are not affected):

      * `steps`, `compute` (the training steps themselves, from `:iteration_started` to
        `:iteration_completed`, before any other handler of it), `data` (between one step
        and the next: getting the next batch, and the other handlers of the loop, yours
        and Axon's), `overhead` (this adapter's step events and its flight recorder),
        `widgets` (what the steps taken while a widget was running the model took above the
        others: with EXLA the device does one computation at a time), `busy` (all the time
        that a widget was at it during those steps, in their way or not), and `first_step`
        (the very first step, which compiles the model; left out of the others). In step
        events, for the interval since the previous one; in epoch events, for the epoch;
      * in epoch events only: `seconds` (the epoch's steps, start to end), then the work
        done after them: `params` (copying the weights for the event), `gradients`,
        `validation`; and `memory`, the BEAM's (`:erlang.memory(:total)`; tensors on a
        device such as a GPU are not in it).

    With `:validation` and labels that are classes, epoch events carry `meta.baseline`,
    `%{rows, accuracy}`: how often always saying the most common class is right on them.
    `Tycho.Health` compares the validation accuracy with it. With an answer for each position
    of a row (the pixels of a mask, as indices or one-hot) it is `%{rows, accuracy, positions:
    true}`, of the positions, and so is the validation `:accuracy`. They also carry
    `meta.validation_parts`, the validation loss of ten parts of the rows (the first, the
    eleventh, the twenty-first... make one; `[]` with fewer than 20 rows): it tells with them a
    rise of that loss from what the choice of the rows explains.

    Step events carry `meta.first_loss`, the loss of the first batch (with 8 rows or more),
    and epoch events `meta.frozen`, the layers that are frozen, when there are any. `Tycho.Health` uses both.

    With `:model`, they carry `meta.last_step_only`, `%{layers, nx}`, when the model has
    recurrent layers whose gradient this version of Nx gets wrong, and `meta.other_loss`,
    `%{inside, outside}`, when the step of the training computes another loss than `:loss`
    does outside it (see `Tycho.Health`). And `meta.always_one` is true when the model has one
    output and it is exactly 1 for every row of the first batch and of the last one, as that of
    a softmax over a single output is.

    Measurements of epoch events are the epoch's training metrics plus the validation
    ones. If you use `Axon.Loop.validate/4` instead, its
    `validation_*` metrics show up the same way.
    """

    @batch 1024
    # How often a paused training looks for a resume, a stop or a change (ms).
    @hold 50

    # Axon 0.8 wraps the result of a loop in an output transform; 0.9 has none.
    @output_transform Map.has_key?(Axon.Loop.__struct__(), :output_transform)

    @doc """
    `Axon.Loop.run/4`, then a `:done` event for the last loop attached in this process if
    it has not gone out yet: needed on Axon 0.9 when something other than the last epoch
    or `Tycho.Control` ends the loop (early stopping). Returns what `Axon.Loop.run/4`
    returns.
    """
    def run(loop, data, init_state \\ %{}, opts \\ []) do
      result = Axon.Loop.run(loop, data, init_state, opts)

      case Process.delete({__MODULE__, :running}) do
        nil -> :ok
        running -> done(Map.put(running, :epoch, ended(result, :epoch)), ended(result, :status))
      end

      result
    end

    # From the state Axon 0.9 returns; Axon 0.8 returns the model state (and has sent
    # :done already).
    defp ended(%{status: status, epoch: epoch}, key),
      do: Map.fetch!(%{status: status, epoch: epoch}, key)

    defp ended(_, :status), do: :completed
    defp ended(_, :epoch), do: nil

    @doc """
    The weights a training ended with, for `Axon.predict/4`, from what `Axon.Loop.run/4`
    (or `run/4`) returned for a loop of `Axon.Loop.trainer/4`: on Axon 0.9 that is the
    loop's state, which `Axon.predict/4` does not take, and on Axon 0.8 the weights
    themselves, which it returns as they are.

        trained = Axon.Loop.run(loop, data, Axon.ModelState.empty(), epochs: 30)
        state = Tycho.Axon.model_state(trained)
        Axon.predict(model, state, x_test)
    """
    def model_state(%Axon.Loop.State{step_state: %{model_state: model_state}}),
      do: model_state

    def model_state(%Axon.ModelState{} = model_state), do: model_state

    def model_state(%Axon.Loop.State{} = state),
      do:
        raise(
          ArgumentError,
          "Tycho.Axon.model_state/1: this loop has no weights in its state (a loop of " <>
            "your own?); its metrics are in .metrics, got a step state with: " <>
            inspect(
              if is_map(state.step_state), do: Map.keys(state.step_state), else: state.step_state
            )
        )

    def model_state(other),
      do:
        raise(
          ArgumentError,
          "Tycho.Axon.model_state/1 takes what Axon.Loop.run/4 returns for a trainer " <>
            "(the loop's state on Axon 0.9, the weights on Axon 0.8), got: " <>
            inspect(other, limit: 5)
        )

    def attach(%Axon.Loop{} = loop, opts \\ []) do
      Tycho.Args.options!(
        opts,
        [
          :every,
          :params,
          :run,
          :hyperparams,
          :modes,
          :model,
          :loss,
          :validation,
          :metrics,
          :predictions,
          :gradients,
          :timing,
          :record,
          :checkpoint,
          :flight,
          :forked_from
        ],
        "Tycho.Axon.attach/2"
      )

      check!(loop, opts)
      checkpoint = prepare_checkpoint(Keyword.get(opts, :checkpoint))

      every = Keyword.get(opts, :every, 10)
      run = Keyword.get(opts, :run)
      modes = Tycho.Metric.modes!(Keyword.get(opts, :modes), "Tycho.Axon.attach/2")
      check_direction(checkpoint, modes)

      # What every event of the run says about it.
      about =
        %{hyperparams: Map.new(Keyword.get(opts, :hyperparams, %{}))}
        |> Tycho.Metric.put(modes)

      run = {run, about}
      counter = :counters.new(1, [])
      timing? = Keyword.get(opts, :timing, true)

      # The timing handlers come before the others of this adapter, so that the time
      # of a step does not include what they do.
      loop = if timing?, do: timing(loop, counter), else: loop

      loop =
        case Tycho.Flight.prepare!(Keyword.get(opts, :flight)) do
          nil -> loop
          flight -> flight(loop, flight, counter, run)
        end

      loop =
        Axon.Loop.handle_event(
          loop,
          :iteration_completed,
          &first_loss(&1, counter),
          fn state, _event -> steps(state) == 1 end
        )

      loop =
        Axon.Loop.handle_event(
          loop,
          :iteration_completed,
          &step(&1, counter, every, run, timing?),
          every_steps(every)
        )

      gradients = prepare_gradients(opts)
      validation = prepare_validation(opts)
      params? = Keyword.get(opts, :params, true)
      model = if opts[:model], do: [model: opts[:model]], else: []
      record = Tycho.Recorder.prepare(opts[:record], "Tycho.Axon.attach/2", model)
      forked_from = Keyword.get(opts, :forked_from)
      loop = lifecycle(loop, counter, run, params?, record, forked_from)

      # Epoch events always go out (with the epoch's metrics); `params: false` only leaves
      # the weights out of them.
      extras = %{
        gradients: gradients,
        validation: validation,
        last_step_only: last_step_only(opts[:model]),
        params?: params?,
        counter: counter,
        timing?: timing?
      }

      loop
      |> compare_losses(opts[:model], opts[:loss], opts[:validation] || opts[:gradients], counter)
      |> probe(validation, gradients)
      |> Axon.Loop.handle_event(:epoch_completed, &epoch(&1, extras, run))
      |> Axon.Loop.handle_event(:epoch_completed, &after_epoch(&1, checkpoint, counter, run))
      |> last_epoch(counter)
    end

    @where "Tycho.Axon.attach/2"

    # What can be told before the training starts, rather than in its first epoch.
    defp check!(loop, opts) do
      if attached?(loop),
        do:
          raise(
            ArgumentError,
            "#{@where}: this loop has Tycho.Axon.attach/2 already, and every event would go " <>
              "out twice. Attach it to the loop as Axon.Loop.trainer/3 builds it."
          )

      checks = [
        {:every, &(is_integer(&1) and &1 > 0), "a positive integer"},
        {:params, &is_boolean/1, "true or false"},
        {:timing, &is_boolean/1, "true or false"},
        {:hyperparams, &hyperparams?/1, "a map or a keyword list"},
        {:model, &is_struct(&1, Axon), "an Axon model"},
        {:loss, &loss?/1, "the name of an Axon.Losses function or a (y, predicted) function"},
        {:metrics, &(&1 == :auto or is_list(&1)), ":auto or a list"},
        {:validation, &(is_tuple(&1) or is_list(&1)), "{x, y} or a list of {x, y} batches"}
      ]

      for {key, check, want} <- checks, Keyword.has_key?(opts, key) do
        value = opts[key]

        unless check.(value),
          do:
            raise(
              ArgumentError,
              "#{@where}: #{key}: is #{want}, got: #{inspect(value, limit: 5)}"
            )
      end

      if Keyword.has_key?(opts, :metrics) and opts[:validation] == nil,
        do: raise(ArgumentError, "#{@where}: metrics: are computed on validation:, not given")

      if opts[:predictions] not in [nil, false] and opts[:validation] == nil,
        do:
          raise(
            ArgumentError,
            "#{@where}: predictions: are of the rows of validation:, not given"
          )

      if is_list(opts[:metrics]), do: metric_fns(opts[:metrics], %{})

      with {x, y} <- opts[:gradients], do: same_rows!(x, y, "gradients")

      case opts[:validation] do
        {x, %Nx.Tensor{} = y} ->
          same_rows!(x, y, "validation")

        [] ->
          raise ArgumentError, "#{@where}: validation: is an empty list of batches"

        _ ->
          :ok
      end
    end

    # x may be the map (or tuple) of a model with several inputs.
    defp same_rows!(x, y, option) do
      case inputs(x) do
        [%Nx.Tensor{} = first | _] -> Tycho.Args.same_rows!(first, y, {"#{option}: x", "y"})
        _ -> :ok
      end
    end

    defp attached?(%Axon.Loop{handlers: handlers}) do
      handlers
      |> Map.values()
      |> List.flatten()
      |> Enum.any?(fn
        {fun, _filter} when is_function(fun) ->
          Function.info(fun, :module) == {:module, __MODULE__}

        _ ->
          false
      end)
    end

    defp hyperparams?(h) when is_map(h), do: true
    defp hyperparams?(h) when is_list(h), do: Enum.all?(h, &match?({_, _}, &1))
    defp hyperparams?(_), do: false

    defp loss?(fun) when is_function(fun, 2), do: true

    defp loss?(name) when is_atom(name) do
      Code.ensure_loaded(Axon.Losses)
      function_exported?(Axon.Losses, name, 3)
    end

    defp loss?(_), do: false

    # Axon's softmax and sigmoid keep the numbers they were given, and its cross-entropies use
    # those when the model is compiled with them, as in the step of a training. Up to 0.9 the
    # one of classes then forgets that sparse: true was asked: the index of the class counts as
    # a weight on all of them, and the training teaches to answer them all alike. Outside, in
    # the validation, the loss is right. So both are asked of a few rows, and compared. (With
    # from_logits: true after a softmax they differ too, but there the training is right, and
    # Axon says so itself.)
    @other_loss "The training lowers another loss than the one it was given: Axon's " <>
                  "categorical_cross_entropy forgets sparse: true when the model ends in a " <>
                  "softmax. Take the softmax out of the model and give the loss from_logits: " <>
                  "true, or give one-hot targets"

    defp compare_losses(loop, %Axon{} = model, loss, data, counter)
         when is_function(loss, 2) and data != nil do
      if softmax?(model) do
        {_init, predict} = Axon.build(model)

        Axon.Loop.handle_event(loop, :started, fn state ->
          case two_losses(predict, loss, data, step_weights(state.step_state)) do
            {inside, outside} = both ->
              require Logger

              Logger.warning(
                "Tycho.Axon.attach/2: #{@other_loss}. Of the same answers, it is " <>
                  "#{Float.round(inside, 3)} in the training and #{Float.round(outside, 3)} outside."
              )

              Process.put({__MODULE__, counter, :losses}, both)

            _ ->
              :ok
          end

          {:continue, state}
        end)
      else
        loop
      end
    end

    defp compare_losses(loop, _model, _loss, _data, _counter), do: loop

    defp softmax?(%Axon{output: id, nodes: nodes}),
      do: match?(%{op_name: :softmax}, nodes[id])

    # Of the same answers: those of the model for a few rows, none of them so sure that the
    # logarithm of a 0 is what makes the difference. Nil when the index is no weight: as one,
    # the loss of the class 2 is twice that of the class 1. (Nil too for a loss that cannot be
    # asked so.)
    defp two_losses(predict, loss, data, weights) do
      {x, y} = if is_list(data), do: hd(data), else: data
      p = predict.(weights, first_rows(x))
      logits = p |> Nx.add(1.0e-3) |> Nx.log()
      y = first_rows(y)
      number = &(&1 |> Nx.mean() |> Nx.to_number())

      outside =
        loss.(y, Nx.divide(Nx.exp(logits), Nx.sum(Nx.exp(logits), axes: [-1], keep_axes: true)))

      step = Nx.Defn.jit(fn y, z -> loss.(y, Axon.Activations.softmax(z, axis: -1)) end)

      all = fn class ->
        number.(step.(Nx.broadcast(Nx.tensor(class, type: y.type), y), logits))
      end

      with true <- Nx.shape(y) != Nx.shape(p),
           a when is_float(a) <- number.(step.(y, logits)),
           b when is_float(b) <- number.(outside),
           true <- abs(a - b) > 0.01 * abs(b),
           one when is_float(one) <- all.(1),
           two when is_float(two) <- all.(2),
           true <- abs(two - 2 * one) <= 1.0e-3 * abs(one) do
        {a, b}
      else
        _ -> nil
      end
    rescue
      _ -> nil
    end

    # The validation rows and the gradient sample go through the model as the training
    # starts, a few rows of each: a wrong shape shows now, not after the first epoch.
    defp probe(loop, nil, nil), do: loop

    defp probe(loop, validation, gradients) do
      Axon.Loop.handle_event(loop, :started, fn state ->
        if validation, do: validation.probe.(state)
        if gradients, do: gradients.probe.(state)
        {:continue, state}
      end)
    end

    # Axon fires no event when the loop returns, so :done comes from wrapping the output
    # transform.
    defp lifecycle(loop, counter, {run, about}, params?, record, forked_from) do
      loop =
        loop
        |> Axon.Loop.handle_event(:started, fn state ->
          Process.put({__MODULE__, :running}, %{counter: counter, run: run, about: about})
          if record, do: Tycho.Recorder.begin(record, run, about.hyperparams)
          Process.delete({__MODULE__, counter, :best})
          Process.delete({__MODULE__, counter, :sent})
          Process.delete({__MODULE__, counter, :forks})
          Process.delete({__MODULE__, counter, :first_loss})
          Process.delete({__MODULE__, counter, :ones})
          # The same loop can be run again: start counting from zero, or from where a
          # resumed or forked state left off.
          {i, total} = resumed(state.step_state)
          :counters.put(counter, 1, i)
          Process.put({__MODULE__, counter, :first_step}, i)
          # Axon's own from_state/2 keeps the iterations already done in its counts.
          Process.put({__MODULE__, counter, :counted}, steps(state))
          Process.put({__MODULE__, {counter, :step}}, {i, total})
          Process.put({__MODULE__, {counter, :epoch}}, {i, total})
          Process.delete({__MODULE__, {counter, :step}, :last})
          Process.delete({__MODULE__, {counter, :epoch}, :last})

          meta =
            Map.merge(about, %{
              type: :start,
              epoch: state.epoch,
              epochs: state.max_epoch,
              iterations: if(state.max_iteration > 0, do: state.max_iteration),
              compiler: inspect(Nx.Defn.default_options()[:compiler]),
              run: run
            })

          meta = if forked_from, do: Map.put(meta, :forked_from, forked_from), else: meta

          meta =
            case learning_rate(state.step_state) do
              nil -> meta
              lr -> Map.put(meta, :learning_rate, lr)
            end

          Process.put({__MODULE__, counter, :rate}, meta[:learning_rate])

          # The initial weights: where the path of Tycho.Kino.Landscape starts.
          meta = if params?, do: Map.put(meta, :params, params(state.step_state)), else: meta
          Tycho.emit(%{}, meta)

          {:continue, state}
        end)
        |> Axon.Loop.handle_event(:epoch_started, fn state ->
          rate_changed(state, counter, {run, about})
          {:continue, state}
        end)
        |> Axon.Loop.handle_event(
          :iteration_completed,
          &control(&1, counter, {run, about}, false)
        )

      if @output_transform do
        output = Map.fetch!(loop, :output_transform)

        Map.put(loop, :output_transform, fn state ->
          finish(counter, state.status, state)
          output.(state)
        end)
      else
        loop
      end
    end

    ## Changes, checkpoints, forks

    # Where the counters start: 0, or the steps of a resumed or forked state (`i`, with
    # the loss so far, for the interval loss).
    defp resumed(%{i: i, loss: loss}) do
      i = Nx.to_number(i)
      total = with l when is_number(l) <- Nx.to_number(loss), do: l * i
      {i, if(is_number(total), do: total, else: 0.0)}
    end

    defp resumed(_), do: {0, 0.0}

    @doc false
    # The learning rate of a Polaris optimizer built with a constant one: its state's
    # first element is %{scale: -learning_rate}. Nil otherwise.
    def learning_rate(%{optimizer_state: opt}) when is_tuple(opt) and tuple_size(opt) > 0 do
      case elem(opt, 0) do
        %{scale: s} = first when map_size(first) == 1 ->
          case scalar(s) do
            x when is_number(x) and x < 0 -> -x
            _ -> nil
          end

        _ ->
          nil
      end
    end

    def learning_rate(_), do: nil

    defp scalar(%Nx.Tensor{} = t),
      do: if(Nx.size(t) == 1, do: t |> Nx.reshape({}) |> Nx.to_number())

    defp scalar(x) when is_number(x), do: x
    defp scalar(_), do: nil

    # Changed by another handler of the loop (`Axon.Loop.reduce_lr_on_plateau/3`), and not as
    # asked here: told all the same, or the panels would show a rate that is no longer used.
    defp rate_changed(state, counter, run) do
      was = Process.get({__MODULE__, counter, :rate})
      now = was && learning_rate(state.step_state)

      if now && now != was do
        Process.put({__MODULE__, counter, :rate}, now)
        change = %{change: :learning_rate, value: now, previous: was}
        Tycho.emit(%{}, change_meta(state, counter, run, change))
      end
    end

    defp set_learning_rate(state, lr) do
      %{optimizer_state: opt} = step_state = state.step_state
      %{scale: s} = elem(opt, 0)
      new = if is_number(s), do: -lr, else: s |> Nx.multiply(0) |> Nx.subtract(lr)
      opt = put_elem(opt, 0, %{scale: new})
      %{state | step_state: %{step_state | optimizer_state: opt}}
    end

    defp change_meta(state, counter, {run, about}, change) do
      about
      |> Map.merge(%{
        type: :change,
        epoch: state.epoch,
        step: at_step(state, counter),
        run: run
      })
      |> Map.merge(change)
    end

    defp apply_change({kind, x}, state, counter, run)
         when kind in [:learning_rate, :learning_rate_by] do
      case learning_rate(state.step_state) do
        nil ->
          Tycho.emit(
            %{},
            change_meta(state, counter, run, %{
              change: :learning_rate,
              error:
                "the learning rate cannot change: the optimizer does not keep a constant " <>
                  "one in its state (a schedule, or not one of Polaris.Optimizers)"
            })
          )

          state

        lr ->
          new = if kind == :learning_rate, do: x, else: lr * x
          state = set_learning_rate(state, new)
          Process.put({__MODULE__, counter, :rate}, learning_rate(state.step_state))

          Tycho.emit(
            %{},
            change_meta(state, counter, run, %{change: :learning_rate, value: new, previous: lr})
          )

          state
      end
    end

    defp apply_change(:checkpoint, state, counter, run) do
      keep(state, counter, run, :requested, nil)
      Tycho.emit(%{}, change_meta(state, counter, run, %{change: :checkpoint}))
      state
    end

    defp apply_change({:checkpoint, reason}, state, counter, run) do
      keep(state, counter, run, reason, nil)
      Tycho.emit(%{}, change_meta(state, counter, run, %{change: :checkpoint, reason: reason}))
      state
    end

    defp apply_change({:fork, _pid, _ref, _variants, _at} = fork, state, counter, _run) do
      Process.put(
        {__MODULE__, counter, :forks},
        Process.get({__MODULE__, counter, :forks}, []) ++ [fork]
      )

      state
    end

    defp apply_change(_other, state, _counter, _run), do: state

    defp keep(state, counter, {run, about}, reason, metric) do
      Tycho.emit(
        %{},
        Map.merge(about, %{
          type: :checkpoint,
          epoch: state.epoch,
          step: at_step(state, counter),
          run: run,
          reason: reason,
          metric: metric,
          checkpoint: Tycho.Checkpoint.snapshot(state)
        })
      )
    end

    # `checkpoint: true | [best: metric | true, every: n]` -> %{best: name | :auto | nil, every: n | nil}
    defp check_direction(%{best: name}, modes) when is_binary(name),
      do:
        Tycho.Metric.warn_assumed(
          name,
          modes,
          "Tycho.Axon.attach/2: checkpoint: [best: #{inspect(name)}] keeps the epoch with"
        )

    defp check_direction(_, _), do: :ok

    defp prepare_checkpoint(nil), do: nil
    defp prepare_checkpoint(false), do: nil
    defp prepare_checkpoint(true), do: %{best: :auto, every: nil}

    defp prepare_checkpoint(opts) when is_list(opts) do
      Tycho.Args.options!(opts, [:best, :every], "checkpoint:")

      # Without best:, the best epoch is kept unless only every: is given.
      best =
        case Keyword.get(opts, :best, not Keyword.has_key?(opts, :every)) do
          true ->
            :auto

          false ->
            nil

          nil ->
            nil

          name when is_binary(name) or is_atom(name) ->
            to_string(name)

          other ->
            raise ArgumentError,
                  "checkpoint: best: is true or the name of a metric, got: #{inspect(other)}"
        end

      every = opts[:every]

      unless every == nil or (is_integer(every) and every > 0),
        do:
          raise(
            ArgumentError,
            "checkpoint: every: must be a number of epochs, got: #{inspect(every)}"
          )

      if best == nil and every == nil,
        do:
          raise(
            ArgumentError,
            "checkpoint: #{inspect(opts)} keeps nothing: give best: or every:, or leave checkpoint: out"
          )

      %{best: best, every: every}
    end

    defp prepare_checkpoint(other),
      do:
        raise(
          ArgumentError,
          "checkpoint: expects true or [best: metric, every: n], got: #{inspect(other)}"
        )

    defp after_epoch(state, checkpoint, counter, run) do
      measured = Process.get({__MODULE__, counter, :measured}, %{})
      if checkpoint, do: checkpoints(state, checkpoint, measured, counter, run)
      control(state, counter, run, true)
    end

    # Between two steps, and at the end of an epoch: the changes asked are applied, and a
    # pause holds the training here, applying those asked meanwhile, until it is resumed
    # or stopped. At the end of an epoch the forks that are due start too: asked while
    # the training is paused there (a breakpoint), they start from that very state.
    defp control(state, counter, {name, _} = run, boundary?) do
      state =
        name
        |> Tycho.Control.take_changes()
        |> Enum.reduce(state, &apply_change(&1, &2, counter, run))

      if boundary?, do: send_forks(state, counter, run)
      Tycho.Control.tell(name, %{epoch: state.epoch, step: at_step(state, counter)})

      case Tycho.Control.status(name) do
        :run ->
          {:continue, state}

        :stop ->
          unless @output_transform, do: finish(counter, :halted, state)
          {:halt_loop, state}

        :pause ->
          held = Tycho.Control.hold(@hold)

          # A pause is not a wait for data.
          update_timing(counter, fn m ->
            %{m | last_end: m.last_end && m.last_end + held, epoch_start: m.epoch_start + held}
          end)

          control(state, counter, run, boundary?)
      end
    end

    defp send_forks(state, counter, run) do
      {due, later} =
        Process.get({__MODULE__, counter, :forks}, [])
        |> Enum.split_with(fn {:fork, _, _, _, at} -> at == nil or state.epoch >= at end)

      Process.put({__MODULE__, counter, :forks}, later)

      for {:fork, pid, ref, variants, _at} <- due do
        snapshot = state |> Tycho.Checkpoint.snapshot() |> Map.put(:process, Tycho.Fork.process())
        send(pid, {:tycho_fork, ref, elem(run, 0), snapshot})
        Tycho.emit(%{}, change_meta(state, counter, run, %{change: :fork, variants: variants}))
      end
    end

    defp checkpoints(state, %{best: best, every: every}, measured, counter, {_, about} = run) do
      name =
        case best do
          name when is_binary(name) -> name
          _ -> if Map.has_key?(measured, "validation_loss"), do: "validation_loss", else: "loss"
        end

      value = Map.get(measured, name)
      metric = if is_number(value), do: {name, value}
      if best, do: missing_metric(measured, name, counter, run)

      improved =
        if best && is_number(value) do
          case Process.get({__MODULE__, counter, :best}) do
            nil -> true
            prev -> Tycho.better?(name, value, prev, Map.get(about, :modes, %{}))
          end
        end

      cond do
        improved ->
          Process.put({__MODULE__, counter, :best}, value)
          keep(state, counter, run, :best, metric)

        every && rem(state.epoch + 1, every) == 0 ->
          keep(state, counter, run, :every, metric)

        true ->
          :ok
      end
    end

    # A best: metric the epochs do not have keeps nothing: said once, with those they have.
    defp missing_metric(measured, name, counter, {run, _}) do
      if not Map.has_key?(measured, name) and
           Process.put({__MODULE__, counter, :missing_metric}, true) == nil do
        require Logger

        Logger.warning(
          "Tycho.Axon.attach/2 (run #{inspect(run)}): checkpoint: [best: #{inspect(name)}] keeps " <>
            "no checkpoint, as the epochs have no #{inspect(name)}. They have: " <>
            (measured |> Map.keys() |> Enum.sort() |> Enum.map_join(", ", &inspect/1))
        )
      end
    end

    # Axon 0.9 has no hook when the loop returns: the end of the last epoch is the end.
    # After the epoch handler, so the last :epoch event goes out before :done.
    if @output_transform do
      defp last_epoch(loop, _counter), do: loop
    else
      defp last_epoch(loop, counter) do
        Axon.Loop.handle_event(loop, :epoch_completed, fn state ->
          if state.epoch + 1 >= state.max_epoch, do: finish(counter, :completed, state)
          {:continue, state}
        end)
      end
    end

    defp finish(counter, status, state) do
      case Process.get({__MODULE__, :running}) do
        %{counter: ^counter} = running ->
          Process.delete({__MODULE__, :running})
          done(Map.put(running, :epoch, state.epoch), status)

        _ ->
          :ok
      end
    end

    defp done(running, status) do
      Tycho.emit(
        %{},
        Map.merge(running.about, %{
          type: :done,
          status: status,
          epoch: Map.get(running, :epoch),
          step: :counters.get(running.counter, 1),
          run: running.run
        })
      )
    end

    # After `every` steps, then `2 * every`...: Axon's own `every: n` filter fires after
    # steps 1, n + 1, 2n + 1...
    defp every_steps(1), do: :always

    defp every_steps(every), do: fn state, _event -> rem(steps(state), every) == 0 end

    # The iterations of this run of the loop, from Axon's count of its events.
    # The steps done so far, counted from those of a resumed state: at every event, not only
    # at step events, which go out every `:every` steps.
    defp at_step(state, counter) do
      n =
        Process.get({__MODULE__, counter, :first_step}, 0) + steps(state) -
          Process.get({__MODULE__, counter, :counted}, 0)

      :counters.put(counter, 1, n)
      n
    end

    defp steps(%{event_counts: counts}) do
      case counts[:iteration_completed] do
        %{total: n} -> n
        n when is_integer(n) -> n
        _ -> 0
      end
    end

    # The loss of the first batch, before any update, for Tycho.Health: by the first step
    # event, a learning rate far too high has already blown it up. Of a few rows it says
    # little, and then it is not sent.
    @rows_of_first 8

    defp first_loss(%{step_state: %{i: i, loss: loss} = step} = state, counter) do
      rows = with %{y_pred: %Nx.Tensor{shape: {n, _}}} <- step, do: n
      {_, before} = Process.get({__MODULE__, {counter, :step}}, {0, 0.0})
      if ones?(step), do: Process.put({__MODULE__, counter, :ones}, true)

      with true <- is_integer(rows) and rows >= @rows_of_first,
           l when is_number(l) <- Nx.to_number(loss) do
        Process.put({__MODULE__, counter, :first_loss}, l * Nx.to_number(i) - before)
      end

      {:continue, state}
    end

    defp first_loss(state, _), do: {:continue, state}

    # One output, and exactly 1 for every row.
    defp ones?(%{y_pred: %Nx.Tensor{shape: {n, 1}, type: {kind, _}} = p})
         when n >= @rows_of_first and kind in [:f, :bf],
         do: p |> Nx.equal(1) |> Nx.all() |> Nx.to_number() == 1

    defp ones?(_), do: false

    # How many a loss lost in the rounding may wait for the mean of more of them.
    @steps_to_wait 1000

    # The first iteration of training is skipped: Axon still reports the loss as 0.0 there.
    defp step(%{epoch: 0, iteration: 0} = state, _, _, _, _), do: {:continue, state}

    defp step(state, counter, _every, {run, about}, timing?) do
      began = now()
      at_step(state, counter)
      rate_changed(state, counter, {run, about})

      {metrics, limit} =
        state.metrics
        |> Tycho.to_numbers()
        |> interval_loss(state, {counter, :step}, @steps_to_wait)

      meta =
        about
        |> Map.merge(%{
          type: :step,
          epoch: state.epoch,
          step: :counters.get(counter, 1),
          run: run
        })
        |> unread(limit)

      meta =
        case Process.get({__MODULE__, counter, :first_loss}) do
          nil -> meta
          loss -> Map.put(meta, :first_loss, loss)
        end

      meta = if timing?, do: Map.put(meta, :timing, take_timing(counter, :interval)), else: meta
      Tycho.emit(metrics, meta)
      if timing?, do: overhead(counter, now() - began)

      {:continue, state}
    end

    ## Timing

    # Where the time of training goes, measured from Axon's events: the step itself
    # (from :iteration_started to :iteration_completed), the time between steps (getting
    # the next batch, other handlers) and this adapter's own events. Kept in the training
    # process's dictionary, per attach; in nanoseconds until reported, in seconds after.
    defp timing(loop, counter) do
      key = {__MODULE__, counter, :timing}

      loop
      |> Axon.Loop.handle_event(:started, fn state ->
        Process.put(key, %{
          first: nil,
          started: nil,
          last_end: nil,
          gap: 0,
          free: {0, 0, 0},
          held: {0, 0, 0},
          over: 0,
          interval: zero(),
          epoch: zero(),
          epoch_start: now()
        })

        {:continue, state}
      end)
      |> Axon.Loop.handle_event(:epoch_started, fn state ->
        t = now()
        update_timing(counter, &%{settled(&1) | last_end: t, epoch: zero(), epoch_start: t})
        {:continue, state}
      end)
      |> Axon.Loop.handle_event(:iteration_started, fn state ->
        t = now()

        update_timing(counter, fn m ->
          gap = if m.last_end, do: t - m.last_end, else: 0

          %{
            m
            | started: t,
              gap: gap,
              interval: add(m.interval, :gap, gap),
              epoch: add(m.epoch, :gap, gap)
          }
        end)

        {:continue, state}
      end)
      |> Axon.Loop.handle_event(:iteration_completed, fn state ->
        t = now()

        update_timing(counter, fn
          %{started: nil} = m ->
            m

          # The first step compiles the model: kept apart from the others.
          %{first: nil} = m ->
            %{m | first: t - m.started, last_end: t}

          m ->
            d = t - m.started
            # The time of this step in which widgets were running a model (Tycho.Busy).
            over = Tycho.Busy.overlap(m.started - m.gap, t)
            took = &(&1 |> add(:compute, d) |> add(:steps, 1))
            kind = if over == 0, do: :free, else: :held

            %{
              m
              | last_end: t,
                interval: took.(m.interval),
                epoch: took.(m.epoch),
                over: m.over + over
            }
            |> Map.update!(kind, &one_more(&1, m.gap, d))
        end)

        {:continue, state}
      end)
      |> first_to_run(:iteration_completed)
    end

    # The end of a step is the end of Axon's step function: Tycho's stamp runs before every
    # other handler of :iteration_completed, those added before attach/2 too (a slow one of
    # yours, Axon's log), whose time is then between steps and not in the computation.
    # Axon keeps the handlers of an event newest first, and runs them oldest first.
    defp first_to_run(%Axon.Loop{handlers: handlers} = loop, event) do
      case handlers do
        %{^event => [newest | older]} ->
          %{loop | handlers: Map.put(handlers, event, older ++ [newest])}

        _ ->
          loop
      end
    end

    defp zero,
      do: %{compute: 0, gap: 0, overhead: 0, steps: 0, waited: 0, slowed: 0, busy: 0}

    # What the steps held since the last time lost, for the interval and for the epoch alike: up
    # to a step event or the end of an epoch, so that it is all of one of each. Asked of each
    # apart, a few slow steps were lost in the mean of a whole epoch.
    defp settled(m) do
      {waited, slowed} = Tycho.Busy.lost(m.free, m.held, m.over)
      lost = &(&1 |> add(:waited, waited) |> add(:slowed, slowed) |> add(:busy, m.over))
      %{m | interval: lost.(m.interval), epoch: lost.(m.epoch), held: {0, 0, 0}, over: 0}
    end

    defp one_more({n, gaps, computes}, gap, compute), do: {n + 1, gaps + gap, computes + compute}

    defp add(acc, key, v), do: Map.update!(acc, key, &(&1 + v))
    defp now, do: System.monotonic_time()
    defp seconds(native), do: System.convert_time_unit(native, :native, :nanosecond) / 1.0e9

    defp update_timing(counter, fun) do
      key = {__MODULE__, counter, :timing}

      case Process.get(key) do
        nil -> :ok
        m -> Process.put(key, fun.(m))
      end
    end

    defp overhead(counter, d) do
      update_timing(counter, fn m ->
        %{m | interval: add(m.interval, :overhead, d), epoch: add(m.epoch, :overhead, d)}
      end)
    end

    defp take_timing(counter, which) do
      update_timing(counter, &settled/1)

      case Process.get({__MODULE__, counter, :timing}) do
        nil ->
          nil

        m ->
          acc = Map.fetch!(m, which)
          overhead = min(acc.overhead, acc.gap)
          waited = min(acc.waited, acc.gap - overhead)

          report = %{
            steps: acc.steps,
            compute: seconds(acc.compute - acc.slowed),
            # What this adapter did between steps is not waiting for data.
            data: seconds(acc.gap - overhead - waited),
            overhead: seconds(overhead),
            # Nor is waiting for the widgets, which run the model too.
            widgets: seconds(waited + acc.slowed),
            busy: seconds(acc.busy),
            first_step: m.first && seconds(m.first)
          }

          if which == :interval, do: update_timing(counter, &%{&1 | interval: zero()})
          report
      end
    end

    defp epoch(state, extras, {run, about}) do
      meta =
        Map.merge(about, %{
          type: :epoch,
          epoch: state.epoch,
          step: at_step(state, extras.counter),
          run: run
        })

      wall = now()
      epoch_timing = extras.timing? && take_timing(extras.counter, :epoch)

      epoch_start =
        extras.timing? &&
          get_in(Process.get({__MODULE__, extras.counter, :timing}), [:epoch_start])

      {t_params, meta} =
        timed(fn ->
          if extras.params?, do: Map.put(meta, :params, params(state.step_state)), else: meta
        end)

      {t_gradients, meta} =
        timed(fn ->
          case extras.gradients do
            nil -> meta
            %{compute: fun} -> Map.put(meta, :gradients, copy(fun.(state.step_state)))
          end
        end)

      {t_validation, {validation, parts}} =
        timed(fn ->
          if extras.validation,
            do:
              extras.validation.measure.(state, &predictions(&1, &2, state, extras.counter, run)),
            else: {%{}, nil}
        end)

      meta = if parts, do: Map.put(meta, :validation_parts, parts), else: meta

      meta =
        case extras.validation do
          %{baseline: %{} = baseline} -> Map.put(meta, :baseline, baseline)
          _ -> meta
        end

      meta =
        if extras.last_step_only,
          do: Map.put(meta, :last_step_only, extras.last_step_only),
          else: meta

      meta =
        case Process.get({__MODULE__, extras.counter, :losses}) do
          nil -> meta
          {inside, outside} -> Map.put(meta, :other_loss, %{inside: inside, outside: outside})
        end

      meta =
        if Process.get({__MODULE__, extras.counter, :ones}) == true and ones?(state.step_state),
          do: Map.put(meta, :always_one, true),
          else: meta

      meta =
        case frozen(state.step_state) do
          [] -> meta
          layers -> Map.put(meta, :frozen, layers)
        end

      meta =
        if epoch_timing do
          Map.put(
            meta,
            :timing,
            Map.merge(epoch_timing, %{
              seconds: if(epoch_start, do: seconds(wall - epoch_start)),
              params: extras.params? && t_params,
              gradients: extras.gradients && t_gradients,
              validation: extras.validation && t_validation,
              memory: :erlang.memory(:total)
            })
          )
        else
          meta
        end

      {metrics, limit} =
        state.metrics |> Tycho.to_numbers() |> interval_loss(state, {extras.counter, :epoch})

      meta = unread(meta, limit)
      if metrics == %{} and state.metrics != %{}, do: no_batch(state.epoch, extras.counter)

      measured = Map.merge(metrics, validation)
      Process.put({__MODULE__, extras.counter, :measured}, measured)
      Tycho.emit(measured, meta)

      # Like Axon.Loop.validate/4: handlers attached after this one (early_stop,
      # reduce_lr_on_plateau, checkpoint) can monitor "validation_loss".
      metrics = Map.merge(state.metrics, Map.new(validation, fn {k, v} -> {k, Nx.tensor(v)} end))
      {:continue, %{state | metrics: metrics}}
    end

    # Said once in a run.
    defp no_batch(epoch, counter) do
      if Process.put({__MODULE__, counter, :no_batch}, true) == nil do
        require Logger

        Logger.warning(
          "Tycho.Axon: epoch #{epoch + 1} got no batches, so nothing was trained in it and it " <>
            "has no training metrics (Axon has zeros for them). The data given to " <>
            "Axon.Loop.run/4 is read again at each epoch: one that gives its batches only " <>
            "once (a file already read to its end, a process that sent them all) is empty " <>
            "from the second on."
        )
      end
    end

    # The names and the rows go with the first ones of a run.
    defp predictions(nil, _predicted, _state, _counter, _run), do: %{}

    defp predictions(send, predicted, state, counter, run) do
      first? = Process.put({__MODULE__, counter, :sent}, true) == nil
      send.(predicted, run, state.epoch, first?)
    end

    # Axon's trainer keeps "loss" as a running average since the *start of training*
    # (its counter `i` is never reset), so late in training it barely moves and lags far
    # behind the real loss. From two readings, (i₀, L₀) and (i₁, L₁), the mean of the
    # batch losses in between is (i₁·L₁ − i₀·L₀) / (i₁ − i₀): that is what we report, for
    # the last `every` steps in step events and for the epoch in epoch events. The
    # previous reading lives in the training process's dictionary, one per attach.
    #
    # The running mean is an f32, and its rounding grows with all it has added up: after
    # losses of 10¹⁰, what is left of one of 40 is noise (a squared error of -48). When the
    # noise can be a tenth of the value, there is no loss to report. It goes down with the
    # root of the steps in between: if `wait` steps are enough, the reading is left for
    # later, from where the last one was; if not, what is known is a limit to the loss. So it
    # is while it waits, when the last loss it gave is above the limit: who shows it would
    # show it all along. Returns the metrics and that limit, or nil.
    @noise 0.1

    @doc false
    def interval_loss(metrics, state, key, wait \\ 0)

    def interval_loss(metrics, %{step_state: %{i: i, loss: loss}}, key, wait) do
      {i, from} = {Nx.to_number(i), Process.get({__MODULE__, key}, {0, 0.0})}

      # With no batch since the last reading there is nothing to say: Axon starts the metrics
      # of an epoch at zero, and those zeros were measured on nothing.
      if i > elem(from, 0),
        do: loss_since(from, metrics, {i, loss}, key, wait),
        else: {%{}, nil}
    end

    def interval_loss(metrics, _state, _key, _wait), do: {metrics, nil}

    defp loss_since({i0, total0}, metrics, {i, loss}, key, wait) do
      # A diverged loss is :nan or :infinity: kept as it is, not multiplied.
      total = with l when is_number(l) <- Nx.to_number(loss), do: l * i
      last = {__MODULE__, key, :last}

      read = fn value ->
        Process.put({__MODULE__, key}, {i, total})
        Process.put(last, value)
      end

      if is_number(total) and is_number(total0) do
        value = (total - total0) / (i - i0)
        noise = rounding(loss) * max(abs(total), abs(total0)) / :math.sqrt(i - i0)
        limit = (1 / @noise + 2) * noise

        cond do
          total0 == 0 or noise <= @noise * abs(value) ->
            read.(value)
            {Map.put(metrics, "loss", value), nil}

          # (Times the square of how much too large the noise is.)
          value != 0 and (i - i0) * (noise / (@noise * value)) ** 2 <= wait ->
            shown = Process.get(last)
            {Map.delete(metrics, "loss"), if(shown != nil and shown > limit, do: above(limit))}

          true ->
            read.(nil)
            {Map.delete(metrics, "loss"), above(limit)}
        end
      else
        read.(nil)
        # Axon's own "loss" is the mean as of the step before: after the first NaN it is still
        # a number.
        {if(is_number(total), do: metrics, else: Map.put(metrics, "loss", total)), nil}
      end
    end

    # Two digits of it, upwards.
    defp above(limit) do
      unit = :math.pow(10, Float.floor(:math.log10(limit)) - 1)
      Float.round(Float.ceil(limit / unit) * unit, 15)
    end

    defp unread(meta, nil), do: meta
    defp unread(meta, limit), do: Map.put(meta, :unread, %{"loss" => limit})

    defp rounding(%Nx.Tensor{type: {:f, 64}}), do: 2.2e-16
    defp rounding(%Nx.Tensor{type: {:f, 16}}), do: 9.8e-4
    defp rounding(%Nx.Tensor{type: {:bf, 16}}), do: 7.8e-3
    defp rounding(_), do: 1.2e-7

    # The layers that do not train, all of their weights frozen. Only what reaches the loop
    # counts: Axon (up to 0.9) trains what Axon.ModelState.freeze/2 froze in the state
    # given to Axon.Loop.run/4, and keeps still what Axon.freeze/2 froze in the model.
    defp frozen(%{model_state: %{frozen_parameters: %{} = frozen, data: %{} = data}}) do
      for {layer, kept} <- frozen,
          %{} = all <- [data[layer]],
          kept = if(is_map(kept), do: Map.keys(kept), else: List.wrap(kept)),
          Map.keys(all) -- kept == [],
          do: to_string(layer)
    end

    defp frozen(_), do: []

    ## Recurrent layers

    @doc false
    # Nx before 1.0 derives a `while` as if only its last turn counted, and that is how Axon
    # runs a recurrent layer unless it is told `unroll: :static`. The layers of the model it
    # happens to, or nil.
    def last_step_only(%Axon{} = model) do
      layers =
        for %{id: id, name: name, op: op} <- Tycho.Topology.named_nodes(model),
            op in [:lstm, :gru, :conv_lstm],
            model.nodes[id].opts[:unroll] == :dynamic,
            do: name

      if layers != [] and loses_steps?(),
        do: %{layers: layers, nx: to_string(Application.spec(:nx, :vsn))}
    end

    def last_step_only(_), do: nil

    # Asked of Nx itself, once: does the first of two steps have a gradient?
    defp loses_steps? do
      key = {__MODULE__, :loses_steps}

      case :persistent_term.get(key, nil) do
        nil ->
          answer = first_step_gradient() == 0.0
          :persistent_term.put(key, answer)
          answer

        answer ->
          answer
      end
    end

    defp first_step_gradient do
      {output, _} = Axon.input("x", shape: {nil, 2, 1}) |> Axon.gru(1, unroll: :dynamic)
      {init, predict} = Axon.build(output, compiler: Nx.Defn.Evaluator)

      Nx.with_default_backend(Nx.BinaryBackend, fn ->
        x = Nx.tensor([[[0.5], [0.5]]])
        ones = fn t -> if Nx.Type.float?(Nx.type(t)), do: Nx.broadcast(0.5, t), else: t end
        %{data: data} = state = init.(x, Axon.ModelState.empty())
        data = deep_map(data, ones)

        grad =
          Nx.Defn.jit(
            fn data, x ->
              Nx.Defn.grad(x, fn x ->
                Nx.sum(predict.(%{state | data: data}, x)[[.., 1, ..]])
              end)
            end,
            compiler: Nx.Defn.Evaluator
          )

        Nx.to_number(grad.(data, x)[[0, 0, 0]])
      end)
    rescue
      _ -> nil
    end

    defp deep_map(%Nx.Tensor{} = t, fun), do: fun.(t)
    defp deep_map(%{} = map, fun), do: Map.new(map, fn {k, v} -> {k, deep_map(v, fun)} end)

    ## Validation

    defp prepare_validation(opts) do
      case Keyword.get(opts, :validation) do
        nil ->
          nil

        data ->
          {model, loss} = model_and_loss!(opts, :validation)
          {x, y} = join(data)
          {_init, predict} = Axon.build(model)
          metrics = Keyword.get(opts, :metrics, :auto)
          by_parts = Nx.Defn.jit(&loss_by_parts(loss, &1, &2))

          labels? = Tycho.Args.labels?(y)
          if labels?, do: no_accuracy!(metrics)

          sender =
            if opts[:predictions] not in [nil, false],
              do: Tycho.Validation.sender!(model, x, y, opts[:predictions])

          answers = Tycho.Predict.output_shape(model, x)

          measure = fn %{step_state: step_state, metrics: train_metrics}, send ->
            weights = step_weights(step_state)
            pred = predict_batched(predict, weights, x)

            {sender, sent} =
              case sender do
                {more, sender} -> {sender, {pred, predict_batched(predict, weights, more)}}
                sender -> {sender, pred}
              end

            measured =
              metric_fns(metrics, train_metrics)
              |> of_labels(labels? and metrics == :auto)
              |> Map.new(fn {label, fun} -> {"validation_" <> label, number(fun.(y, pred))} end)
              |> Map.put("validation_loss", number(loss.(y, pred)))

            # (What the training measures itself stays as it says.)
            measured = Map.merge(send.(sender, sent), measured)
            {measured, parts(by_parts, y, pred)}
          end

          probe = fn %{step_state: step_state} ->
            tried(:validation, fn rows ->
              loss.(rows.(y), predict.(step_weights(step_state), rows.(x)))
            end)
          end

          %{measure: measure, probe: probe, baseline: Tycho.Baseline.of(y, answers)}
      end
    end

    # Axon's accuracy takes the largest target of a row as its class: of several labels that
    # is the first, and a right answer for any other counts as wrong.
    @one_label "Axon's accuracy takes one class per row, and the validation targets have several " <>
                 "labels: it compares the most probable label with the first of the row's, and " <>
                 "the others count as mistakes. The share of the labels that are right is " <>
                 "metrics: [accuracy: fn y, p -> Nx.mean(Nx.equal(Nx.greater(p, 0.5), y)) end]; " <>
                 "Tycho.Kino.Labels says how well each label is told"

    defp no_accuracy!(metrics) when is_list(metrics) do
      if Enum.any?(metrics, &(&1 == :accuracy or match?({:accuracy, o} when is_list(o), &1))),
        do: raise(ArgumentError, "Tycho.Axon.attach/2: metrics: #{@one_label}")
    end

    defp no_accuracy!(_auto), do: :ok

    defp of_labels(fns, false), do: fns

    defp of_labels(fns, true) do
      {accuracy, others} = Enum.split_with(fns, &(elem(&1, 0) == "accuracy"))

      if accuracy != [] and Process.put({__MODULE__, :several_labels}, true) == nil do
        require Logger
        Logger.warning("Tycho.Axon.attach/2: no validation accuracy is measured. " <> @one_label)
      end

      others
    end

    # With fewer rows than that, [] says that they are too few.
    @parts 10
    @rows_of_parts 20

    defp parts(by_parts, %Nx.Tensor{} = y, %Nx.Tensor{} = pred) do
      n = if Nx.rank(y) > 0, do: Nx.axis_size(y, 0), else: 0

      if Nx.rank(pred) > 0 and Nx.axis_size(pred, 0) == n,
        do: if(n < @rows_of_parts, do: [], else: by_parts.(y, pred) |> Nx.to_flat_list())
    rescue
      # A loss that cannot be compiled, or that takes the rows all together.
      _ -> nil
    end

    defp parts(_, _, _), do: nil

    defp loss_by_parts(loss, y, pred) do
      size = div(Nx.axis_size(y, 0), @parts)
      part = &Nx.slice_along_axis(&1, &2, (size - 1) * @parts + 1, strides: @parts)
      Nx.stack(for i <- 0..(@parts - 1), do: loss.(part.(y, i), part.(pred, i)))
    end

    # The x of a model with several inputs is a map (or a tuple) of tensors.
    defp join({_x, %Nx.Tensor{}} = data), do: data

    defp join(batches) when not is_tuple(batches) do
      {xs, ys} = batches |> Enum.to_list() |> Enum.unzip()
      {join_inputs(xs), Nx.concatenate(ys)}
    end

    defp join(other),
      do:
        raise(
          ArgumentError,
          "validation: takes {x, y} or a list of batches, y being a tensor, got: " <>
            inspect(other, limit: 5)
        )

    defp join_inputs([%Nx.Tensor{} | _] = xs), do: Nx.concatenate(xs)

    defp join_inputs([%{} = first | _] = xs),
      do:
        Map.new(first, fn {k, _} -> {k, xs |> Enum.map(&Map.fetch!(&1, k)) |> join_inputs()} end)

    defp join_inputs([first | _] = xs) when is_tuple(first) do
      List.to_tuple(
        for i <- 0..(tuple_size(first) - 1), do: xs |> Enum.map(&elem(&1, i)) |> join_inputs()
      )
    end

    defp predict_batched(predict, state, x) do
      n = x |> inputs() |> hd() |> Nx.axis_size(0)

      if n <= @batch do
        predict.(state, x)
      else
        x
        |> batches()
        |> Enum.map(&predict.(state, &1))
        |> Nx.concatenate()
        |> Nx.slice_along_axis(0, n)
      end
    end

    defp inputs(%Nx.Tensor{} = t), do: [t]
    defp inputs(%{} = x), do: x |> Map.values() |> Enum.flat_map(&inputs/1)
    defp inputs(x) when is_tuple(x), do: x |> Tuple.to_list() |> Enum.flat_map(&inputs/1)

    defp batches(%Nx.Tensor{} = t), do: Nx.to_batched(t, @batch, leftover: :repeat)

    defp batches(%{} = x) do
      {keys, parts} = Enum.unzip(x)
      parts |> Enum.map(&batches/1) |> Enum.zip_with(&Map.new(Enum.zip(keys, &1)))
    end

    defp batches(x) when is_tuple(x),
      do: x |> Tuple.to_list() |> Enum.map(&batches/1) |> Enum.zip_with(&List.to_tuple/1)

    @doc false
    # [{label, fun.(y, predicted)}] for the validation metrics.
    def metric_fns(:auto, train_metrics) do
      for {name, _} <- train_metrics,
          name = to_string(name),
          name != "loss",
          fun = axon_metric(name, []),
          do: {name, fun}
    end

    def metric_fns(list, _) when is_list(list) do
      Enum.map(list, fn
        {label, fun} when is_function(fun, 2) ->
          {to_string(label), fun}

        {name, opts} when is_atom(name) and is_list(opts) ->
          {to_string(name), axon_metric!(name, opts)}

        name when is_atom(name) ->
          {to_string(name), axon_metric!(name, [])}

        other ->
          raise ArgumentError, "invalid validation metric: #{inspect(other)}"
      end)
    end

    defp axon_metric(name, opts) do
      atom = String.to_existing_atom(name)
      Code.ensure_loaded(Axon.Metrics)

      if function_exported?(Axon.Metrics, atom, 3) or function_exported?(Axon.Metrics, atom, 2),
        do: fn y, p ->
          {y, p, opts} = if atom == :accuracy, do: positions(y, p, opts), else: {y, p, opts}
          apply(Axon.Metrics, atom, [y, p | if(opts == [], do: [], else: [opts])])
        end
    rescue
      ArgumentError -> nil
    end

    # Axon's accuracy takes a class per row: the positions (the pixels of a mask) are the rows.
    # The targets are one-hot, or have the index of the class.
    defp positions(%Nx.Tensor{} = y, %Nx.Tensor{} = p, opts) when tuple_size(p.shape) > 2 do
      k = Nx.axis_size(p, -1)
      p = Nx.reshape(p, {:auto, k})

      if Nx.size(y) == Nx.size(p),
        do: {Nx.reshape(y, {:auto, k}), p, opts},
        else: {Nx.reshape(y, {:auto}), p, Keyword.put(opts, :sparse, true)}
    end

    defp positions(y, p, opts), do: {y, p, opts}

    defp axon_metric!(name, opts) do
      axon_metric(to_string(name), opts) ||
        raise ArgumentError, "Axon.Metrics has no #{inspect(name)} metric"
    end

    defp number(%Nx.Tensor{} = t), do: t |> Nx.mean() |> Nx.to_number()
    defp number(n), do: n

    ## Gradients

    ## The flight recorder (see Tycho.Flight)

    # Before each step: the state it starts from and its batch (references, no copy).
    # After it: the loss of that step alone, from Axon's running mean; when it is
    # `factor` times the median of the last `window` steps, a spike, kept (copied) with
    # the batch and the state before the step, the first `keep` times.
    defp flight(loop, flight, counter, {name, about}) do
      key = {__MODULE__, counter, :flight}

      loop
      |> Axon.Loop.handle_event(:started, fn state ->
        # Axon's step counter and running mean as the training starts (0 for a new one,
        # the checkpoint's for a resumed one): the first step's loss is measured from them.
        {_, prev} = step_loss(state.step_state, nil)
        # A batch left by an earlier training in this process (a Livebook cell's) is not
        # this one's.
        Process.delete({Tycho.Flight, :batch})

        Process.put(key, %{
          seen: Tycho.Flight.none_seen(),
          prev: prev,
          before: nil,
          batch: nil
        })

        {:continue, state}
      end)
      |> Axon.Loop.handle_event(:iteration_started, fn state ->
        f = Process.get(key)

        Process.put(key, %{
          f
          | before: state.step_state,
            batch: Process.get({Tycho.Flight, :batch})
        })

        {:continue, state}
      end)
      |> Axon.Loop.handle_event(:iteration_completed, fn state ->
        began = now()
        f = Process.get(key)
        {loss, prev} = step_loss(state.step_state, f.prev)
        f = %{f | prev: prev}
        # The steps done so far, as step events count them.
        step = with {i, _} <- prev, do: i

        about = Map.merge(about, %{run: name, epoch: state.epoch, step: step})
        kept = fn -> taken(f.batch || {nil, nil}, weights_before(f.before)) end
        f = %{f | seen: Tycho.Flight.seen(f.seen, flight, loss, about, kept)}

        Process.put(key, %{f | before: nil, batch: nil})
        Process.delete({Tycho.Flight, :batch})
        # Tycho's own time, not a wait for data.
        overhead(counter, now() - began)
        {:continue, state}
      end)
    end

    defp step_loss(%{i: i, loss: loss}, prev) do
      i = Nx.to_number(i)

      case Nx.to_number(loss) do
        l when is_number(l) ->
          total = l * i

          case prev do
            # (Of a loss lost in the rounding, see `interval_loss/4`, the noise has spikes.)
            {i0, t0} when i > i0 ->
              value = (total - t0) / (i - i0)
              lost? = t0 != 0 and rounding(loss) * max(abs(total), abs(t0)) > 0.5 * abs(value)
              {if(not lost?, do: value), {i, total}}

            _ ->
              {nil, {i, total}}
          end

        _ ->
          {nil, nil}
      end
    end

    defp step_loss(_, _), do: {nil, nil}

    defp taken({index, batch}, {:ok, before}),
      do: %{batch: batch && Tycho.Checkpoint.copy(batch), index: index, model_state: before}

    defp taken({index, _batch}, {:error, error}), do: %{index: index, error: error}

    @doc false
    # The weights the step started from, read after it. With `donate_state?: true` (Axon
    # 0.9) a compiler such as EXLA has written the new ones over them, and reading raises:
    # the spike then says so, and the training goes on.
    def weights_before(nil), do: {:ok, nil}

    def weights_before(step_state) when not is_map_key(step_state, :model_state),
      do:
        {:error,
         "the loop keeps no weights in its state (a loop of its own rather than " <>
           "Axon.Loop.trainer/3)"}

    def weights_before(step_state) do
      {:ok, Tycho.Checkpoint.copy(step_weights(step_state))}
    rescue
      e in RuntimeError ->
        {:error,
         "the weights it started from are gone, as Axon.Loop.run/4 does with " <>
           "donate_state?: true; run without it to see the examples (#{e.message})"}
    end

    defp prepare_gradients(opts) do
      case Keyword.get(opts, :gradients) do
        nil ->
          nil

        other when not is_tuple(other) or tuple_size(other) != 2 ->
          raise ArgumentError, "gradients: takes {x, y} tensors, got: #{inspect(other)}"

        {x, y} ->
          {model, loss} = model_and_loss!(opts, :gradients)
          {_init, predict} = Axon.build(model)

          # The sample goes in as an argument: captured in the closure, its tensors would
          # clash with the traced ones under a compiler such as EXLA.
          grad =
            Nx.Defn.jit(fn state, x, y ->
              Nx.Defn.grad(state.data, fn p -> loss.(y, predict.(%{state | data: p}, x)) end)
            end)

          compute = fn
            %{model_state: %Axon.ModelState{} = state} -> grad.(state, x, y)
            _ -> %{}
          end

          probe = fn
            %{step_state: %{model_state: %Axon.ModelState{} = state}} ->
              tried(:gradients, fn rows -> loss.(rows.(y), predict.(state, rows.(x))) end)

            _ ->
              :ok
          end

          %{compute: compute, probe: probe}
      end
    end

    # A couple of rows first; a loss that takes the rows all together is tried on all of
    # them before the training is refused.
    defp tried(option, fun) do
      fun.(&first_rows/1)
    rescue
      _ -> tried_all(option, fun)
    end

    defp tried_all(option, fun) do
      fun.(& &1)
    rescue
      e in [ArgumentError, Axon.CompileError, RuntimeError, FunctionClauseError] ->
        message = e |> Exception.message() |> String.split("\n") |> hd()

        reraise ArgumentError,
                "#{@where}: #{option}: the model cannot be evaluated on it: #{message}",
                __STACKTRACE__
    end

    @probe_rows 2

    defp first_rows(%Nx.Tensor{} = t),
      do: Nx.slice_along_axis(t, 0, min(@probe_rows, Nx.axis_size(t, 0)))

    defp first_rows(%{} = x) when not is_struct(x),
      do: Map.new(x, fn {k, v} -> {k, first_rows(v)} end)

    defp first_rows(x) when is_tuple(x),
      do: x |> Tuple.to_list() |> Enum.map(&first_rows/1) |> List.to_tuple()

    defp first_rows(x), do: x

    defp model_and_loss!(opts, option) do
      model = opts[:model] || raise ArgumentError, "#{inspect(option)} needs the :model option"
      loss = opts[:loss] || raise ArgumentError, "#{inspect(option)} needs the :loss option"
      {model, loss_function(loss)}
    end

    defp loss_function(name) when is_atom(name),
      do: fn y, predicted -> apply(Axon.Losses, name, [y, predicted, [reduction: :mean]]) end

    defp loss_function(fun) when is_function(fun, 2), do: fun

    defp timed(fun) do
      t = now()
      result = fun.()
      {seconds(now() - t), result}
    end

    defp step_weights(%{model_state: state}), do: state

    # Axon >= 0.7 keeps an %Axon.ModelState{}; older versions, a plain map.
    defp params(%{model_state: %{data: data}}), do: copy(data)
    defp params(%{model_state: data}) when is_map(data), do: copy(data)
    defp params(_), do: %{}

    # Copies to the CPU so the listener does not hold device memory (EXLA/GPU).
    defp copy(%Nx.Tensor{} = t), do: Nx.backend_copy(t, Nx.BinaryBackend)
    defp copy(%{} = m), do: Map.new(m, fn {k, v} -> {k, copy(v)} end)
    defp copy(v), do: v
  end
end
