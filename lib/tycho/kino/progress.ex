if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Progress do
    @moduledoc """
    Where the training is and controls for it: epoch out of total with a bar, steps per
    second, elapsed time and estimated time left, the latest metrics, and **Pause** /
    **Stop** buttons.

        Tycho.Kino.Progress.new()

    The buttons go through `Tycho.Control`: `Tycho.Axon.attach/2` honors them on
    the next iteration (stop ends the loop as halted and returns the current state; pause
    holds the training until resumed). For a hand-written loop, call
    `Tycho.Control.check/1` in it. A pause or a stop asked elsewhere (another panel,
    `Tycho.Control.request/2`, an action of `Tycho.Diagnosis`) shows here too, within half
    a second; of a training followed from another machine, a pause asked there. The elapsed time counts the time paused; the steps per second do not.

    With `Tycho.Axon.attach/2` it also changes the training while it runs (see
    `Tycho.Control.change/2`): a slider for the **learning rate** (for an optimizer
    of `Polaris.Optimizers` with a constant one; ÷2 and ×2 beside it), a **Checkpoint**
    button that keeps the state now (`Tycho.Checkpoint`), and the list of the changes
    made, with the epoch and step of each.

    The time left assumes that the epochs (or generations) ahead take as long as the last
    five did, leaving out the time paused and, once there is a second epoch, the first one,
    which carries the compilation (with Axon on EXLA, 6 s of a 7 s training: until the
    second epoch ends, the time left is a hundred times too long). The total is the one
    announced by the `:start` event (`epochs` of `Axon.Loop.run/4`) or given in `:total`.
    Against the time that was left: epochs of even length, within 3%; of random lengths
    (50 to 350 ms), 0.7 to 1.5 times; a slow epoch every four (six times longer), a third to
    1.4 times; epochs that grow longer as it goes, too short (a fifth to 0.9 times).

    A training that raises says nothing of it, nor does one whose process was killed, or a
    recording of either played back. So a training that is silent for longer than it uses to be
    (30 s, or three times its longest silence so far) is no longer said to be running: the
    panel says for how long there has been no news of it, with no time left, until the next
    event. A pause is no silence while the training holds: once it said that it does, until its
    process is gone. Asked for and not seen by the training yet, it is "pausing…".

    It follows one training at a time: the run named in `:run`, or else the latest one that
    started. Another training at the same time is left out, even once the one it shows
    ends (a new one that starts is shown); so is one under the same name from another
    process. The buttons control the run it shows.

    Options:
      * `:total`: number of epochs or generations, when the events do not say it;
      * `:run`: only follow (and control) the run with this name;
      * `:id`: listener id (default `:tycho_progress`).
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "progress.js"

    @shown_metrics 4
    # How often what was asked of the run is read, while it trains.
    @asked_every 500
    # For how long a training may say nothing and still be said to run: this many ms, or this
    # many times its longest silence.
    @patience 30_000
    @silences 3

    def new(opts \\ []) do
      Tycho.Args.options!(opts, ~w(total run id)a, "Tycho.Kino.Progress.new/1")

      unless opts[:total] == nil or (is_integer(opts[:total]) and opts[:total] > 0),
        do:
          raise(
            ArgumentError,
            "Tycho.Kino.Progress.new/1: total: is how many epochs or generations, a positive " <>
              "integer, got: #{inspect(opts[:total])}"
          )

      unless is_binary(opts[:run]) or is_atom(opts[:run]) or is_number(opts[:run]),
        do:
          raise(
            ArgumentError,
            "Tycho.Kino.Progress.new/1: run: is the name of a run, a string or an atom, got: " <>
              inspect(opts[:run])
          )

      id = Keyword.get(opts, :id, :tycho_progress)
      widget = Kino.JS.Live.new(__MODULE__, %{total: opts[:total], run: opts[:run]})

      Tycho.listen(
        id,
        fn measurements, meta ->
          if Map.get(meta, :type) in [
               :start,
               :step,
               :epoch,
               :generation,
               :done,
               :change,
               :checkpoint
             ] do
            # What was asked of the run as it emitted this: when the widget handles it,
            # that may have changed.
            asked = Tycho.Control.status(meta[:run])

            Kino.JS.Live.cast(
              widget,
              {:event, time(meta), measurements,
               Map.drop(meta, [:params, :gradients, :fitness, :checkpoint]), self(), asked}
            )
          end

          :ok
        end,
        Tycho.Kino.Assets.listening(widget, opts)
      )

      widget
    end

    defp now, do: System.monotonic_time(:millisecond)

    # When the event happened, on this clock: events read from a recording all at once
    # (Tycho.Remote) carry the time they were recorded, so the elapsed time and the
    # estimate are the training's, not the reading's.
    defp time(%{emitted_at: at}) when is_integer(at),
      do: now() - max(0, System.os_time(:millisecond) - at)

    defp time(_meta), do: now()

    @doc false
    # Pure state transition, so it can be tested without a browser. `pid` is the process the
    # event came from (`nil`: unknown), `asked` what was asked of its run then.
    def apply_event(state, t, measurements, meta, pid \\ nil, asked \\ :run)

    def apply_event(state, t, measurements, %{type: :start} = meta, pid, asked) do
      # One that goes on from an epoch has the epochs and the steps before it done.
      from = if Tycho.Kino.Follow.goes_on?(meta), do: meta.epoch, else: 0

      %{
        fresh(state.fixed_total)
        | run: meta[:run] || state.run,
          before: before(state, meta[:run] || state.run),
          pid: pid,
          # A replay of a run stopped long ago: only what is asked from now on counts.
          asked: asked,
          status: "running",
          started: t,
          last: t,
          total: state.fixed_total || positive(meta[:epochs]),
          epoch: if(from > 0, do: from - 1),
          completed: from,
          step: count(meta[:step]) || 0,
          hyperparams: Map.get(meta, :hyperparams, %{}),
          learning_rate: rate_value(meta[:learning_rate])
      }
      |> metrics(measurements, meta)
    end

    def apply_event(state, t, measurements, meta, pid, asked) do
      run = meta[:run]
      # Who says that it is held, when it does: from here, or what a training elsewhere says.
      holder = if Map.has_key?(meta, :remote), do: :far, else: pid || :unknown
      meta = Map.merge(meta, %{asked: asked, holder: holder})

      cond do
        # Under the same name, from another process while the one shown trains: a second
        # training, which would be mixed with the first. Left out, as one beside it is.
        twin?(state, run, pid, meta) ->
          %{state | twins: MapSet.put(state.twins, pid)}

        same_run?(state.run, run) or state.status == "waiting" ->
          event(%{state | run: run || state.run}, t, measurements, meta)

        # The run it followed has ended, and this one was not training beside it (a genetic
        # algorithm, which has no start event, after an Axon training): from where it is.
        state.status in ~w(done stopped failed) and not MapSet.member?(state.beside, name(run)) ->
          event(
            %{fresh(state.fixed_total) | run: run, before: before(state, run)},
            t,
            measurements,
            meta
          )

        # Another training at the same time: one at a time, or both would be mixed. Not even
        # once the one it followed ends: after a Stop, a panel that went on to show another
        # training still running would look as if the Stop had not worked.
        true ->
          %{state | beside: MapSet.put(state.beside, name(run))}
      end
    end

    # The trainings shown before this one, to say that the panel has only the last.
    defp before(%{status: "waiting"} = state, _run), do: state.before

    defp before(state, run),
      do: Tycho.Kino.Follow.before(state.before, name(state.run), name(run))

    defp twin?(state, run, pid, meta) do
      Map.get(meta, :type) in [:step, :epoch, :generation, :done] and is_pid(pid) and
        is_pid(state.pid) and pid != state.pid and same_run?(state.run, run) and
        (MapSet.member?(state.twins, pid) or (state.status == "running" and alive?(state.pid)))
    end

    # A training in another node is taken as alive: it says when it ends.
    defp alive?(pid) when node(pid) == node(), do: Process.alive?(pid)
    defp alive?(_), do: true

    defp name(run) when is_atom(run) and run != nil, do: Atom.to_string(run)
    defp name(run), do: run

    defp same_run?(a, b) when is_atom(a) and a != nil, do: same_run?(Atom.to_string(a), b)
    defp same_run?(a, b) when is_atom(b) and b != nil, do: same_run?(a, Atom.to_string(b))
    defp same_run?(a, b), do: a == b

    # When the training was last heard of, and its longest silence. Held, it is silent because
    # it was asked to be.
    defp heard(%{last: last, control: control, holder: holder} = state, t)
         when last == nil or control == "pause" or holder != nil,
         do: %{state | last: t}

    defp heard(state, t),
      do: %{state | last: max(t, state.last), silence: max(state.silence, t - state.last)}

    # Held: it said so itself, and nothing says otherwise. A process that is gone holds nothing,
    # nor does a recording played back, of which nobody asked for a pause here. Of a training
    # elsewhere, what it said is all there is.
    defp held?(%{control: "pause", holder: :far}), do: true

    defp held?(%{control: "pause", holder: holder, asked: :pause}) when holder != nil,
      do: holder == :unknown or alive?(holder)

    defp held?(_), do: false

    # Let go: the time it was held is no silence of the training.
    defp let_go(new, state),
      do: if(held?(state) and new.control != "pause", do: %{new | last: now()}, else: new)

    defp event(state, t, measurements, meta) do
      state = heard(state, t)

      case meta do
        # Held, or going on again: said by the training itself, wherever it was asked. A Stop
        # asked meanwhile is what comes next.
        %{type: :change, change: change} = m when change in [:pause, :resume] ->
          cond do
            state.control == "stop" -> state
            change == :pause -> control(%{state | asked: m.asked, holder: m.holder}, "pause")
            true -> control(%{state | asked: m.asked, holder: nil}, "run")
          end

        %{type: :change} = m ->
          state =
            case m do
              %{change: :learning_rate, value: v} when is_number(v) and v > 0 ->
                %{state | learning_rate: v}

              # A breakpoint paused the run: the button resumes it.
              %{change: :break} ->
                control(%{state | asked: m.asked, holder: m.holder}, "pause")

              _ ->
                state
            end

          %{state | changes: Enum.take([change_text(m) | state.changes], 8)}

        %{type: :checkpoint} = m ->
          entry = %{epoch: m[:epoch], reason: to_string(m[:reason])}
          %{state | checkpoints: [entry | state.checkpoints]}

        %{type: :step} = m ->
          state
          |> ensure_started(t)
          |> Map.merge(%{
            step: count(m[:step]) || state.step,
            epoch: count(m[:epoch]) || state.epoch,
            holder: nil
          })
          |> rate(t, m[:step])
          |> metrics(measurements, m)

        %{type: type} = m when type in [:epoch, :generation] ->
          n =
            count(m[:epoch]) || count(m[:generation]) ||
              if(state.epoch, do: state.epoch + 1, else: 0)

          state = ensure_started(state, t)
          step = count(m[:step]) || state.step

          # The same number again (a genetic algorithm's generation and then the weights of
          # its best, as an epoch): one epoch, not two.
          if n == state.epoch and state.completed == n + 1 do
            metrics(%{state | step: step}, measurements, m)
          else
            held = state.held + round(1000 * seconds(m[:held]))

            %{
              state
              | epoch: n,
                completed: n + 1,
                # As if the training had never been paused, for the time left.
                epoch_times: Enum.take([t - held | state.epoch_times], Tycho.TimeLeft.kept()),
                held: held,
                step: step
            }
            |> metrics(measurements, m)
          end

        %{type: :done} = m ->
          %{
            state
            | status:
                case m[:status] do
                  :halted -> "stopped"
                  :failed -> "failed"
                  _ -> "done"
                end,
              finished: t,
              step: count(m[:step]) || state.step,
              control: "run"
          }

        _ ->
          state
      end
    end

    @doc false
    # What is asked of the run now (`Tycho.Control.status/1`), by this panel or not. Only a
    # change counts: a breakpoint of a training elsewhere pauses it with nothing asked here.
    def asked(%{asked: asked} = state, asked), do: state

    def asked(state, asked), do: control(%{state | asked: asked}, Atom.to_string(asked))

    # The steps per second are measured afresh after a pause, which is no part of a step.
    defp control(%{control: "pause"} = state, control) when control != "pause",
      do: %{state | control: control, rate_mark: nil}

    defp control(state, control), do: %{state | control: control}

    # What an event says, when it says it as it should: a hand-written one may not.
    defp count(n) when is_integer(n) and n >= 0, do: n
    defp count(_), do: nil

    defp positive(n) when is_integer(n) and n > 0, do: n
    defp positive(_), do: nil

    defp seconds(s) when is_number(s) and s > 0, do: s
    defp seconds(_), do: 0

    defp rate_value(v) when is_number(v) and v > 0, do: v
    defp rate_value(_), do: nil

    @doc false
    def fresh(total) do
      %{
        run: nil,
        status: "waiting",
        started: nil,
        finished: nil,
        last: nil,
        silence: 0,
        total: total,
        fixed_total: total,
        epoch: nil,
        completed: 0,
        step: 0,
        epoch_times: [],
        held: 0,
        rate: nil,
        rate_mark: nil,
        metrics: %{},
        hyperparams: %{},
        control: "run",
        asked: :run,
        # The process that said that the training is held, until it goes on; `:far` of one
        # elsewhere.
        holder: nil,
        learning_rate: nil,
        changes: [],
        checkpoints: [],
        # The runs heard of while it followed another one.
        beside: MapSet.new(),
        # The trainings it showed before this one.
        before: [],
        # The process its start came from, and others under the same name.
        pid: nil,
        twins: MapSet.new()
      }
    end

    defp change_text(m) do
      at =
        if m[:step],
          do: "epoch #{(m[:epoch] || 0) + 1}, step #{m[:step]}",
          else: "end of epoch #{(m[:epoch] || 0) + 1}"

      text =
        case m do
          %{error: error} ->
            "refused: " <> error

          %{change: :learning_rate, value: v, previous: p} ->
            "learning rate #{fmt(p)} → #{fmt(v)}"

          %{change: :learning_rate, value: v} ->
            "learning rate → #{fmt(v)}"

          %{change: :checkpoint, reason: reason} when reason not in [nil, :requested] ->
            "checkpoint kept (#{reason})"

          %{change: :checkpoint} ->
            "checkpoint kept"

          %{change: :break, title: title} ->
            "paused at a breakpoint: #{title}"

          %{change: :fork, variants: vs} ->
            "forked into #{length(vs)}"

          %{change: c} when is_atom(c) or is_binary(c) ->
            to_string(c)

          %{change: c} ->
            inspect(c)

          _ ->
            "change"
        end

      %{at: at, text: text, error: Map.has_key?(m, :error)}
    end

    defp fmt(x) when is_float(x) and x != 0 and abs(x) < 1.0e-3,
      do: :io_lib.format("~.2e", [x]) |> to_string()

    defp fmt(x) when is_float(x), do: x |> Float.round(6) |> to_string()
    defp fmt(x), do: to_string(x)

    defp ensure_started(%{started: nil} = s, t), do: %{s | started: t, status: "running"}
    defp ensure_started(s, _), do: s

    # Paused, and the panel has yet to hear it goes on: the time since the last step is not
    # a step's.
    defp rate(%{control: "pause"} = state, t, step) when is_integer(step),
      do: %{state | rate_mark: {t, step}}

    defp rate(state, t, step) when is_integer(step) do
      case state.rate_mark do
        {t0, s0} when t > t0 and step > s0 ->
          r = (step - s0) / ((t - t0) / 1000)
          smooth = if state.rate, do: 0.7 * state.rate + 0.3 * r, else: r
          %{state | rate: smooth, rate_mark: {t, step}}

        _ ->
          %{state | rate_mark: {t, step}}
      end
    end

    defp rate(state, _, _), do: state

    defp metrics(state, measurements, meta) do
      # A loss that became NaN is the latest one, and what there is to know: the last number
      # before it would say that all is well.
      latest =
        for {k, v} <- measurements,
            is_number(v) or v in [:nan, :infinity, :neg_infinity],
            into: %{},
            do: {to_string(k), v}

      # Nor does the last loss that could be read say how it is now (`meta.unread`).
      latest = Map.merge(latest, Tycho.Metric.unread(meta))
      %{state | metrics: Map.merge(state.metrics, latest)}
    end

    @doc false
    # What the browser needs: everything already computed except the clock.
    def view(state, now) do
      elapsed = if state.started, do: (state.finished || now) - state.started, else: 0

      # Past the total it was given, the total was wrong: nothing is known of what is left.
      eta =
        if state.total && state.status == "running",
          do:
            Tycho.TimeLeft.estimate(
              state.epoch_times,
              state.started,
              state.total - state.completed
            )

      %{
        run: state.run && to_string(state.run),
        shown: Tycho.Kino.Follow.shown(state),
        status: state.status,
        epoch: state.epoch,
        completed: state.completed,
        total: state.total,
        step: state.step,
        rate: state.rate,
        elapsed: elapsed,
        eta: eta,
        quiet:
          if(state.status == "running" and state.last != nil and not held?(state),
            do: max(0, now - state.last)
          ),
        patience: max(@patience, @silences * state.silence),
        metrics:
          state.metrics
          |> Enum.sort_by(fn {k, _} -> {String.starts_with?(k, "validation_"), k} end)
          |> Enum.take(@shown_metrics * 2)
          |> Enum.map(fn {k, v} -> [k, v] end),
        control: state.control,
        holding: state.holder != nil,
        learning_rate: state.learning_rate,
        changes: state.changes,
        checkpoints: length(state.checkpoints),
        last_checkpoint: List.first(state.checkpoints)
      }
    end

    @impl true
    def init(opts, ctx) do
      {:ok, assign(ctx, state: %{fresh(opts.total) | run: opts.run}, asking: false, held: false)}
    end

    @impl true
    def handle_connect(ctx), do: {:ok, view(ctx.assigns.state, now()), ctx}

    @impl true
    def handle_cast({:event, t, measurements, meta, pid, asked}, ctx) do
      state = apply_event(ctx.assigns.state, t, measurements, meta, pid, asked)
      broadcast_event(ctx, "state", view(state, now()))
      {:noreply, ctx |> assign(state: state, held: held?(state)) |> ask_later()}
    end

    # The training says that it is held only once it looks (at its next step), and that it will
    # stop, never: what was asked of it is read here, while it trains. So is whether one that is
    # held is still there.
    defp ask_later(%{assigns: %{asking: false, state: %{status: "running"}}} = ctx) do
      Process.send_after(self(), :asked, @asked_every)
      assign(ctx, asking: true)
    end

    defp ask_later(ctx), do: ctx

    @impl true
    def handle_info(:asked, ctx) do
      state = ctx.assigns.state

      new =
        if state.status == "running",
          do: asked(state, Tycho.Control.status(state.run)),
          else: state

      new = let_go(new, state)
      held = held?(new)

      if new.control != state.control or held != ctx.assigns.held,
        do: broadcast_event(ctx, "state", view(new, now()))

      {:noreply, ctx |> assign(state: new, held: held, asking: false) |> ask_later()}
    end

    def handle_info(_message, ctx), do: {:noreply, ctx}

    @impl true
    def handle_event("learning_rate", %{"value" => value}, ctx)
        when is_number(value) and value > 0 do
      Tycho.Control.change(ctx.assigns.state.run, {:learning_rate, value * 1.0})
      {:noreply, ctx}
    end

    def handle_event("checkpoint", _, ctx) do
      Tycho.Control.change(ctx.assigns.state.run, :checkpoint)
      {:noreply, ctx}
    end

    def handle_event("control", %{"action" => action}, ctx)
        when action in ["pause", "resume", "stop"] do
      state = ctx.assigns.state

      Tycho.Control.request(state.run, String.to_existing_atom(action))

      asked = Tycho.Control.status(state.run)
      state = %{state | asked: asked} |> control(Atom.to_string(asked)) |> let_go(state)
      broadcast_event(ctx, "state", view(state, now()))
      {:noreply, assign(ctx, state: state, held: held?(state))}
    end

    # Anything else from the page (an older version of it, a value out of range) is not an
    # error worth losing the panel for.
    def handle_event(_event, _payload, ctx), do: {:noreply, ctx}
  end
end
