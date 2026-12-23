if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Flight do
    @moduledoc """
    The loss spikes of a training, as `Tycho.Flight` records them, and the examples
    that carried each.

    > #### Experimental {: .warning}
    >
    > Its functions and options may still change in a 0.x version.

        loop
        |> Tycho.Axon.attach(run: "r", flight: true)
        |> Axon.Loop.run(Tycho.Flight.batches(train), Axon.ModelState.empty(), epochs: 10)

        Tycho.Kino.Flight.new(run: "r", model: model, loss: :mean_squared_error)

    For each spike: the loss of the steps before it and of the spike, with their
    median; the verdict of `Tycho.Flight.explain/4` in words; each example's share of
    the step's gradient, largest first (a spike carried by one example shows as one
    long bar); the example's loss, target and prediction; and the layers the step's
    gradient went to.

    A training in Python with `flight=` in `run.start()` sends its spikes taken apart
    already (`guides/from_python.md`): `new(run: name)` shows them, without `:model` and
    `:loss`, and without Axon.

    Options:
      * `:model`, `:loss`: to take the spikes of a training in Elixir apart (without them,
        the widget shows the spikes only): an Axon model, or `fn weights, x -> predicted end`
        for one of `Tycho.Loop`, and the name of a loss of Axon or `fn y, predicted -> loss end`;
      * `:classes`: class names, for targets that are classes;
      * `:run`: only this run's spikes;
      * `:recording`: the spikes of a recording (a `.tycho` file) instead of a live
        training;
      * `:id`: the listener's id (default `:tycho_flight`).
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "flight.js"

    alias Tycho.Flight

    # Examples sent to the page: the largest shares, then the most negative ones.
    @top 40
    @bottom 8

    def new(opts \\ []) do
      Tycho.Args.options!(
        opts,
        ~w(run id model loss classes recording)a,
        "Tycho.Kino.Flight.new/1"
      )

      if is_nil(opts[:model]) != is_nil(opts[:loss]),
        do: raise(ArgumentError, "Tycho.Kino.Flight.new/1: model: and loss: go together")

      if is_atom(opts[:loss]) and opts[:loss] != nil and not Code.ensure_loaded?(Axon.Losses),
        do:
          raise(
            ArgumentError,
            "Tycho.Kino.Flight.new/1: loss: is the name of a loss of Axon, which is not here: " <>
              "give a function, fn y, predicted -> loss end"
          )

      spikes =
        case opts[:recording] do
          nil ->
            []

          path when is_binary(path) ->
            for s <- Flight.spikes(path),
                opts[:run] == nil or s.run == to_string(opts[:run]),
                do: s

          other ->
            raise ArgumentError, "recording: must be a path, got: #{inspect(other)}"
        end

      live = opts[:recording] == nil

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          spikes: spikes,
          live: live,
          run: opts[:run] && to_string(opts[:run]),
          model: opts[:model],
          loss: opts[:loss],
          classes: opts[:classes] && Enum.map(opts[:classes], &to_string/1)
        })

      if live do
        Tycho.listen(
          Keyword.get(opts, :id, :tycho_flight),
          fn measurements, meta ->
            if meta[:type] == :spike,
              do: Kino.JS.Live.cast(widget, {:spike, Flight.spike(measurements, meta)})
          end,
          Tycho.Kino.Assets.listening(widget, opts)
        )
      end

      widget
    end

    @impl true
    def init(opts, ctx) do
      ctx = assign(ctx, Map.merge(opts, %{explained: %{}, computing: nil}))
      {:ok, explain_next(ctx)}
    end

    @impl true
    def handle_connect(ctx), do: {:ok, payload(ctx.assigns), ctx}

    @impl true
    def handle_cast({:spike, spike}, ctx) do
      ctx = assign(ctx, spikes: ctx.assigns.spikes ++ [spike])
      {:noreply, ctx |> explain_next() |> update()}
    end

    @impl true
    def handle_info({:explained, i, result}, %{assigns: %{computing: {ref, i}}} = ctx) do
      Process.demonitor(ref, [:flush])
      ctx = assign(ctx, explained: Map.put(ctx.assigns.explained, i, result), computing: nil)
      {:noreply, ctx |> explain_next() |> update()}
    end

    def handle_info({:DOWN, ref, :process, _, _}, %{assigns: %{computing: {ref, i}}} = ctx) do
      ctx = assign(ctx, explained: Map.put(ctx.assigns.explained, i, :failed), computing: nil)
      {:noreply, ctx |> explain_next() |> update()}
    end

    def handle_info(_, ctx), do: {:noreply, ctx}

    defp update(ctx) do
      broadcast_event(ctx, "update", payload(ctx.assigns))
      ctx
    end

    # One spike at a time, away from the widget: per-example gradients take a while.
    # Those the training took apart itself (in Python) only need reading.
    defp explain_next(%{assigns: %{computing: {_, _}}} = ctx), do: ctx

    defp explain_next(ctx) do
      a = ctx.assigns

      next =
        Enum.find_index(Enum.with_index(a.spikes), fn {s, i} ->
          not Map.has_key?(a.explained, i) and (Flight.explained?(s) or a.model != nil)
        end)

      case next do
        nil ->
          ctx

        i ->
          spike = Enum.at(a.spikes, i)

          if Flight.explained?(spike) do
            ctx
            |> assign(explained: Map.put(a.explained, i, Flight.explain(spike)))
            |> explain_next()
          else
            assign(ctx, computing: {explain_away(spike, i, a), i})
          end
      end
    end

    defp explain_away(spike, i, a) do
      me = self()
      opts = if a.classes, do: [classes: a.classes], else: []

      {_pid, ref} =
        spawn_monitor(fn ->
          send(me, {:explained, i, Flight.explain(spike, a.model, a.loss, opts)})
        end)

      ref
    end

    defp payload(a) do
      %{
        live: a.live,
        run: a.run,
        model: a.model != nil,
        spikes:
          a.spikes
          |> Enum.with_index()
          |> Enum.map(fn {s, i} ->
            %{
              i: i,
              run: s.run,
              step: s.step,
              epoch: s.epoch,
              batch: get_in(s, [:flight, :index]),
              loss: s.loss,
              median: s.median,
              ratio: s.ratio,
              window: s.window || [],
              kept: match?(%{batch: {_, _}}, s.flight) or match?(%{explained: _}, s.flight),
              explain: explanation(a, i, s)
            }
          end)
      }
    end

    defp explanation(a, i, spike) do
      case {a.explained[i], a.computing} do
        {nil, {_, ^i}} -> %{state: "computing"}
        # An Axon spike, without the model and loss to take it apart.
        {nil, _} -> if a.model == nil and not Flight.explained?(spike), do: %{state: "model"}
        {:failed, _} -> %{state: "failed"}
        {%{examples: nil, text: text}, _} -> %{state: "none", text: text}
        {r, _} -> encode(r)
      end
    end

    defp encode(r) do
      shown =
        if length(r.examples) > @top + @bottom,
          do: Enum.take(r.examples, @top) ++ Enum.take(r.examples, -@bottom),
          else: r.examples

      %{
        state: "done",
        text: r.text,
        n: r.n,
        carry: r.carry,
        median_loss: r.median_loss,
        examples:
          Enum.map(
            shown,
            &Map.take(&1, [:row, :index, :loss, :share, :norm, :target, :prediction, :input])
          ),
        layers: r.layers
      }
    end
  end
end
