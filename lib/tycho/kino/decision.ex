if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Decision do
    @moduledoc """
    A large decision map: the network's output painted over the input plane, with the
    samples on top, redrawn every epoch.

        Tycho.Kino.Decision.new(model, x, y, classes: ["no", "yes"])

      * background: color of the class the network picks at each point, stronger where it
        is more certain;
      * dark line: the decision boundary (where the choice changes);
      * points: the samples in the color of their right class; a black outline marks the
        ones the network gets wrong;
      * hover over the map to see what the network says at that point;
      * the epoch slider goes back in time, as in `Tycho.Kino.Graph`.

    Works for a binary output (1 unit: 0.5 decides after a sigmoid, and 0 otherwise, as for a
    logit) and for several classes (softmax or linear). With more than two inputs, pick the
    axes in `:axes`; the other inputs get sliders in the widget itself, which start at their
    means. The samples are drawn by their place on the two axes, and each is right or wrong
    with its own values of all the inputs: one can be right over the color of another class.

    `y` can be the class index (`{n}` or `{n, 1}`) or one-hot (`{n, classes}`). A row with a
    NaN or an infinite input has no place on the map: it is left out, and the widget says so.
    Where the network gives NaN the map is gray.

    It follows one training at a time, and says which one it leaves out.

    Options:
      * `:features`: input names (axis labels), one per input;
      * `:classes`: class names, one per class (default "0"/"1" in the binary case);
      * `:axes`: `{i, j}`, the inputs on the horizontal and vertical axes (default `{0, 1}`);
      * `:resolution`: grid pixels per side (default 100, from 20 to 200);
      * `:samples`: how many rows of `x` to draw (default 1500, evenly
        spaced), or `:all`;
      * `:run`: only listen to the training attached with this same `run:`;
      * `:id`: listener id (default `:tycho_decision`).
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "decision.js"

    alias Tycho.Kino.Follow
    alias Tycho.Kino.Graph
    alias Tycho.Kino.Relay

    def new(model, x, y, opts \\ []) do
      Tycho.Args.options!(
        opts,
        ~w(classes features axes resolution samples run id)a,
        "Tycho.Kino.Decision.new/4"
      )

      topology = Tycho.Topology.from(model)
      n = topology.input.units
      id = Keyword.get(opts, :id, :tycho_decision)
      x = Tycho.Args.tensor!(x, "x")
      y = Tycho.Args.tensor!(y, "y")
      Tycho.Args.same_rows!(x, y)

      unless match?({_, ^n}, Nx.shape(x)) do
        raise ArgumentError, "x must have shape {samples, #{n}}, got: #{inspect(Nx.shape(x))}"
      end

      if n < 2, do: raise(ArgumentError, "the decision map needs at least 2 inputs")

      outputs = List.last(topology.layers).units
      classes = Tycho.Args.class_names!(opts[:classes], outputs)
      features = Tycho.Args.feature_names!(opts[:features], x, n)
      Tycho.Predict.check_columns!(y, outputs, "Tycho.Kino.Decision")
      rows = Nx.axis_size(x, 0)
      {[x, y], lost} = Tycho.Args.whole_rows!(x, y)
      {[x, y], _rows} = Tycho.Args.sample([x, y], Keyword.get(opts, :samples, 1500))
      labels = Tycho.Examples.labels!(y, "Tycho.Kino.Decision")
      Tycho.Predict.check_classes!(labels, outputs, "Tycho.Kino.Decision")

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          client: %{
            topology: topology,
            inputs: features,
            classes: classes,
            axes: axes(Keyword.get(opts, :axes, {0, 1}), n),
            resolution: resolution(Keyword.get(opts, :resolution, 100)),
            samples: Nx.to_list(x),
            labels: labels,
            rows: rows,
            lost: lost
          },
          map: Tycho.Architecture.from_topology(topology)
        })

      # The weights become lists in the widget: one behind a fast training skips epochs
      # instead of slowing it down.
      relay = Relay.start(widget)

      Tycho.listen(
        id,
        fn
          _measurements, %{type: type} = meta when type in [:start, :epoch] ->
            # A key per run: those of one do not take the place of another's.
            key = if type == :epoch, do: {:epoch, Map.get(meta, :run), self()}
            Relay.cast(relay, {:event, brief(meta), self(), meta[:params]}, key)

          _measurements, %{type: :done} = meta ->
            Relay.cast(relay, {:event, brief(meta), self(), nil})

          _, _ ->
            :ok
        end,
        Tycho.Kino.Assets.listening(widget, opts)
      )

      widget
    end

    defp brief(meta), do: Map.take(meta, [:type, :run, :epoch])

    defp axes({a, b}, n)
         when is_integer(a) and is_integer(b) and a != b and a in 0..(n - 1)//1 and
                b in 0..(n - 1)//1,
         do: [a, b]

    defp axes(other, n),
      do:
        raise(
          ArgumentError,
          ":axes must be {i, j} with two different indices between 0 and #{n - 1}, " <>
            "got: #{inspect(other)}"
        )

    defp resolution(r) when is_integer(r) and r in 20..200, do: r

    defp resolution(r),
      do:
        raise(ArgumentError, ":resolution must be an integer from 20 to 200, got: #{inspect(r)}")

    @impl true
    def init(%{client: client, map: map}, ctx) do
      {:ok,
       assign(ctx,
         client: client,
         map: map,
         follow: Follow.new(),
         history: [],
         nothing: nil,
         left: nil,
         ended: nil
       )}
    end

    @impl true
    def handle_connect(ctx) do
      payload =
        Map.merge(notes(ctx), %{
          opts: ctx.assigns.client,
          history: Enum.reverse(ctx.assigns.history)
        })

      {:ok, payload, ctx}
    end

    @impl true
    def handle_cast({:event, meta, pid, params}, ctx) do
      case Follow.event(ctx.assigns.follow, meta, pid) do
        {:leave, follow, nil} ->
          {:noreply, assign(ctx, follow: follow)}

        {:leave, follow, name} ->
          ctx = assign(ctx, follow: follow)
          {:noreply, note(ctx, left: Follow.left_out(name, follow))}

        {:clear, follow} ->
          {:noreply, ctx |> assign(follow: follow, left: nil) |> reset(nil) |> show(meta, params)}

        # The same one, from an epoch: what it had until there stays.
        {:goes_on, follow} ->
          {:noreply, ctx |> assign(follow: follow) |> reset(meta.epoch) |> show(meta, params)}

        {:keep, follow} ->
          ctx = ctx |> assign(follow: follow) |> Follow.ended(meta, ctx.assigns.history == [])
          {:noreply, show(ctx, meta, params)}
      end
    end

    defp reset(ctx, before) do
      kept =
        for s <- ctx.assigns.history,
            before != nil and is_integer(s.epoch) and s.epoch < before,
            do: s

      ctx = assign(ctx, history: kept, nothing: nil, ended: nil)
      broadcast_event(ctx, "reset", Map.put(notes(ctx), :before, before))
      ctx
    end

    defp notes(ctx), do: Map.take(ctx.assigns, [:nothing, :left, :ended])

    defp note(ctx, notes) do
      next = assign(ctx, notes)
      if notes(next) != notes(ctx), do: broadcast_event(next, "notes", notes(next))
      next
    end

    defp show(ctx, %{type: type}, _params) when type != :epoch, do: ctx

    defp show(ctx, meta, params) do
      %{client: %{topology: topology}, map: map} = ctx.assigns
      params = Tycho.Landscape.data(params)

      case Graph.nothing(%{map: map}, params) do
        nil ->
          layers = Graph.layers(params, Enum.map(topology.layers, & &1.name))
          max = layers |> numbers() |> Tycho.History.budget(4_000_000, 3)
          snap = %{epoch: meta[:epoch], layers: layers, max: max}
          broadcast_event(ctx, "snapshot", snap)
          ctx = update(ctx, :history, &Tycho.History.push(&1, snap, max))
          note(ctx, nothing: nil)

        why ->
          note(ctx, nothing: why)
      end
    end

    defp numbers(layers),
      do: Enum.sum(for l <- layers, do: length(List.flatten(l.kernel)) + length(l.bias || []))
  end
end
