if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.GradientFlow do
    @moduledoc """
    The gradient of every layer, epoch by epoch, as a heatmap: one row per layer (input
    side at the top), one column per epoch, the color the size of the gradient on a log
    scale.

        Tycho.Kino.GradientFlow.new(model)

        model
        |> Axon.Loop.trainer(...)
        |> Tycho.Axon.attach(model: model, loss: :categorical_cross_entropy, gradients: {x_sample, y_sample})
        |> Axon.Loop.run(...)

    The color goes from pale (small) to dark blue (large), over a factor of 10,000 at the
    least: rows of about the same color are layers that get about as much. Vanishing
    gradients show as rows that fade toward the input: the first layers get almost nothing
    and stop learning. Exploding ones as rows that get darker epoch after epoch, then turn
    into crossed cells when the values stop being finite. A gray cell is a gradient of
    exactly zero, as in a network of dead ReLUs. Under the map, a line names the layers whose
    gradient vanishes in the last epoch, by the rule of `Tycho.Health`: practically zero, or
    over 10,000 times below the layer that gets the most. Health raises the alert; this shows
    where and since when.

    Two measures:
      * **gradient**: `‖∂loss/∂W‖` of each layer's kernel, on the fixed sample the
        `gradients:` option of `Tycho.Axon.attach/2` gives, or what that of `Tycho.Loop.new/3`
        returns (without it, this view stays empty);
      * **update**: `‖W_now − W_before‖ / ‖W_now‖`, how much each layer's weights changed
        in the epoch, relative to their size: what the optimizer did with the gradients
        (divided by the epochs in between when the widget skipped some to keep up).
        Available whenever the training sends its weights. A layer far below the others has
        stopped learning; one far above is being thrown around.

    A training in Python (`model=` in `run.start`, or the callbacks for Lightning and the
    Hugging Face Trainer) measures both where it runs: the gradient is that of its own
    batches, as the optimizer took it, the root mean square over the steps measured in the
    epoch.

    Layers with a kernel have a row (dense, convolution, recurrent, embedding);
    normalization layers have none. Those frozen on purpose say so. Beyond 16 layers the rows
    are blocks of layers (`Tycho.Blocks`), their norms combined. The epochs count from 1.

    Options:
      * `:group`: `:auto` (default), `false` (one row per layer) or a function from a
        layer name to its group;
      * `:run`: only follow this run;
      * `:id`: listener id (default `:tycho_gradient_flow`).

    It follows one training at a time, as `Tycho.Kino.Curves` does: one that starts while
    another trains is left out, and a line under the map says so (`run:` picks which).

    `model` (an Axon model, with branches or not, or a `Tycho.Topology`) only gives the
    order of the layers. Without it they are sorted by name, the top row need not be the
    input side, and a line under the map says so.
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "gradient_flow.js"

    alias Tycho.{Blocks, Linalg, Topology}
    alias Tycho.Kino.Follow

    @max_epochs 2000

    def new(model_or_opts \\ [], opts \\ [])

    def new(opts, []) when is_list(opts), do: new(nil, opts)

    def new(model, opts) do
      Tycho.Args.options!(opts, ~w(group run id)a, "Tycho.Kino.GradientFlow.new/2")
      id = Keyword.get(opts, :id, :tycho_gradient_flow)
      group = Blocks.group!(Keyword.get(opts, :group, :auto))
      widget = Kino.JS.Live.new(__MODULE__, %{order: Topology.order(model), group: group})
      relay = Tycho.Kino.Relay.start(widget)

      Tycho.listen(
        id,
        fn
          _measurements, %{type: type} = meta when type in [:start, :epoch] ->
            weights =
              case meta do
                %{layers: [_ | _] = layers} -> {:measured, layers}
                _ -> {Map.get(meta, :params), Map.get(meta, :gradients)}
              end

            # A key per run: those of one do not take the place of another's.
            key = if type == :epoch, do: {:epoch, Map.get(meta, :run), self()}
            Tycho.Kino.Relay.cast(relay, {:event, brief(meta), self(), weights}, key)

          _measurements, %{type: :done} = meta ->
            Tycho.Kino.Relay.cast(relay, {:event, brief(meta), self(), nil})

          _, _ ->
            :ok
        end,
        Tycho.Kino.Assets.listening(widget, opts)
      )

      widget
    end

    defp brief(meta), do: Map.take(meta, [:type, :run, :epoch, :frozen, :language])

    @impl true
    def init(opts, ctx) do
      {:ok,
       assign(ctx,
         order: opts.order,
         group: opts.group,
         follow: Follow.new(),
         rows: nil,
         columns: [],
         previous: nil,
         previous_epoch: nil,
         measured: false,
         frozen: [],
         nothing: nil,
         error: nil,
         left: nil,
         ended: nil
       )}
    end

    @impl true
    def handle_connect(ctx), do: {:ok, view(ctx), ctx}

    @impl true
    def handle_cast({:event, meta, pid, weights}, ctx) do
      case Follow.event(ctx.assigns.follow, meta, pid) do
        {:leave, follow, nil} ->
          {:noreply, assign(ctx, follow: follow)}

        {:leave, follow, name} ->
          left = Follow.left_out(name, follow)
          broadcast_event(ctx, "left", left)
          {:noreply, assign(ctx, follow: follow, left: left)}

        {:clear, follow} ->
          ctx
          |> assign(follow: follow, left: nil, rows: nil, measured: false)
          |> reset([])
          |> show(meta, weights)

        # The same one, from an epoch: what it had until there stays.
        {:goes_on, follow} ->
          kept = Enum.filter(ctx.assigns.columns, &(&1.epoch < meta.epoch))
          ctx |> assign(follow: follow) |> reset(kept) |> show(meta, weights)

        {:keep, follow} ->
          ctx
          |> assign(follow: follow)
          |> Follow.ended(meta, ctx.assigns.columns == [])
          |> show(meta, weights)
      end
    end

    defp reset(ctx, columns) do
      ctx =
        assign(ctx,
          columns: columns,
          previous: nil,
          previous_epoch: nil,
          nothing: nil,
          error: nil,
          ended: nil
        )

      broadcast_event(ctx, "reset", view(ctx))
      ctx
    end

    defp show(ctx, _meta, nil), do: {:noreply, ctx}

    defp show(ctx, meta, weights) do
      draw(ctx, meta, weights)
    rescue
      e ->
        message = e |> Exception.message() |> String.split("\n") |> hd()

        ctx =
          assign(ctx, error: "Epoch #{(meta[:epoch] || 0) + 1} could not be drawn: #{message}")

        broadcast_event(ctx, "error", ctx.assigns.error)
        {:noreply, ctx}
    end

    # Norms and ratios of the layers, in their order: no weights came.
    defp draw(ctx, meta, {:measured, layers}) do
      a = ctx.assigns
      rows = a.rows || Blocks.group(Enum.map(layers, & &1.name), a.group)
      by_name = Map.new(layers, &{&1.name, &1})
      frozen = frozen(meta)
      grads = for %{name: name, gradient: g} when g != nil <- layers, do: {name, g}
      low = vanishing(Enum.reject(grads, fn {name, _} -> name in frozen end))

      of = fn members, key ->
        for m <- members, layer = by_name[m], layer[key] != nil, do: value(layer[key])
      end

      column = %{
        epoch: meta[:epoch],
        gradient: Enum.map(rows, fn {_, members} -> sum_squares(of.(members, :gradient)) end),
        vanishing: Enum.map(rows, fn {_, members} -> Enum.count(members, &(&1 in low)) end),
        update: Enum.map(rows, fn {_, members} -> measured_update(members, by_name) end)
      }

      column(assign(ctx, measured: true), column, rows, frozen)
    end

    # The weights it starts with: what those of its first epoch are compared with.
    defp draw(ctx, %{type: :start}, {params, _}),
      do: {:noreply, assign(ctx, previous: params && kernels(ctx, params))}

    defp draw(ctx, meta, {params, gradients}) do
      current = params && kernels(ctx, params)
      grads = gradients && kernels(ctx, gradients)

      case Enum.map(if(current in [nil, []], do: grads || [], else: current), &elem(&1, 0)) do
        [] -> nothing(ctx, meta, params, gradients)
        names -> column(ctx, meta, names, current, grads)
      end
    end

    defp nothing(ctx, meta, params, gradients) do
      text =
        cond do
          params || gradients ->
            "No layer in this training's weights has a kernel (a map of layers, each with " <>
              "its \"kernel\", as Axon keeps them), so there is no row to draw."

          meta[:language] == "python" ->
            "This training does not measure its layers, so there is nothing to draw: give " <>
              "model=model to run.start."

          true ->
            "This training sends no weights and no gradients, so there is nothing to draw: " <>
              "see params: and gradients: of Tycho.Axon.attach/2 or Tycho.Loop.new/3."
        end

      if ctx.assigns.nothing != text, do: broadcast_event(ctx, "nothing", text)
      {:noreply, assign(ctx, nothing: text)}
    end

    defp column(ctx, meta, names, current, grads) do
      epoch = meta[:epoch]
      a = ctx.assigns
      rows = a.rows || Blocks.group(names, a.group)
      previous = a.previous && Map.new(a.previous)
      gap = Tycho.Kino.Relay.gap(epoch, a.previous_epoch)
      current_map = current && Map.new(current)
      grads_map = grads && Map.new(grads)
      frozen = frozen(meta)

      column = %{
        epoch: epoch,
        gradient:
          grads_map && Enum.map(rows, fn {_, members} -> combined(members, grads_map) end),
        # How many layers of each row have a vanishing gradient.
        vanishing: grads_map && vanishing(rows, grads_map, frozen),
        update:
          previous && current_map &&
            Enum.map(rows, fn {_, members} ->
              update_ratio(members, current_map, previous, gap)
            end)
      }

      ctx =
        assign(ctx,
          previous: current || a.previous,
          previous_epoch: if(current, do: epoch, else: a.previous_epoch)
        )

      column(ctx, column, rows, frozen)
    end

    defp column(ctx, column, rows, frozen) do
      a = ctx.assigns
      columns = Tycho.History.push(a.columns, column, @max_epochs)

      # The first epoch, or the history was thinned: the client starts over.
      first = a.rows == nil or frozen != a.frozen or length(columns) <= length(a.columns)

      ctx =
        assign(ctx,
          rows: rows,
          columns: columns,
          frozen: frozen,
          error: nil
        )

      if first,
        do: broadcast_event(ctx, "reset", view(ctx)),
        else: broadcast_event(ctx, "column", column)

      {:noreply, ctx}
    end

    defp frozen(meta),
      do: meta |> Map.get(:frozen, []) |> List.wrap() |> Enum.map(&to_string/1)

    defp value(v) when is_number(v), do: v
    defp value(_), do: "nan"

    # Of a group, from the ratio of each member: √(Σ ‖ΔW‖² / Σ ‖W‖²).
    defp measured_update(members, by_name) do
      layers = for m <- members, l = by_name[m], l.update != nil, do: l
      pairs = Enum.map(layers, &{value(&1.update), value(&1.weight)})

      cond do
        pairs == [] ->
          nil

        Enum.any?(pairs, fn {u, w} -> u == "nan" or w == "nan" end) ->
          "nan"

        true ->
          size = sum_squares(Enum.map(pairs, &elem(&1, 1)))
          if size > 0, do: sum_squares(Enum.map(pairs, fn {u, w} -> u * w end)) / size
      end
    end

    defp kernels(ctx, params) do
      params
      |> Tycho.Landscape.data()
      |> Topology.kernel_layers(ctx.assigns.order)
      |> Enum.map(fn {name, p} -> {name, p["kernel"]} end)
    end

    defp vanishing(rows, tensors, frozen) do
      low = vanishing(for {name, t} <- tensors, name not in frozen, do: {name, t})
      Enum.map(rows, fn {_, members} -> Enum.count(members, &(&1 in low)) end)
    end

    @doc false
    # Of `[{name, gradient}]`, the names of the layers whose gradient vanishes. Next to one
    # that is not a number, a zero says nothing of the layer.
    def vanishing(gradients) do
      norms =
        for {name, g} <- gradients,
            do: {name, if(is_struct(g, Nx.Tensor), do: Linalg.norm(g), else: g)}

      if Enum.all?(norms, fn {_, n} -> is_number(n) end),
        do: Tycho.Health.vanishing(norms),
        else: []
    end

    # The norm of a group: √(Σ ‖member‖²); "nan" when a value is not finite.
    defp combined(members, tensors) do
      members
      |> Enum.filter(&tensors[&1])
      |> Enum.map(&Linalg.norm(tensors[&1]))
      |> sum_squares()
    end

    defp update_ratio(members, current, previous, gap) do
      changes =
        for m <- members,
            previous[m] && current[m] && Nx.shape(previous[m]) == Nx.shape(current[m]),
            do: Linalg.distance(current[m], previous[m])

      size = combined(members, current)
      change = sum_squares(changes)

      cond do
        changes == [] -> nil
        change == "nan" or size == "nan" -> "nan"
        size > 0 -> change / size / gap
        true -> nil
      end
    end

    defp sum_squares([]), do: nil

    defp sum_squares(values) do
      if Enum.all?(values, &is_number/1),
        do: values |> Enum.map(&(&1 * &1)) |> Enum.sum() |> :math.sqrt(),
        else: "nan"
    end

    defp view(ctx) do
      a = ctx.assigns

      %{
        rows:
          Enum.map(a.rows || [], fn {label, members} ->
            %{
              name: label,
              members: length(members),
              frozen: Enum.all?(members, &(&1 in a.frozen))
            }
          end),
        columns: Enum.reverse(a.columns),
        # Nobody knows the order of the layers: the top row need not be the input side.
        by_name: a.order == nil and not a.measured,
        # The gradients are those of the training's own batches.
        measured: a.measured,
        nothing: a.nothing,
        error: a.error,
        left: a.left,
        ended: a.ended
      }
    end
  end
end
