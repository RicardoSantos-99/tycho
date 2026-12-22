if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Boundary do
    @moduledoc """
    Decision boundary of a linear classifier in 2D (a perceptron), redrawn every epoch.
    `Tycho.Kino.Decision` draws any network's decision map.

        Tycho.Kino.Boundary.new(x, y)

      * `x`: a `{n, 2}` tensor; `y`: labels of two classes, 0/1 or -1/1 (`{n}` or `{n, 1}`),
        or one-hot (`{n, 2}`).

    The boundary is the line `w1*x1 + w2*x2 + b = 0`, where the sigmoid equals 0.5. When
    there is no line to draw (a network of more layers, weights at zero or at NaN, a line
    that passes outside the chart), it says why under the chart.

    It follows one training at a time, and says which one it leaves out. Of many rows, it
    draws 5000, evenly spaced.

    Options:
      * `:layer`: name of the dense layer (default: the one the model has);
      * `:run`: only listen to the training attached with this same `run:`;
      * `:id`: listener id (default `:tycho_boundary`).
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "boundary.js"

    alias Tycho.Kino.Follow

    @who "Tycho.Kino.Boundary"
    @shown 5_000

    @doc "Creates the widget and registers its listener."

    def new(x, y, opts \\ []) do
      Tycho.Args.options!(opts, ~w(layer run id)a, "Tycho.Kino.Boundary.new/3")
      x = Tycho.Args.tensor!(x, "x")
      y = Tycho.Args.tensor!(y, "y")
      Tycho.Args.same_rows!(x, y)

      unless match?({_, 2}, Nx.shape(x)),
        do: raise(ArgumentError, "x must have shape {samples, 2}, got: #{inspect(Nx.shape(x))}")

      id = Keyword.get(opts, :id, :tycho_boundary)
      rows = Nx.axis_size(x, 0)
      {[x, y], lost} = Tycho.Args.whole_rows!(x, y)
      {[x, y], shown} = Tycho.Args.sample([x, y], @shown)

      points = Enum.zip_with(Nx.to_list(x), labels!(y), fn [a, b], c -> [a, b, c] end)

      about =
        [
          if(rows - lost > length(shown),
            do: "#{length(shown)} of the #{rows} rows are drawn, evenly spaced."
          ),
          if(lost > 0,
            do: "Left out for a NaN or an infinite among the inputs: #{lost} of the #{rows} rows."
          )
        ]
        |> Enum.reject(&is_nil/1)

      box = {extent(x[[.., 0]]), extent(x[[.., 1]])}
      layer = opts[:layer]

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          points: points,
          box: box,
          about: about
        })

      Tycho.listen(
        id,
        fn
          _measurements, %{type: type} = meta ->
            # The line is found where the weights are: they do not travel for it.
            line = if type == :epoch, do: line(Tycho.Landscape.data(meta[:params]), layer, box)
            meta = Map.take(meta, [:type, :run, :epoch, :step])
            Kino.JS.Live.cast(widget, {:event, meta, self(), line})

          _, _ ->
            :ok
        end,
        Tycho.Kino.Assets.listening(widget, opts)
      )

      widget
    end

    @impl true
    def init(opts, ctx) do
      {:ok, assign(ctx, Map.merge(opts, %{follow: Follow.new(), now: nothing(), left: nil}))}
    end

    # What is drawn at an epoch: the line, or why there is none.
    defp nothing, do: %{epoch: nil, line: [], why: nil}

    @impl true
    def handle_connect(ctx) do
      a = ctx.assigns
      {{min1, max1}, {min2, max2}} = a.box

      {:ok,
       %{
         points: a.points,
         box: [min1, max1, min2, max2],
         about: a.about,
         now: a.now,
         left: a.left
       }, ctx}
    end

    @impl true
    def handle_cast({:event, meta, pid, line}, ctx) do
      case Follow.event(ctx.assigns.follow, meta, pid) do
        {:leave, follow, nil} ->
          {:noreply, assign(ctx, follow: follow)}

        {:leave, follow, name} ->
          {:noreply,
           ctx |> assign(follow: follow) |> show(ctx.assigns.now, Follow.left_out(name, follow))}

        {:clear, follow} ->
          {:noreply, ctx |> assign(follow: follow) |> show(nothing(), nil) |> draw(meta, line)}

        {_, follow} ->
          {:noreply, ctx |> assign(follow: follow) |> draw(meta, line)}
      end
    end

    defp draw(ctx, _meta, nil), do: ctx

    defp draw(ctx, meta, line) do
      {ends, why} =
        case line do
          {:ok, ends} -> {ends, nil}
          {:none, why} -> {[], why}
        end

      epoch = if is_integer(meta[:epoch]), do: meta.epoch
      show(ctx, %{epoch: epoch, line: ends, why: why}, ctx.assigns.left)
    end

    defp show(ctx, now, left) do
      if {now, left} != {ctx.assigns.now, ctx.assigns.left},
        do: broadcast_event(ctx, "now", %{now: now, left: left})

      assign(ctx, now: now, left: left)
    end

    # 0/1 or one-hot, as everywhere, and the -1/1 of the classic perceptron.
    defp labels!(y) do
      signs = y |> Nx.abs() |> Nx.equal(1) |> Nx.all() |> Nx.to_number() == 1

      if signs and Nx.size(y) == Nx.axis_size(y, 0) do
        y |> Nx.to_flat_list() |> Enum.map(&round/1)
      else
        Tycho.Predict.check_columns!(y, 1, @who)
        labels = Tycho.Examples.labels!(y, @who)

        if Enum.max(labels) > 1,
          do:
            raise(
              ArgumentError,
              "#{@who}: a label is #{Enum.max(labels)}: a line separates two classes, 0 and 1. " <>
                "Tycho.Kino.Decision draws the map of several"
            )

        labels
      end
    end

    # A column of one value still needs some width.
    defp extent(t) do
      {mn, mx} = {Nx.to_number(Nx.reduce_min(t)), Nx.to_number(Nx.reduce_max(t))}
      margin = if mx > mn, do: (mx - mn) * 0.1, else: max(abs(mx) * 0.1, 1.0)
      {mn - margin, mx + margin}
    end

    # The two ends of the line inside the chart, or why there is none.
    defp line(nil, _layer, _box), do: {:none, Tycho.Kino.Graph.nothing(%{map: nil}, nil)}

    defp line(params, layer, box) do
      with {:ok, kernel, bias} <- pick_layer(params, layer),
           {:ok, weights} <- weights(kernel, bias) do
        segment(weights, box)
      end
    end

    defp pick_layer(params, name) do
      params = if is_map(params) and not is_struct(params), do: params, else: %{}

      layers =
        for {layer, %{"kernel" => %Nx.Tensor{} = k} = p} <- Enum.sort(params),
            do: {layer, k, p["bias"]}

      case if(name, do: Enum.filter(layers, &(elem(&1, 0) == name)), else: layers) do
        [{_, k, b}] ->
          {:ok, k, b}

        [] when layers == [] ->
          {:none,
           "The weights of this training have no dense layer, so there is no line to draw."}

        [] ->
          {:none,
           "The weights of this training have no dense layer #{name} (`layer:`): it has #{names(layers)}."}

        _ ->
          {:none,
           "This network has #{length(layers)} layers with weights (#{names(layers)}), so its " <>
             "boundary is not one line: `Tycho.Kino.Decision` draws it, and `layer:` picks one of them."}
      end
    end

    defp names(layers) do
      case Enum.split(Enum.map(layers, &elem(&1, 0)), 4) do
        {names, []} -> Enum.join(names, ", ")
        {names, more} -> Enum.join(names, ", ") <> " and #{length(more)} more"
      end
    end

    defp weights(%{shape: {2, 1}} = k, bias) do
      [w1, w2] = Nx.to_flat_list(k)
      [b | _] = if bias, do: Nx.to_flat_list(bias), else: [0.0]

      if Enum.all?([w1, w2, b], &is_number/1),
        do: {:ok, {w1, w2, b}},
        else: {:none, "The weights are NaN or infinite at this epoch: did the training diverge?"}
    end

    defp weights(%{shape: shape}, _bias) do
      {:none,
       "A line needs a layer of 2 inputs and 1 output, and this one has weights of " <>
         "#{shape |> Tuple.to_list() |> Enum.join("×")}: `Tycho.Kino.Decision` draws the map of any network."}
    end

    defp segment({w1, w2, _b}, _box) when w1 == 0 and w2 == 0,
      do:
        {:none,
         "Both weights are 0 at this epoch: every point gets the same answer, so there is no line."}

    # Cut at the edges of the chart, from the axis the line crosses the most: a line that is
    # nearly vertical would otherwise end very far from it.
    defp segment({w1, w2, b}, {{min1, max1}, {min2, max2}}) do
      ends =
        if abs(w2) * (max2 - min2) >= abs(w1) * (max1 - min1),
          do: cut({w1, w2, b}, {min1, max1}, {min2, max2}),
          else: for({c, a} <- cut({w2, w1, b}, {min2, max2}, {min1, max1}), do: {a, c})

      case ends do
        [{a1, a2}, {b1, b2}] ->
          {:ok, [[a1, a2], [b1, b2]]}

        [] ->
          {:none,
           "The line passes outside the chart at this epoch: every point is on the same side of it."}
      end
    end

    # The part of `w*u + v*z + b = 0` with `u` and `z` in their ranges, as `[{u, z}, {u, z}]`.
    defp cut({w, v, b}, {u0, u1}, {z0, z1}) do
      {p, q} = {-(w * u0 + b) / v, -(w * u1 + b) / v}

      cond do
        max(p, q) < z0 or min(p, q) > z1 ->
          []

        p == q ->
          [{u0, p}, {u1, q}]

        true ->
          # How far along the line it is at `z`, from 0 at `u0` to 1 at `u1`.
          at = fn z -> ((z - p) / (q - p)) |> max(0.0) |> min(1.0) end
          for t <- Enum.sort([at.(z0), at.(z1)]), do: {u0 + t * (u1 - u0), p + t * (q - p)}
      end
    rescue
      # Too far from the chart for a float.
      ArithmeticError -> []
    end
  end
end
