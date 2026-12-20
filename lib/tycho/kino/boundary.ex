if Code.ensure_loaded?(Kino.VegaLite) do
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

    alias Tycho.Kino.Follow
    alias VegaLite, as: Vl

    @who "Tycho.Kino.Boundary"
    @side 400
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

      points =
        Enum.zip_with(Nx.to_list(x), labels!(y), fn [a, b], c ->
          %{x1: a, x2: b, class: to_string(c)}
        end)

      box = {extent(x[[.., 0]]), extent(x[[.., 1]])}
      chart = box |> chart() |> Kino.VegaLite.new()
      # Why there is no line, and the like: under the chart.
      frame = Kino.Frame.new(placeholder: false)
      Kino.VegaLite.push_many(chart, points, dataset: "points")

      about = [
        if(rows - lost > length(shown),
          do: "#{length(shown)} of the #{rows} rows are drawn, evenly spaced."
        ),
        if(lost > 0,
          do: "Left out for a NaN or an infinite among the inputs: #{lost} of the #{rows} rows."
        )
      ]

      w = %{chart: chart, frame: frame, box: box, layer: opts[:layer]}
      notes = %{about: about, nothing: nil, left: nil, replaced: nil}
      say(frame, notes)

      # Events come from the trainings' own processes, several at once: they go through it
      # one at a time.
      {:ok, state} =
        Kino.start_child({Agent, fn -> %{follow: Follow.new(), notes: notes} end})

      Tycho.listen(
        id,
        fn _measurements, meta ->
          # The training's process: inside the update, self() is the agent.
          pid = self()
          Agent.update(state, &event(&1, meta, pid, w))
        end,
        Keyword.take(opts, [:run]) ++
          [
            replaced: fn -> replaced(state, w) end
          ]
      )

      Kino.Layout.grid([chart, frame])
    end

    defp replaced(state, w) do
      Agent.update(state, &note(&1, w, replaced: "**" <> Tycho.Kino.Assets.replaced() <> "**"))
    catch
      # That of a cell evaluated again is gone.
      :exit, _ -> :ok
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

    defp chart({{min1, max1}, {min2, max2}}) do
      scale_x = [domain: [min1, max1], nice: false]
      scale_y = [domain: [min2, max2], nice: false]

      Vl.new(width: @side, height: @side, title: [text: "Decision boundary", anchor: :start])
      |> Vl.layers([
        Vl.new()
        |> Vl.data(name: "points")
        |> Vl.mark(:circle, opacity: 0.7)
        |> Vl.encode_field(:x, "x1", type: :quantitative, scale: scale_x)
        |> Vl.encode_field(:y, "x2", type: :quantitative, scale: scale_y)
        |> Vl.encode_field(:color, "class", type: :nominal),
        Vl.new()
        |> Vl.data(name: "boundary")
        |> Vl.mark(:line, color: "black", stroke_width: 2, clip: true)
        |> Vl.encode_field(:x, "x1", type: :quantitative, scale: scale_x)
        |> Vl.encode_field(:y, "x2", type: :quantitative, scale: scale_y)
        |> Vl.encode_field(:order, "order", type: :quantitative),
        # The epoch of the line, at the right of the title.
        Vl.new()
        |> Vl.data(name: "epoch")
        |> Vl.mark(:text, align: :right, baseline: :bottom, x: @side, y: -8, color: "#666666")
        |> Vl.encode_field(:text, "text")
      ])
    end

    # A column of one value still needs some width.
    defp extent(t) do
      {mn, mx} = {Nx.to_number(Nx.reduce_min(t)), Nx.to_number(Nx.reduce_max(t))}
      margin = if mx > mn, do: (mx - mn) * 0.1, else: max(abs(mx) * 0.1, 1.0)
      {mn - margin, mx + margin}
    end

    defp event(s, meta, pid, w) do
      case Follow.event(s.follow, meta, pid) do
        {:leave, follow, nil} ->
          %{s | follow: follow}

        {:leave, follow, name} ->
          note(%{s | follow: follow}, w, left: Follow.left_out(name, follow))

        {:clear, follow} ->
          for dataset <- ["boundary", "epoch"], do: clear(w.chart, dataset)
          %{s | follow: follow} |> note(w, nothing: nil, left: nil) |> draw(meta, w)

        {_, follow} ->
          draw(%{s | follow: follow}, meta, w)
      end
    end

    defp draw(s, %{type: :epoch} = meta, w) do
      # The first epoch is 1.
      if is_integer(meta[:epoch]),
        do:
          Kino.VegaLite.push(w.chart, %{text: "epoch #{meta.epoch + 1}"},
            dataset: "epoch",
            window: 1
          )

      case line(Tycho.Landscape.data(meta[:params]), w.layer, w.box) do
        {:ok, segment} ->
          Kino.VegaLite.push_many(w.chart, segment, dataset: "boundary", window: 2)
          note(s, w, nothing: nil)

        {:none, why} ->
          clear(w.chart, "boundary")
          note(s, w, nothing: why)
      end
    end

    defp draw(s, _meta, _w), do: s

    defp note(s, w, new) do
      notes = Map.merge(s.notes, Map.new(new))
      if notes != s.notes, do: say(w.frame, notes)
      %{s | notes: notes}
    end

    defp say(frame, notes) do
      case Enum.reject(notes.about ++ [notes.nothing, notes.left, notes.replaced], &is_nil/1) do
        [] -> Kino.Frame.clear(frame)
        texts -> Kino.Frame.render(frame, Kino.Markdown.new(Enum.join(texts, "\n\n")))
      end
    end

    defp clear(chart, dataset), do: Kino.VegaLite.clear(chart, dataset: dataset)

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
          {:ok, [%{x1: a1, x2: a2, order: 0}, %{x1: b1, x2: b2, order: 1}]}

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
