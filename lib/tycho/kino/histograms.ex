if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Histograms do
    @moduledoc """
    Per-layer distributions, every epoch, TensorBoard style.

        Tycho.Kino.Histograms.new(model, inputs: x)

    For each layer with a kernel (dense, convolution...):

      * **weights**: histogram of the epoch shown, with the dashed outline of the first
        epoch to compare; mean, standard deviation and the update/weight ratio
        (`‖W_now − W_previous‖ / ‖W_now‖`, per epoch: divided by the epochs in between
        when the widget skipped some to keep up), which shows how much the layer still
        changes;
      * **weights over time**: percentile bands (0 to 100, 7 to 93, 16 to 84, 31 to 69 and the
        median) epoch by epoch;
      * **gradients** (if training emits them; see `Tycho.Axon.attach/2`, option
        `:gradients`): histogram and norm, with a warning when they vanish (as `Tycho.Health`
        counts it: practically zero, or over 10,000 times below the layer that gets the most);
      * **activations** (with `:inputs`): histogram of what the layer gives on those inputs,
        after the activation that follows it (or its normalization), with the count of **dead** units (a ReLU that
        is zero on all of them) and **saturated** ones (tanh or sigmoid stuck at the extremes
        in 95% of what they give), and on how many rows. The units of a convolution are its
        channels: one is dead when it is zero all over every image.

    The statistics are computed on the server with Nx, outside the training process; the
    browser only gets a fixed-size summary per layer (percentiles and a sample of up to
    #{1024} values, spread over all the units), so the widget works the same for 10 weights
    or 10 million. The epochs count from 1.

    Options:
      * `:inputs`: what to compute the activations on, a tensor with a row per example or,
        of a model with several inputs, the map Axon takes, `%{"user" => users, "film" =>
        films}`. A line under the panels says so when there are none to show: with layers
        summarized together, or weights of another model;
      * `:samples`: how many rows of it, evenly spaced (default 500; `:all` for all). A
        unit is counted as dead when it is zero on all of those: one that only answers
        to a few rows is dead on 500 of them and alive on 20,000, so the count says how
        many it looked at;
      * `:group`: `:auto` (default): beyond 16 layers, one panel per block of layers,
        their kernels summarized together (see `Tycho.Blocks`); `false` for one panel
        per layer, or a function from a layer name to its group;
      * `:run`: only listen to the training attached with this same `run:`;
      * `:id`: listener id (default `:tycho_histograms`).

    It follows one training at a time, as `Tycho.Kino.Curves` does: one that starts while
    another trains is left out, and a line under the panels says so (`run:` picks which).

    A training in Python sends how the weights and the gradients of each layer are distributed
    (`run.start(model=model)`, with `Tycho.Python`), and not the weights: they show here with
    `new(run: "name")`. The gradients are then those of the first step of each epoch.

    Without a model (`new(opts)`), it shows only weights and gradients, layers in name order;
    with one, whatever its shape, from the input side to the output.
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "histograms.js"

    alias Tycho.Inputs
    alias Tycho.Kino.Follow

    @max_history 300
    @samples 500
    @sample 1024
    @max_sorted 100_000
    @percentiles [0, 7, 16, 31, 50, 69, 84, 93, 100]

    def new(model_or_opts \\ [], opts \\ [])

    def new(opts, []) when is_list(opts), do: new(nil, opts)

    def new(model, opts) do
      Tycho.Args.options!(opts, ~w(inputs samples group run id)a, "Tycho.Kino.Histograms.new/2")
      id = Keyword.get(opts, :id, :tycho_histograms)
      group = Tycho.Blocks.group!(Keyword.get(opts, :group, :auto))
      topology = topology!(model)

      if opts[:inputs] && model == nil,
        do:
          raise(
            ArgumentError,
            "inputs: is what the activations are computed on, and takes the model too: " <>
              "Histograms.new(model, inputs: x)"
          )

      if opts[:samples] && !opts[:inputs],
        do: raise(ArgumentError, "samples: is how many rows of inputs: to use: give inputs: too")

      x = opts[:inputs] && inputs!(opts[:inputs], model, topology)
      samples = x && x |> Inputs.sample([], rows!(opts[:samples], x)) |> elem(0)
      {layers, measure} = if samples, do: measured!(model, topology, samples), else: {[], nil}

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          layers: if(samples, do: layers, else: (topology || %{layers: []}).layers),
          samples: samples,
          measure: measure,
          group: group,
          order: Tycho.Topology.order(model),
          # Why there are none, when that is known from the start.
          none: if(samples && !measure, do: none(model)),
          asked: samples != nil,
          n_samples: if(samples, do: Inputs.rows(samples), else: 0),
          n_inputs: if(samples, do: Inputs.rows(x), else: 0)
        })

      relay = Tycho.Kino.Relay.start(widget)

      Tycho.listen(
        id,
        fn
          _measurements, %{type: :epoch, params: params} = meta ->
            weights(relay, meta, {params, Map.get(meta, :gradients)})

          # Measured where it trains, in Python.
          _measurements, %{type: :epoch, layers: [%{weights: _} | _] = layers} = meta ->
            weights(relay, meta, {:measured, layers})

          # (An epoch without weights too: at the end, it is said that there were none.)
          _measurements, %{type: type} = meta when type in [:start, :epoch, :done] ->
            Tycho.Kino.Relay.cast(relay, {:event, brief(meta), self(), nil})

          _, _ ->
            :ok
        end,
        Tycho.Kino.Assets.listening(widget, opts)
      )

      widget
    end

    # A key per run: the weights of one do not take the place of another's.
    defp weights(relay, meta, weights) do
      key = {:epoch, Map.get(meta, :run), self()}
      Tycho.Kino.Relay.cast(relay, {:event, brief(meta), self(), weights}, key)
    end

    defp brief(meta), do: Map.take(meta, [:type, :run, :epoch, :frozen])

    defp inputs!(x, model, topology) do
      x = Inputs.inputs!(x, if(is_struct(model), do: model, else: topology || model), "inputs:")

      cond do
        topology == nil ->
          Tycho.Predict.check_input!(model, x)

        columns(x) != topology.input.units ->
          raise ArgumentError,
                "inputs: must have #{topology.input.units} columns, got: #{inspect(Nx.shape(x))}"

        true ->
          :ok
      end

      x
    end

    # The layers whose activations are measured, and `fn params, x -> one summary each end`.
    defp measured!(_model, %{layers: layers} = topology, _x),
      do: {layers, &Tycho.Activations.summarize(topology, &1, &2)}

    defp measured!(model, nil, x) when is_struct(model), do: Tycho.Activations.graph(model, x)
    defp measured!(_recorded, nil, _x), do: {[], nil}

    defp none(model) when is_struct(model), do: "no layer with a kernel gives a tensor"

    defp none(_recorded),
      do: "a recording has the map of this model, and they take the Axon model itself"

    # A model that is not a chain of dense layers has none. What is no model is a mistake.
    defp topology!(nil), do: nil
    defp topology!(%{topology: topology}), do: topology

    defp topology!(model) do
      case Tycho.Topology.try_from(model) do
        {:ok, topology} ->
          topology

        :error ->
          if is_struct(model, Axon), do: nil, else: Tycho.Topology.from(model)
      end
    end

    # More than two axes are flattened, as the network does.
    defp columns(x),
      do: if(Nx.rank(x) >= 2, do: div(Nx.size(x), max(1, Nx.axis_size(x, 0))))

    defp rows!(nil, _x), do: @samples
    defp rows!(:all, x), do: Inputs.rows(x)
    defp rows!(n, _x) when is_integer(n) and n > 0, do: n

    defp rows!(other, _x),
      do:
        raise(
          ArgumentError,
          "samples: must be a number of rows of :inputs, or :all, got: #{inspect(other)}"
        )

    ## Summaries

    @doc false
    def summarize(%Nx.Tensor{} = t, previous \\ nil) do
      values = Tycho.Linalg.floats(t)
      flat = Nx.flatten(t)
      stats = if values, do: list_stats(values), else: nx_stats(Nx.as_type(flat, :f64))

      change =
        case previous do
          %Nx.Tensor{} = p when p.shape == t.shape ->
            d = Tycho.Linalg.distance(t, p)
            if is_number(d) and is_number(stats.norm), do: d / max(stats.norm, 1.0e-12)

          _ ->
            nil
        end

      Map.merge(stats, %{change: change, sample: sample(flat)})
    end

    # Percentiles from at most 100,000 values spread over all (the ends are the exact
    # minimum and maximum): sorting a large model's weights would take longer than the
    # epoch, and the bands drawn do not need more.
    defp nx_stats(flat) do
      sorted = flat |> Tycho.Activations.spread(@max_sorted) |> Nx.sort()
      m = Nx.size(sorted)

      %{
        n: Nx.size(flat),
        mean: flat |> Nx.mean() |> Nx.to_number(),
        sd: flat |> Nx.standard_deviation() |> Nx.to_number(),
        absmax: flat |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number(),
        norm: flat |> Nx.pow(2) |> Nx.sum() |> Nx.sqrt() |> Nx.to_number(),
        pct:
          sorted
          |> Nx.take(Nx.tensor(positions(m)))
          |> Nx.to_list()
          |> ends(Nx.to_number(Nx.reduce_min(flat)), Nx.to_number(Nx.reduce_max(flat)))
      }
    end

    # The same on Nx.BinaryBackend, with the values as a list: Nx.sort there is about
    # twenty times slower than Enum.sort.
    defp list_stats(values) do
      [first | _] = values

      {n, sum, squares, lo, hi} =
        Enum.reduce(values, {0, 0.0, 0.0, first, first}, fn x, {n, s, q, lo, hi} ->
          {n + 1, s + x, q + x * x, min(lo, x), max(hi, x)}
        end)

      mean = sum / n
      variance = Enum.reduce(values, 0.0, fn x, acc -> acc + (x - mean) * (x - mean) end) / n
      sorted = values |> spread(n) |> Enum.sort() |> List.to_tuple()

      %{
        n: n,
        mean: mean,
        sd: :math.sqrt(variance),
        absmax: max(abs(lo), abs(hi)),
        norm: :math.sqrt(squares),
        pct: positions(tuple_size(sorted)) |> Enum.map(&elem(sorted, &1)) |> ends(lo, hi)
      }
    end

    defp spread(values, n) when n <= @max_sorted, do: values

    defp spread(values, n) do
      values = List.to_tuple(values)
      for i <- Tycho.Activations.positions(n, @max_sorted), do: elem(values, i)
    end

    defp ends([_ | rest], lo, hi), do: [lo | List.replace_at(rest, -1, hi)]

    defp positions(m), do: Enum.map(@percentiles, &round(&1 / 100 * (m - 1)))

    defp sample(flat), do: Tycho.Activations.sample(flat, @sample)

    @doc false
    def snapshot(epoch, params, gradients, assigns) do
      order = Map.get(assigns, :order)
      activation = Map.new(assigns.layers, &{&1.name, &1.activation})
      prev = assigns.previous
      gap = Tycho.Kino.Relay.gap(epoch, Map.get(assigns, :previous_epoch))
      grads = if gradients, do: Map.new(Tycho.Topology.kernel_layers(gradients)), else: %{}

      kernels =
        Map.new(Tycho.Topology.kernel_layers(params, order), fn {n, p} -> {n, p["kernel"]} end)

      names = params |> Tycho.Topology.kernel_layers(order) |> Enum.map(&elem(&1, 0))
      frozen = assigns |> Map.get(:frozen) |> List.wrap() |> Enum.map(&to_string/1)

      vanishing =
        Tycho.Kino.GradientFlow.vanishing(
          for {name, %{"kernel" => t}} <- grads, name not in frozen, do: {name, t}
        )

      groups = Tycho.Blocks.group(names, Map.get(assigns, :group, :auto))

      {acts, failed} =
        if assigns.measure && length(groups) == length(names),
          do: activations(params, assigns),
          else: {%{}, nil}

      # One panel per group: a block's kernels are summarized together.
      {layers, current} =
        Enum.map_reduce(groups, %{}, fn {label, members}, current ->
          weights = joined(members, kernels)
          grad_members = Enum.map(members, &(grads[&1] && grads[&1]["kernel"]))

          gradients =
            if Enum.all?(grad_members), do: grad_members |> Enum.map(&Nx.flatten/1) |> concat()

          single = if match?([_], members), do: hd(members)

          layer = %{
            name: label,
            members: length(members),
            activation: if(single, do: activation[single]),
            weights: weights |> summarize(prev[label]) |> per_epoch(gap),
            gradients: gradients && summarize(gradients),
            vanishing: Enum.any?(members, &(&1 in vanishing)),
            activations: if(single, do: acts[single])
          }

          {layer, Map.put(current, label, weights)}
        end)

      {%{epoch: epoch, layers: layers, failed: failed}, current}
    end

    ## Weights that stay where they are, in Python: how they are distributed comes measured

    @points 400

    @doc false
    def measured(epoch, layers, assigns) do
      names = Enum.map(layers, &to_string(&1.name))
      by_name = names |> Enum.zip(layers) |> Map.new()
      frozen = assigns |> Map.get(:frozen) |> List.wrap() |> Enum.map(&to_string/1)

      vanishing =
        Tycho.Kino.GradientFlow.vanishing(
          for name <- names,
              name not in frozen,
              g = by_name[name][:gradient],
              do: {name, g}
        )

      layers =
        for {label, members} <- Tycho.Blocks.group(names, Map.get(assigns, :group, :auto)) do
          of = Enum.map(members, &by_name[&1])

          %{
            name: label,
            members: length(members),
            activation: nil,
            weights: of |> spread_of(:weights, :weight) |> Map.put(:change, change(of)),
            gradients:
              if(Enum.all?(of, &(&1[:gradients] && &1[:gradient])),
                do: spread_of(of, :gradients, :gradient)
              ),
            vanishing: Enum.any?(members, &(&1 in vanishing)),
            activations: nil
          }
        end

      %{epoch: epoch, layers: layers, failed: nil}
    end

    # ‖ΔW‖ / ‖W‖ of the layers together, from that of each one.
    defp change(layers) do
      with true <- Enum.all?(layers, &(is_number(&1[:update]) and is_number(&1.weight))) do
        total = layers |> Enum.map(&(&1.weight * &1.weight)) |> Enum.sum()
        moved = layers |> Enum.map(&((&1.update * &1.weight) ** 2)) |> Enum.sum()
        :math.sqrt(moved / max(total, 1.0e-24))
      else
        _ -> nil
      end
    end

    defp spread_of(layers, key, norm) do
      parts = Enum.map(layers, & &1[key])
      n = parts |> Enum.map(& &1.n) |> Enum.sum()
      norms = Enum.map(layers, & &1[norm])

      if Enum.all?(parts, &is_binary(&1.percentiles)) and Enum.all?(norms, &is_number/1) do
        mean = weighted(parts, n, & &1.mean)
        square = weighted(parts, n, &(&1.sd * &1.sd + &1.mean * &1.mean))

        {low, high} =
          {parts |> Enum.map(& &1.low) |> Enum.min(), parts |> Enum.map(& &1.high) |> Enum.max()}

        sample = Enum.flat_map(parts, &points(&1, max(1, round(@points * &1.n / n))))

        %{
          n: n,
          mean: mean,
          sd: :math.sqrt(max(square - mean * mean, 0.0)),
          absmax: max(abs(low), abs(high)),
          norm: norms |> Enum.map(&(&1 * &1)) |> Enum.sum() |> :math.sqrt(),
          pct: percentiles(parts, sample) |> ends(low, high),
          sample: sample,
          measured: true
        }
      else
        %{
          n: n,
          mean: :nan,
          sd: :nan,
          absmax: :nan,
          norm: :nan,
          pct: Enum.map(@percentiles, fn _ -> :nan end),
          sample: [],
          measured: true
        }
      end
    end

    defp weighted(parts, n, value),
      do: (parts |> Enum.map(&(&1.n * value.(&1))) |> Enum.sum()) / n

    defp percentiles([one], _sample) do
      curve = curve(one)
      Enum.map(@percentiles, &elem(curve, &1))
    end

    defp percentiles(_parts, sample) do
      sorted = sample |> Enum.sort() |> List.to_tuple()
      tuple_size(sorted) |> positions() |> Enum.map(&elem(sorted, &1))
    end

    # `m` values distributed as those measured: read off the curve of the percentiles, evenly.
    defp points(part, m) do
      curve = curve(part)

      for i <- 0..(m - 1) do
        at = (i + 0.5) / m * 100
        before = trunc(at)
        a = elem(curve, before)
        round4(a + (elem(curve, before + 1) - a) * (at - before))
      end
    end

    defp round4(x) when x == 0, do: 0.0

    defp round4(x) do
      digits = 3 - floor(:math.log10(abs(x)))
      if digits in 0..15, do: Float.round(x, digits), else: x
    end

    # The 101 percentiles, sent as parts of the largest absolute value, in half precision.
    defp curve(%{percentiles: bytes, low: low, high: high}) do
      most = max(abs(low), abs(high))
      curve = for <<x::float-16-little <- bytes>>, do: x * most
      101 = length(curve)
      List.to_tuple(curve)
    end

    # The weights of another model (or of another shape) still have a histogram: only the
    # activations need the two to fit.
    defp activations(params, assigns) do
      acts = assigns.measure.(params, assigns.samples)
      {assigns.layers |> Enum.map(& &1.name) |> Enum.zip(acts) |> Map.new(), nil}
    rescue
      e -> {%{}, reason(e)}
    end

    defp reason(%KeyError{key: key}), do: "the weights have no #{inspect(key)}"
    defp reason(e), do: e |> Exception.message() |> String.split("\n") |> hd()

    defp per_epoch(%{change: change} = stats, gap) when is_number(change),
      do: %{stats | change: change / gap}

    defp per_epoch(stats, _gap), do: stats

    defp joined([one], kernels), do: kernels[one]
    defp joined(members, kernels), do: members |> Enum.map(&Nx.flatten(kernels[&1])) |> concat()

    defp concat([one]), do: one
    defp concat(list), do: Nx.concatenate(list)

    ## Kino.JS.Live

    @impl true
    def init(opts, ctx) do
      {:ok,
       assign(
         ctx,
         Map.merge(opts, %{
           history: [],
           previous: nil,
           previous_epoch: nil,
           error: nil,
           left: nil,
           ended: nil,
           follow: Follow.new()
         })
       )}
    end

    @impl true
    def handle_connect(ctx) do
      a = ctx.assigns

      {:ok,
       %{
         opts: %{
           n_samples: a.n_samples,
           n_inputs: a.n_inputs,
           max_history: @max_history,
           none: a.none,
           asked: a.asked
         },
         history: Enum.reverse(a.history),
         error: a.error,
         left: a.left,
         ended: a.ended
       }, ctx}
    end

    @impl true
    def handle_cast({:event, meta, pid, weights}, ctx) do
      case Follow.event(ctx.assigns.follow, meta, pid) do
        {:leave, follow, nil} ->
          {:noreply, assign(ctx, follow: follow)}

        {:leave, follow, name} ->
          left = Follow.left_out(name, follow)
          broadcast_event(ctx, "left", left)
          {:noreply, assign(ctx, follow: follow, left: left)}

        # Another training: its first epoch is what its weights are compared with.
        {:clear, follow} ->
          ctx |> assign(follow: follow, left: nil) |> reset([]) |> show(meta, weights)

        # The same one, from an epoch: what it had until there stays.
        {:goes_on, follow} ->
          kept = Enum.filter(ctx.assigns.history, &(&1.epoch < meta.epoch))
          ctx |> assign(follow: follow) |> reset(kept) |> show(meta, weights)

        {:keep, follow} ->
          ctx
          |> assign(follow: follow)
          |> Follow.ended(meta, ctx.assigns.history == [])
          |> show(meta, weights)
      end
    end

    defp reset(ctx, history) do
      broadcast_event(ctx, "reset", %{history: Enum.reverse(history)})
      same = length(history) == length(ctx.assigns.history)
      ctx = assign(ctx, history: history, error: nil, ended: nil)
      if same and history != [], do: ctx, else: assign(ctx, previous: nil, previous_epoch: nil)
    end

    defp show(ctx, _meta, nil), do: {:noreply, ctx}

    defp show(ctx, meta, weights) do
      epoch = meta[:epoch]
      assigns = Map.put(ctx.assigns, :frozen, meta[:frozen])

      {snap, kernels} =
        case weights do
          {:measured, layers} -> {measured(epoch, layers, assigns), nil}
          {params, gradients} -> snapshot(epoch, params, gradients, assigns)
        end

      broadcast_event(ctx, "snapshot", snap)

      {:noreply,
       ctx
       |> update(:history, &Tycho.History.push(&1, snap, @max_history))
       |> assign(previous: kernels, previous_epoch: epoch, error: nil)}
    rescue
      e ->
        message = "could not summarize: " <> reason(e)
        broadcast_event(ctx, "error", message)
        {:noreply, assign(ctx, error: message)}
    end
  end
end
