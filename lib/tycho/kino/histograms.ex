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
      * **activations** (with `:inputs`, for chains of dense layers): histogram of the
        activations on those inputs, with the count of **dead** neurons (a ReLU that is
        zero on all of them) and **saturated** ones (tanh or sigmoid stuck at the extremes
        on 95% of them), and on how many rows.

    The statistics are computed on the server with Nx, outside the training process; the
    browser only gets a fixed-size summary per layer (percentiles and a sample of up to
    #{1024} values, spread over all the units), so the widget works the same for 10 weights
    or 10 million. The epochs count from 1.

    Options:
      * `:inputs`: an `{n, features}` tensor to compute the activations on. A line under
        the panels says so when there are none to show: for a model that is not a chain of
        dense layers, or with layers summarized together;
      * `:samples`: how many rows of it, evenly spaced (default 500; `:all` for all). A
        neuron is counted as dead when it is zero on all of those: one that only answers
        to a few rows is dead on 500 of them and alive on 20,000, so the count says how
        many it looked at;
      * `:group`: `:auto` (default): beyond 16 layers, one panel per block of layers,
        their kernels summarized together (see `Tycho.Blocks`); `false` for one panel
        per layer, or a function from a layer name to its group;
      * `:run`: only listen to the training attached with this same `run:`;
      * `:id`: listener id (default `:tycho_histograms`).

    It follows one training at a time, as `Tycho.Kino.Curves` does: one that starts while
    another trains is left out, and a line under the panels says so (`run:` picks which).

    Without a model (`new(opts)`), it shows only weights and gradients, layers in name order;
    with one, whatever its shape, from the input side to the output.
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "histograms.js"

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

      samples =
        case opts[:inputs] do
          nil ->
            if opts[:samples],
              do:
                raise(
                  ArgumentError,
                  "samples: is how many rows of inputs: to use: give inputs: too"
                )

            nil

          %Nx.Tensor{} = x ->
            if topology && columns(x) != topology.input.units do
              raise ArgumentError,
                    ":inputs must have #{topology.input.units} columns, got: #{inspect(Nx.shape(x))}"
            end

            {[taken], _} = Tycho.Args.sample([x], rows!(opts[:samples], x))
            taken

          other ->
            raise ArgumentError,
                  "inputs: must be an {n, features} tensor, got: #{inspect(other, limit: 5)}"
        end

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          topology: topology,
          samples: topology && samples,
          group: group,
          order: Tycho.Topology.order(model),
          chain: topology != nil,
          asked: opts[:inputs] != nil,
          n_samples: if(topology && samples, do: Nx.axis_size(samples, 0), else: 0),
          n_inputs: if(topology && samples, do: Nx.axis_size(opts[:inputs], 0), else: 0)
        })

      relay = Tycho.Kino.Relay.start(widget)

      Tycho.listen(
        id,
        fn
          _measurements, %{type: :epoch, params: params} = meta ->
            weights = {params, Map.get(meta, :gradients)}
            # A key per run: those of one do not take the place of another's.
            key = {:epoch, Map.get(meta, :run), self()}
            Tycho.Kino.Relay.cast(relay, {:event, brief(meta), self(), weights}, key)

          _measurements, %{type: type} = meta when type in [:start, :done] ->
            Tycho.Kino.Relay.cast(relay, {:event, brief(meta), self(), nil})

          _, _ ->
            :ok
        end,
        Tycho.Kino.Assets.listening(widget, opts)
      )

      widget
    end

    defp brief(meta), do: Map.take(meta, [:type, :run, :epoch, :frozen])

    # A model that is not a chain of dense layers has weights and gradients to show, and no
    # activations. What is no model at all is a mistake.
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
    defp rows!(:all, x), do: Nx.axis_size(x, 0)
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
      activation = Map.new((assigns.topology || %{layers: []}).layers, &{&1.name, &1.activation})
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
        if assigns.topology && assigns.samples && length(groups) == length(names),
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

    # The weights of another model (or of another shape) still have a histogram: only the
    # activations need the two to fit.
    defp activations(params, assigns) do
      acts = Tycho.Activations.summarize(assigns.topology, params, assigns.samples)
      {assigns.topology.layers |> Enum.map(& &1.name) |> Enum.zip(acts) |> Map.new(), nil}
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
           chain: a.chain,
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

    defp show(ctx, meta, {params, gradients}) do
      epoch = meta[:epoch]

      {snap, kernels} =
        snapshot(epoch, params, gradients, Map.put(ctx.assigns, :frozen, meta[:frozen]))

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
