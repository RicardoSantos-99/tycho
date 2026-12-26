if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Embeddings do
    @moduledoc """
    What each layer does with the data, epoch by epoch: the activations of a sample of
    inputs, projected to 2D or 3D with PCA and colored by class. See
    `Tycho.Embeddings` for what is computed.

        Tycho.Kino.Embeddings.new(model, x, y, classes: ["outside", "inside"])

    Pick a layer, then drag the slider or press ▶: at the start the classes are mixed;
    as the network learns, each layer pulls them further apart, the later ones more. The
    line under the chart is the accuracy of a linear classifier on that layer, each point
    judged by the classifier fitted without it, epoch by epoch
    (`Tycho.Embeddings.linear/2`): the same story as a number.

    PCA keeps the large distances, so it shows whether the classes are far apart, but
    it can flatten clusters into each other. With `projections: [:tsne, :umap]` the
    widget also lays the points out with t-SNE or UMAP (`Tycho.Manifold`), which keep
    the neighborhoods instead: a button switches between them. Those take a second or
    more per layer and epoch, so they are computed apart from the training and epochs
    that arrive meanwhile are skipped; each epoch starts from the previous layout, so
    the points stay where they were.

    Works with any Axon model (dense, convolutional...) and with
    `Tycho.Topology`. Of a model with several inputs, `x` is the map Axon takes,
    `%{"user" => users, "film" => films}`, and each input with more than one number a row can
    be picked as a layer, `"user (input)"`. It needs the weights in the epoch events (the default of
    `Tycho.Axon.attach/2`). It shows one training at a time: another that trains meanwhile
    is left out, and the widget says so; the next one starts over, and one that goes on from
    a checkpoint keeps the epochs before it. Rows with a NaN or an infinite are left out, and
    a layer whose values are no longer numbers keeps its last epoch: the widget says both.

    Options:
      * `:samples`: how many rows of `x` are projected (default 500), taken evenly
        spaced so sorted data still has every class;
      * `:layers`: the layer names to offer (default: every hidden layer, the input and
        the output when it has more than one unit; see `Tycho.Embeddings.layers/2`);
      * `:projections`: `[:pca]` (default), or with `:tsne` and/or `:umap` as well
        (2D only);
      * `:classes`: names for the classes, by index (of labels -1 and 1, that of -1 first);
      * `:text`: what each row of `x` says (a list with a string or a list of tokens per row,
        or a function of a row, given `%{"user" => [3], "film" => [7]}` of several inputs),
        shown for the hovered example;
      * `:image`: show the hovered example as a picture: guessed when `x` is images,
        `{h, w}` for flat rows, `false` for none (see `Tycho.Image`). Of several inputs, the
        first that is images;
      * `:link`: see `Tycho.Selection`: clicking a point (in 2D) picks its example in
        the other widgets on the same data, and an example picked in them is circled
        here;
      * `:run`: only follow this run;
      * `:id`: listener id (default `:tycho_embeddings`).
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "embeddings.js"

    alias Tycho.{Embeddings, History, Inputs, Manifold, PCA}
    alias Tycho.Kino.{Follow, Graph, Relay}

    @neighbor [:tsne, :umap]

    def new(model, x, y, opts \\ []) do
      Tycho.Args.options!(
        opts,
        ~w(samples layers projections classes text image link run id)a,
        "Tycho.Kino.Embeddings.new/4"
      )

      model =
        if is_map(model) and not is_struct(model), do: Tycho.Topology.from(model), else: model

      id = Keyword.get(opts, :id, :tycho_embeddings)
      x = Inputs.inputs!(x, model, "x")
      y = Tycho.Args.tensor!(y, "y")
      Tycho.Args.same_rows!(hd(Inputs.tensors(x)), y)
      Tycho.Predict.check_input!(model, x)
      link = Tycho.Selection.link(x, Keyword.take(opts, [:link]))
      n = Inputs.rows(x)
      {x, [y], indices} = Inputs.sample(x, [y], Keyword.get(opts, :samples, 500))
      {x, y, indices, lost} = whole(x, y, indices)
      text = Tycho.Text.rows!(opts[:text], x, indices, n, "Tycho.Kino.Embeddings.new/4")

      available = Embeddings.layers(model, x)

      layers = chosen(available, opts[:layers])
      if layers == [], do: raise(ArgumentError, "no layer to project")
      names = Enum.map(layers, & &1.name)
      labels = Embeddings.labels(y, opts[:classes] != nil)
      names!(opts[:classes], y)
      methods = methods(Keyword.get(opts, :projections, [:pca]))
      {inputs, input_names} = Inputs.first(x, 4)
      picture = Inputs.picture(x, opts[:image])

      client = %{
        layers: Enum.map(layers, &Map.take(&1, [:name, :units, :op])),
        default: default_layer(layers),
        methods: methods,
        labels: %{kind: elem(labels, 0), values: elem(labels, 1), first_of: first_of(y)},
        classes: class_names(labels, Keyword.get(opts, :classes)),
        inputs: inputs,
        input_names: input_names,
        input_width: Inputs.width(x),
        n: length(indices),
        rows: n,
        lost: lost,
        indices: indices,
        linked: link != nil,
        images: picture && Tycho.Image.of_rows(picture, opts[:image]),
        texts: Tycho.Text.for_client(text),
        max: History.budget(length(indices) * 5 * length(layers))
      }

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          client: client,
          activations: Embeddings.activations(model, names),
          map: map(model),
          labels: labels,
          x: x,
          max: client.max,
          methods: methods,
          link: link
        })

      relay = Relay.start(widget, asks: true)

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

    defp map(%{layers: _} = topology), do: Tycho.Architecture.from_topology(topology)
    # Axon is optional: from_axon/1 is only there with it.
    defp map(model), do: apply(Tycho.Architecture, :from_axon, [model])

    # A row with a NaN has no place in a projection, and would take that of all the others.
    defp whole(x, y, indices) do
      kept = Tycho.Args.whole(Inputs.tensors(x) ++ [y])

      cond do
        length(kept) == length(indices) ->
          {x, y, indices, 0}

        kept == [] ->
          raise ArgumentError,
                "every row has a NaN or an infinite in x or y: there is nothing to project"

        true ->
          take = &Nx.take(&1, Nx.tensor(kept))
          all = List.to_tuple(indices)

          {Inputs.map(x, take), take.(y), Enum.map(kept, &elem(all, &1)),
           length(indices) - length(kept)}
      end
    end

    defp chosen(available, nil), do: available

    defp chosen(available, names) do
      names = names |> List.wrap() |> Enum.map(&to_string/1)
      known = Enum.map(available, & &1.name)

      case names -- known do
        [] ->
          Enum.filter(available, &(&1.name in names))

        missing ->
          raise ArgumentError,
                "layers: no layer named #{Enum.map_join(missing, ", ", &inspect/1)}; " <>
                  "the layers are #{Enum.map_join(known, ", ", &inspect/1)}"
      end
    end

    # The points are colored by one number: the first, of several a row.
    defp first_of(y),
      do: if(Tycho.Args.targets(y) == :columns, do: div(Nx.size(y), Nx.axis_size(y, 0)))

    # A name too few, or one for a label it is not of, would be read as that of another class.
    defp names!(nil, _y), do: :ok

    defp names!(names, y) do
      count = length(Tycho.Args.names!(names, "classes"))

      # (Several labels a row: the error says how to give one.)
      if Tycho.Args.labels?(y), do: Tycho.Examples.labels!(y, "Tycho.Kino.Embeddings")

      case {Tycho.Args.targets(y), Embeddings.labels(y, true)} do
        {_, {:values, _}} ->
          raise ArgumentError,
                "classes: names classes, and y has numbers that are not those of a class"

        {:classes, _} ->
          columns = y |> Nx.shape() |> Tuple.delete_at(0) |> Tuple.product()

          if columns != count,
            do:
              raise(
                ArgumentError,
                "classes: has #{count} names, and y a column for each of #{columns} classes"
              )

        {_, {:classes, values}} ->
          {low, high} = Enum.min_max(values)

          cond do
            signs?(values) and count == 2 ->
              :ok

            low < 0 ->
              raise ArgumentError,
                    "classes: names the classes 0, 1, 2... by index, and y has a #{low}"

            high >= count ->
              raise ArgumentError,
                    "classes: has #{count} names, and y has a class #{high} (they count from 0)"

            true ->
              :ok
          end
      end
    end

    # Labels -1 and 1.
    defp signs?(values), do: Enum.any?(values, &(&1 < 0)) and Enum.all?(values, &(&1 in [-1, 1]))

    defp methods(list) do
      list = List.wrap(list)
      unknown = list -- [:pca | @neighbor]

      if unknown != [],
        do:
          raise(
            ArgumentError,
            "unknown projections #{inspect(unknown)}, use :pca, :tsne or :umap"
          )

      [:pca | Enum.filter(@neighbor, &(&1 in list))]
    end

    # The last hidden layer: the most processed representation that is not the output.
    defp default_layer(layers) do
      hidden = Enum.reject(layers, &(&1.output or &1.op == :input))
      (List.last(hidden) || List.last(layers)).name
    end

    defp class_names({:classes, values}, names) do
      signs? = signs?(values)

      for i <- values |> Enum.uniq() |> Enum.sort() do
        at = if signs?, do: max(i, 0), else: i
        %{id: i, name: to_string(if(names, do: Enum.at(names, at), else: i))}
      end
    end

    defp class_names(_, _), do: nil

    @impl true
    def init(opts, ctx) do
      Tycho.Selection.subscribe(opts.link)

      {:ok,
       assign(ctx,
         client: opts.client,
         activations: opts.activations,
         map: opts.map,
         labels: opts.labels,
         x: opts.x,
         link: opts.link,
         max: opts.max,
         frames: %{},
         previous: nil,
         follow: Follow.new(),
         nothing: nil,
         error: nil,
         left: nil,
         generation: 0,
         # The epoch being projected, a layer at a time, and what came meanwhile.
         work: nil,
         queue: :queue.new(),
         neighbor: Map.new(opts.methods -- [:pca], &{&1, idle()})
       )}
    end

    @impl true
    def handle_connect(ctx) do
      layer = ctx.assigns.client.default

      {:ok,
       ctx.assigns.client
       |> Map.merge(notes(ctx))
       |> Map.merge(%{
         layer: layer,
         frames: history(ctx, layer)
       }), ctx}
    end

    @impl true
    def handle_event("history", %{"layer" => layer} = params, ctx) do
      method = Map.get(params, "method", "pca")

      send_event(ctx, ctx.origin, "history", %{
        layer: layer,
        method: method,
        frames: history(ctx, method, layer)
      })

      {:noreply, ctx}
    end

    def handle_event("select", %{"row" => row}, ctx) do
      Tycho.Selection.publish(ctx.assigns.link, row)
      {:noreply, ctx}
    end

    @impl true
    def handle_cast(message, ctx),
      do: {:noreply, next(update(ctx, :queue, &:queue.in(message, &1)))}

    # A network of many wide layers takes seconds: a page that opens meanwhile is answered
    # between two of them. What the training sends waits for its turn, in order.
    defp next(%{assigns: %{work: nil}} = ctx) do
      case :queue.out(ctx.assigns.queue) do
        {{:value, message}, queue} -> ctx |> assign(queue: queue) |> take(message) |> next()
        {:empty, _} -> ctx
      end
    end

    defp next(ctx), do: ctx

    defp take(ctx, {:finish, ref}) do
      Relay.finished(ref)
      ctx
    end

    defp take(ctx, {:event, meta, pid, params}) do
      case Follow.event(ctx.assigns.follow, meta, pid) do
        {:leave, follow, nil} ->
          assign(ctx, follow: follow)

        {:leave, follow, name} ->
          ctx |> assign(follow: follow) |> note(left: Follow.left_out(name, follow))

        {:clear, follow} ->
          ctx |> assign(follow: follow, left: nil) |> restart(nil) |> show(meta, params)

        # The same one, from an epoch: what it had until there stays, and where it starts from
        # is the last of it.
        {:goes_on, follow} ->
          ctx |> assign(follow: follow) |> restart(meta.epoch)

        {:keep, follow} ->
          ctx |> assign(follow: follow) |> show(meta, params)
      end
    end

    defp notes(ctx), do: Map.take(ctx.assigns, [:nothing, :error, :left])

    defp note(ctx, notes) do
      next = assign(ctx, notes)
      if notes(next) != notes(ctx), do: broadcast_event(next, "notes", notes(next))
      next
    end

    # The start is the network before any training: an epoch of its own.
    defp show(ctx, %{type: type}, _params) when type not in [:start, :epoch], do: ctx
    defp show(ctx, %{type: :start}, nil), do: ctx

    defp show(ctx, meta, params) do
      epoch = if meta.type == :epoch, do: meta[:epoch]

      case Graph.nothing(%{map: ctx.assigns.map}, Tycho.Landscape.data(params)) do
        nil -> ctx |> note(nothing: nil) |> project(epoch, params)
        why -> note(ctx, nothing: why)
      end
    rescue
      e -> failed(ctx, e)
    end

    defp failed(ctx, e),
      do: note(ctx, error: "Could not project the layers: " <> Exception.message(e))

    defp project(ctx, epoch, params) do
      acts = ctx.assigns.activations.(params, ctx.assigns.x)
      # The one a page opens on comes first.
      layers = Enum.sort_by(Map.keys(acts), &(&1 != ctx.assigns.client.default))
      send(self(), :layer)
      assign(ctx, work: %{epoch: epoch, acts: acts, layers: layers, linear: %{}, broken: []})
    end

    defp layer(%{assigns: %{work: %{layers: [name | rest]} = work}} = ctx) do
      acts = Map.take(work.acts, [name])

      if measured?(acts[name]) do
        frame =
          Tycho.Busy.run(fn ->
            Embeddings.frame(acts, ctx.assigns.labels, ctx.assigns.previous)
          end)

        shown = %{name => client_frame(work.epoch, frame[name])}
        broadcast_event(ctx, "frame", %{method: "pca", layers: shown})
        linear = Map.put(work.linear, name, frame[name].linear)

        assign(ctx,
          frames: push(ctx.assigns.frames, "pca", shown, ctx.assigns.max),
          previous: Map.merge(ctx.assigns.previous || %{}, frame),
          work: %{work | layers: rest, linear: linear}
        )
      else
        assign(ctx, work: %{work | layers: rest, broken: [name | work.broken]})
      end
    end

    defp layer(%{assigns: %{work: work}} = ctx) do
      ctx = ctx |> assign(work: nil) |> note(error: broken(ctx, work.epoch, work.broken))

      # t-SNE and UMAP: started now if idle, otherwise the newest epoch waits its turn.
      job = %{
        generation: ctx.assigns.generation,
        epoch: work.epoch,
        acts: Map.drop(work.acts, work.broken),
        linear: work.linear
      }

      if job.acts == %{},
        do: ctx,
        else: Enum.reduce(Map.keys(ctx.assigns.neighbor), ctx, &queue(&2, &1, job))
    end

    # Numbers whose squares add up to one, as the projection needs them to.
    defp measured?(t), do: Nx.Defn.jit(&spread/1).(t) |> Nx.to_number() |> is_number()

    defp spread(t),
      do: t |> Nx.subtract(Nx.mean(t, axes: [0])) |> Tycho.Linalg.square() |> Nx.sum()

    defp broken(_ctx, _epoch, []), do: nil

    defp broken(ctx, epoch, broken) do
      names = for %{name: name} <- ctx.assigns.client.layers, name in broken, do: name
      at = if epoch, do: "At epoch #{epoch + 1}", else: "At the start"

      "#{at}, the values of #{Enum.join(names, ", ")} are NaN, infinite or too large to " <>
        "measure: did the training diverge?" <>
        if(Enum.any?(names, &ctx.assigns.frames[{"pca", &1}]),
          do:
            " What is shown of #{if length(names) == 1, do: "it", else: "them"} is from before.",
          else: ""
        )
    end

    @impl true
    def handle_info(:layer, %{assigns: %{work: %{}}} = ctx) do
      ctx =
        try do
          ctx = layer(ctx)
          if ctx.assigns.work, do: send(self(), :layer)
          ctx
        rescue
          e -> ctx |> assign(work: nil) |> failed(e)
        end

      {:noreply, next(ctx)}
    end

    def handle_info({:DOWN, ref, :process, _pid, reason}, ctx) do
      case Enum.find(ctx.assigns.neighbor, fn {_, n} -> n.ref == ref end) do
        nil ->
          {:noreply, ctx}

        {method, state} ->
          ctx = put_neighbor(ctx, method, %{state | ref: nil, pid: nil})

          ctx =
            case reason do
              {:done, job, layouts} when job.generation == ctx.assigns.generation ->
                neighbor_frames(ctx, method, job, layouts)

              {:done, _old, _} ->
                ctx

              reason ->
                why = reason |> Exception.format_exit() |> String.split("\n") |> hd()
                note(ctx, error: "Could not lay the layers out with #{method}: #{why}")
            end

          state = ctx.assigns.neighbor[method]

          {:noreply,
           if(state.pending,
             do: run(put_neighbor(ctx, method, %{state | pending: nil}), method, state.pending),
             else: ctx
           )}
      end
    end

    def handle_info({:tycho_select, row}, ctx) do
      broadcast_event(ctx, "select", %{row: row})
      {:noreply, ctx}
    end

    def handle_info(_message, ctx), do: {:noreply, ctx}

    defp idle, do: %{ref: nil, pid: nil, pending: nil, raw: %{}, shown: %{}}

    # Another training starts over, and one that goes on keeps what it had `before` the epoch
    # it goes on from. A job still running is dropped.
    defp restart(ctx, before) do
      for {_, %{pid: pid}} <- ctx.assigns.neighbor, pid, do: Process.exit(pid, :kill)

      kept =
        if before,
          do: Map.new(ctx.assigns.frames, fn {key, list} -> {key, until(list, before)} end),
          else: %{}

      neighbor =
        Map.new(ctx.assigns.neighbor, fn {m, state} ->
          {m, if(before, do: %{state | ref: nil, pid: nil, pending: nil}, else: idle())}
        end)

      ctx =
        assign(ctx,
          frames: kept,
          previous: if(before, do: ctx.assigns.previous),
          generation: ctx.assigns.generation + 1,
          neighbor: neighbor,
          nothing: nil,
          error: nil
        )

      broadcast_event(ctx, "reset", Map.put(notes(ctx), :before, before))
      ctx
    end

    defp until(frames, before), do: Enum.filter(frames, &(&1.epoch == nil or &1.epoch < before))

    defp queue(ctx, method, job) do
      state = ctx.assigns.neighbor[method]

      if state.ref,
        do: put_neighbor(ctx, method, %{state | pending: job}),
        else: run(ctx, method, job)
    end

    defp run(ctx, method, job) do
      state = ctx.assigns.neighbor[method]
      raw = state.raw

      {pid, ref} =
        spawn_monitor(fn ->
          layouts =
            Map.new(job.acts, fn {layer, acts} ->
              {layer, apply(Manifold, method, [acts, [init: raw[layer]]])}
            end)

          exit({:done, job, layouts})
        end)

      put_neighbor(ctx, method, %{state | ref: ref, pid: pid})
    end

    defp neighbor_frames(ctx, method, job, layouts) do
      state = ctx.assigns.neighbor[method]

      aligned =
        Map.new(layouts, fn {layer, layout} ->
          centered = Nx.subtract(layout, Nx.mean(layout, axes: [0]))
          {layer, centered |> PCA.normalize() |> PCA.align(state.shown[layer])}
        end)

      shown =
        Map.new(aligned, fn {layer, p2} ->
          {layer, %{epoch: job.epoch, p2: flat(p2), linear: job.linear[layer]}}
        end)

      name = Atom.to_string(method)
      broadcast_event(ctx, "frame", %{method: name, layers: shown})

      ctx
      |> assign(frames: push(ctx.assigns.frames, name, shown, ctx.assigns.max))
      |> put_neighbor(method, %{
        state
        | raw: Map.merge(state.raw, layouts),
          shown: Map.merge(state.shown, aligned)
      })
    end

    defp put_neighbor(ctx, method, state),
      do: assign(ctx, neighbor: Map.put(ctx.assigns.neighbor, method, state))

    defp push(frames, method, shown, max) do
      Enum.reduce(shown, frames, fn {layer, f}, acc ->
        Map.update(acc, {method, layer}, [f], &History.push(&1, f, max))
      end)
    end

    defp history(ctx, method \\ "pca", layer),
      do: ctx.assigns.frames |> Map.get({method, layer}, []) |> Enum.reverse()

    defp client_frame(epoch, f) do
      %{
        epoch: epoch,
        p2: flat(f.p2),
        p3: flat(f.p3),
        explained2: f.explained2,
        explained3: f.explained3,
        linear: f.linear
      }
    end

    defp flat(t), do: t |> Nx.flatten() |> Nx.to_list() |> Enum.map(&round3/1)

    defp round3(v) when is_float(v), do: Float.round(v, 3)
    defp round3(v), do: v
  end
end
