if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Landscape do
    @moduledoc """
    The loss landscape around the training and the path of each run on it, in 2D (colors
    and contour lines) or 3D (drag to turn it). See `Tycho.Landscape` for what is
    computed.

    > #### Experimental {: .warning}
    >
    > Its functions and options may still change in a 0.x version.

        Tycho.Kino.Landscape.new(model, x, y, loss: :binary_cross_entropy)

        # then train one or more runs with Tycho.Axon.attach(run: "...")

    The widget keeps the weights of every epoch (from the epoch events, so `params: false`
    in `Tycho.Axon.attach/2` leaves it empty) and computes the surface in the
    background each time a run ends. Runs that are still training are projected onto the
    current plane as they go. Several runs share the plane, so they can be compared: for
    a fair comparison, start them from the **same initial weights** (pass the same
    `Axon.ModelState` to `Axon.Loop.run/4`).

    It works from a recording too: `Tycho.replay/2` emits the same events.

    Options: those of `Tycho.Landscape.compute/2` (`:loss` is required; `:samples`
    defaults to 256 here, since every point of the grid is a forward pass over them),
    plus:
      * `:runs`: only these run names (default: every run);
      * `:run`: only this run;
      * `:id`: listener id (default `:tycho_landscape`).

    Each run is one path, by its name: the same name trained again starts a new path, and
    a training that goes on from an epoch (a resumed state) continues its path. Two
    trainings with the same name at the same time would mix their weights, so the second
    is left out, and the widget says so: give each its own `run:`.

    It keeps the weights of up to 500 epochs per run, within about 4 million numbers,
    thinning the older ones evenly, and never fewer than 20: with fewer the plane tilts
    and the path loses its shape. For a model of `n` parameters it holds at least
    `20 × n` numbers per run.

    On the CPU without EXLA, the default 31 × 31 grid takes about a second for a small
    dense network (2 → 8 → 1, or 2 → 8 → 8 → 1) and about ten for two hidden layers of
    32; other
    layers (convolutions, normalization) go through Axon and are slower. With EXLA as
    the default compiler it is a fraction of a second. Lower `:resolution` or
    `:samples` for large models.
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "landscape.js"

    alias Tycho.Landscape

    @compute ~w(loss samples resolution plane center margin span seed)a

    def new(model, x, y, opts) do
      Tycho.Args.options!(opts, @compute ++ ~w(runs run id)a, "Tycho.Kino.Landscape.new/4")
      x = Tycho.Args.tensor!(x, "x")
      y = Tycho.Args.tensor!(y, "y")
      Tycho.Args.same_rows!(x, y)
      Landscape.check!(opts)
      id = Keyword.get(opts, :id, :tycho_landscape)
      only = only!(opts)
      samples = min(Keyword.get(opts, :samples, 256), Nx.axis_size(x, 0))

      compute =
        opts
        |> Keyword.take(@compute)
        |> Keyword.merge(model: model, data: {x, y}, samples: samples)

      Tycho.Predict.check_input!(model, x)
      evaluate = Landscape.evaluator(compute)

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          compute: Keyword.drop(compute, [:model, :data]),
          evaluate: evaluate,
          samples: samples
        })

      Tycho.listen(
        id,
        fn _measurements, meta ->
          type = Map.get(meta, :type)
          run = Map.get(meta, :run)

          if type in [:start, :epoch, :done] and (only == nil or run in only) do
            event = {type, run, Map.get(meta, :epoch), Map.get(meta, :params)}
            Kino.JS.Live.cast(widget, {event, self()})
          end

          :ok
        end,
        Tycho.Kino.Assets.listening(widget, opts)
      )

      widget
    end

    defp only!(opts) do
      case {Keyword.fetch(opts, :runs), Keyword.fetch(opts, :run)} do
        {{:ok, _}, {:ok, _}} ->
          raise ArgumentError, "Tycho.Kino.Landscape.new/4: give :runs or :run, not both"

        {{:ok, runs}, :error} when is_list(runs) ->
          runs

        {{:ok, runs}, :error} ->
          raise ArgumentError,
                "Tycho.Kino.Landscape.new/4: runs: must be a list of run names, " <>
                  "got: #{inspect(runs)} (for one run, run: #{inspect(runs)})"

        {:error, {:ok, run}} ->
          [run]

        {:error, :error} ->
          nil
      end
    end

    @impl true
    def init(opts, ctx) do
      {:ok,
       assign(ctx,
         compute: opts.compute,
         evaluate: opts.evaluate,
         samples: opts.samples,
         runs: %{},
         order: [],
         plane: nil,
         result: nil,
         computing: nil,
         again: false,
         progress: nil,
         error: nil,
         without_params: false,
         left: MapSet.new(),
         notes: []
       )}
    end

    @impl true
    def handle_connect(ctx), do: {:ok, view(ctx.assigns), ctx}

    @impl true
    def handle_cast({{type, run, _, _} = event, pid}, ctx) do
      entry = ctx.assigns.runs[run]
      left = MapSet.member?(ctx.assigns.left, {run, pid})

      cond do
        # One left out stays out until it starts again.
        left and type != :start ->
          {:noreply, ctx}

        # Another training of the same name is still on: its path is not this one's.
        entry != nil and not entry.done and entry.pid != nil and entry.pid != pid and
            alive?(entry.pid) ->
          {:noreply, leave(ctx, run, pid)}

        true ->
          ctx = assign(ctx, left: MapSet.delete(ctx.assigns.left, {run, pid}))
          {:noreply, handle(event, pid, seen(ctx, run))}
      end
    end

    defp handle({:start, run, epoch, params}, pid, ctx) do
      entry = ctx.assigns.runs[run]

      if Tycho.Kino.Follow.goes_on?(%{epoch: epoch}) do
        # Going on from `epoch`: the path so far stays, up to the epoch it goes on from.
        kept =
          Enum.filter((entry && entry.snaps) || [], &(&1.epoch == nil or &1.epoch < epoch))

        snaps =
          cond do
            params == nil or Enum.any?(kept, &(&1.epoch == epoch - 1)) -> kept
            true -> [%{epoch: epoch - 1, params: params} | kept]
          end

        ctx
        |> put_run(run, %{snaps: snaps, done: false, pid: pid})
        |> update_in_result(fn r ->
          %{r | runs: Enum.map(r.runs, &before(&1, label(run), epoch))}
        end)
        |> broadcast()
      else
        # The same run name trained again starts a new path.
        snaps = if params, do: [%{epoch: nil, params: params}], else: []

        ctx
        |> put_run(run, %{snaps: snaps, done: false, pid: pid})
        |> update_in_result(fn r ->
          %{r | runs: Enum.reject(r.runs, &(&1.run == label(run)))}
        end)
        |> broadcast()
      end
    end

    defp handle({:epoch, _run, _epoch, nil}, _pid, ctx) do
      if ctx.assigns.without_params, do: ctx, else: broadcast(assign(ctx, without_params: true))
    end

    defp handle({:epoch, run, epoch, params}, pid, ctx) do
      entry = Map.get(ctx.assigns.runs, run, %{snaps: [], done: false, pid: pid})
      max = Tycho.History.budget(count(params))
      snap = %{epoch: epoch, params: params}

      ctx =
        put_run(ctx, run, %{entry | snaps: Tycho.History.push(entry.snaps, snap, max), pid: pid})

      ctx |> catch_up(run) |> broadcast()
    end

    defp handle({:done, run, _epoch, _params}, _pid, ctx) do
      ctx =
        case ctx.assigns.runs do
          %{^run => entry} -> put_run(ctx, run, %{entry | done: true})
          _ -> ctx
        end

      ctx |> start_compute() |> broadcast()
    end

    defp before(%{run: name} = path, name, epoch),
      do: %{path | points: Enum.filter(path.points, &(&1.epoch == nil or &1.epoch < epoch))}

    defp before(path, _name, _epoch), do: path

    defp leave(ctx, run, pid) do
      ctx = assign(ctx, left: MapSet.put(ctx.assigns.left, {run, pid}))
      name = label(run) || "A run without a name"

      note =
        "#{name} trains twice at the same time, and the second is not shown: give each " <>
          "training its own run: name."

      if note in ctx.assigns.notes,
        do: ctx,
        else: broadcast(assign(ctx, notes: ctx.assigns.notes ++ [note]))
    end

    # A training in another node is taken as alive: it says when it ends.
    defp alive?(pid) when node(pid) == node(), do: Process.alive?(pid)
    defp alive?(_pid), do: true

    @impl true
    def handle_event("options", %{"plane" => plane} = params, ctx) do
      plane = if plane == "random", do: :random, else: :pca
      center = Enum.find(ctx.assigns.order, &((label(&1) || "run") == params["center"]))

      compute =
        ctx.assigns.compute
        |> Keyword.put(:plane, plane)
        |> then(
          &if(center == nil,
            do: Keyword.delete(&1, :center),
            else: Keyword.put(&1, :center, center)
          )
        )

      {:noreply, ctx |> assign(compute: compute) |> start_compute() |> broadcast()}
    end

    @impl true
    def handle_info({:progress, ref, done, total}, %{assigns: %{computing: ref}} = ctx),
      do: {:noreply, ctx |> assign(progress: %{done: done, total: total}) |> broadcast()}

    def handle_info({:computed, ref, outcome}, %{assigns: %{computing: ref}} = ctx) do
      ctx = assign(ctx, computing: nil, progress: nil)

      ctx =
        case outcome do
          {:ok, result} ->
            ctx =
              assign(ctx,
                plane: result.__plane__,
                result: client(result, ctx.assigns),
                error: nil
              )

            Enum.reduce(ctx.assigns.order, ctx, &catch_up(&2, &1))

          {:error, message} ->
            assign(ctx, error: message)
        end

      ctx = if ctx.assigns.again, do: ctx |> assign(again: false) |> start_compute(), else: ctx
      {:noreply, broadcast(ctx)}
    end

    def handle_info(_, ctx), do: {:noreply, ctx}

    ## Computing

    defp start_compute(%{assigns: %{computing: ref}} = ctx) when ref != nil,
      do: assign(ctx, again: true)

    defp start_compute(ctx) do
      trajectories =
        for run <- ctx.assigns.order,
            entry = ctx.assigns.runs[run],
            entry != nil and length(entry.snaps) >= 2,
            do: {run, Enum.reverse(entry.snaps)}

      if trajectories == [] do
        ctx
      else
        me = self()
        ref = make_ref()
        names = Enum.map(trajectories, &elem(&1, 0))
        compute = ctx.assigns.compute

        compute =
          if Keyword.has_key?(compute, :center) and compute[:center] not in names,
            do: Keyword.delete(compute, :center),
            else: compute

        opts =
          compute ++
            [
              evaluate: ctx.assigns.evaluate,
              on_progress: fn done, total -> send(me, {:progress, ref, done, total}) end
            ]

        Task.start(fn ->
          outcome =
            try do
              {:ok, Landscape.compute(trajectories, opts)}
            rescue
              e -> {:error, Exception.message(e)}
            catch
              # An exit (a compiler that went down, a killed process) must not leave the
              # widget waiting forever.
              kind, reason -> {:error, Exception.format_banner(kind, reason)}
            end

          send(me, {:computed, ref, outcome})
        end)

        assign(ctx, computing: ref, progress: %{done: 0, total: compute[:resolution] || 31})
      end
    end

    # The epochs of `run` not on its drawn path yet, projected onto the plane: those of a
    # run that trains after the surface was computed, and those that came while it was
    # being computed (the surface only has the epochs there were when it started).
    defp catch_up(%{assigns: %{plane: plane, result: result}} = ctx, _run)
         when plane == nil or result == nil,
         do: ctx

    defp catch_up(ctx, run) do
      %{plane: plane, result: result, evaluate: evaluate} = ctx.assigns
      name = label(run)
      path = Enum.find(result.runs, &(&1.run == name))
      drawn = MapSet.new((path && path.points) || [], & &1.epoch)
      snaps = Enum.reverse((ctx.assigns.runs[run] || %{snaps: []}).snaps)

      new =
        for %{epoch: epoch, params: params} <- snaps,
            not MapSet.member?(drawn, epoch),
            Landscape.spec(params) == plane.spec,
            Landscape.whole?(params) do
          {a, b} = Landscape.project(plane, params)
          loss = evaluate.(params)
          %{epoch: epoch, a: a, b: b, loss: if(is_number(loss), do: loss)}
        end

      update_in_result(ctx, fn r ->
        runs =
          cond do
            new == [] ->
              r.runs

            path ->
              Enum.map(
                r.runs,
                &if(&1.run == name, do: %{&1 | points: &1.points ++ new}, else: &1)
              )

            true ->
              r.runs ++ [%{run: name, points: new}]
          end

        %{r | runs: runs}
      end)
    end

    ## State

    defp seen(ctx, run) do
      if run in ctx.assigns.order, do: ctx, else: assign(ctx, order: ctx.assigns.order ++ [run])
    end

    defp put_run(ctx, run, entry), do: assign(ctx, runs: Map.put(ctx.assigns.runs, run, entry))

    defp update_in_result(%{assigns: %{result: nil}} = ctx, _fun), do: ctx
    defp update_in_result(ctx, fun), do: assign(ctx, result: fun.(ctx.assigns.result))

    defp count(params) do
      params
      |> Landscape.spec()
      |> Enum.map(fn {_, shape} -> Tuple.product(shape) end)
      |> Enum.sum()
    end

    defp label(nil), do: nil
    defp label(run) when is_binary(run), do: run
    defp label(run) when is_atom(run), do: Atom.to_string(run)
    defp label(run), do: inspect(run)

    defp client(result, _assigns) do
      %{
        plane: Atom.to_string(result.plane),
        a: result.a,
        b: result.b,
        loss: result.loss,
        explained: result.explained,
        origin: %{run: label(result.origin.run), epoch: result.origin.epoch},
        runs: Enum.map(result.runs, &%{run: label(&1.run), points: &1.points}),
        skipped: Enum.map(result.skipped, &label/1),
        broken: Enum.map(result.broken, &%{run: label(&1.run), epoch: &1.epoch})
      }
    end

    defp broadcast(ctx) do
      broadcast_event(ctx, "state", view(ctx.assigns))
      ctx
    end

    defp view(assigns) do
      %{
        status: status(assigns),
        notes: assigns.notes,
        progress: assigns.progress,
        result: assigns.result,
        samples: assigns.samples,
        colors: Enum.map(assigns.order, &(label(&1) || "run")),
        plane: Atom.to_string(Keyword.get(assigns.compute, :plane, :pca)),
        center: center_label(assigns),
        centers:
          for(
            run <- assigns.order,
            entry = assigns.runs[run],
            entry != nil and length(entry.snaps) >= 2,
            do: label(run) || "run"
          )
      }
    end

    defp center_label(%{compute: compute, result: result}) do
      cond do
        Keyword.has_key?(compute, :center) -> label(compute[:center]) || "run"
        result != nil -> result.origin.run || "run"
        true -> nil
      end
    end

    defp status(%{error: error}) when error != nil, do: "Could not compute the surface: #{error}"

    defp status(%{progress: %{done: done, total: total}}),
      do: "Computing the surface: row #{done} of #{total}…"

    defp status(assigns) do
      training =
        for run <- assigns.order,
            entry = assigns.runs[run],
            entry != nil and not entry.done and entry.snaps != [],
            do: "#{label(run) || "run"} (#{length(entry.snaps)} epochs)"

      cond do
        assigns.result != nil and training != [] ->
          "Training, drawn live on this plane: " <> Enum.join(training, ", ")

        assigns.result != nil ->
          n = length(assigns.result.runs)
          "#{n} #{if n == 1, do: "run", else: "runs"} on the plane"

        training != [] ->
          "Collecting the weights: " <>
            Enum.join(training, ", ") <> ". The surface is drawn when a run ends."

        assigns.without_params ->
          "The epoch events carry no weights: attach without `params: false`."

        true ->
          "Waiting for training."
      end
    end
  end
end
