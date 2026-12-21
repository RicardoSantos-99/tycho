if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Sharpness do
    @moduledoc """
    How sharp the minimum each run ended in is: the loss when the final weights are
    pushed in random directions, at growing distances. See `Tycho.Sharpness` for what
    is computed.

    > #### Experimental {: .warning}
    >
    > Its functions and options may still change in a 0.x version.

        Tycho.Kino.Sharpness.new(model, x, y, loss: :categorical_cross_entropy)

        # then train one or more runs with Tycho.Axon.attach(run: "...")

    When a run ends (its `:done` event), the widget measures its last epoch's weights in
    the background and adds it to the chart: the median loss against the distance, with
    a band from the 10th to the 90th percentile of the directions, one color per run. A
    curve that stays low further out is a flatter minimum. The table gives each run's
    loss at the minimum and its *reach*, how far the weights can move before the loss
    rises by 0.1. The 3D view shows one run's directions as spokes around the minimum:
    each spoke is the loss along one random direction, so a sharp minimum is a narrow,
    steep funnel and a flat one a wide bowl. The angle between spokes means nothing.

    Every run is measured along the same directions (the same `:seed`), so the curves
    compare. They compare best between runs of the same model on the same data: for
    instance a large batch against a small one, which tends to end sharper.

    `measure/3` adds weights trained elsewhere. The widget needs every layer's weights
    in the epoch events (the default of `Tycho.Axon.attach/2`; from another node,
    `Tycho.Remote.follow/2` with `params: true`); a recording works too. A run whose
    epochs come without weights, or whose last weights give a loss that is not a
    number, is not drawn, and the widget says why. Nor is one stopped before the end of
    its first epoch: its only weights are the ones it started from.

    Each run is measured from its own weights: a training resumed from an epoch is
    measured where it ends. Two trainings with the same name at the same time would mix
    their weights, so the second is left out, and a line under the title says so.
    Epochs count from 1.

    Options: those of `Tycho.Sharpness.profile/2` (`:loss` is required; `:samples`
    defaults to 512), plus:
      * `:runs`: only these run names (default: every run);
      * `:run`: only this run;
      * `:id`: listener id (default `:tycho_sharpness`).

    Each run costs `directions × radii` forward passes over the samples (240 by
    default): under a second for a small network; for a dense network of 235,000
    weights on MNIST, about a second with EXLA and a minute without.
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "sharpness.js"

    alias Tycho.Sharpness

    @profile ~w(loss samples radii directions seed rise)a

    def new(model, x, y, opts) do
      Tycho.Args.options!(opts, @profile ++ ~w(runs run id)a, "Tycho.Kino.Sharpness.new/4")
      x = Tycho.Args.tensor!(x, "x")
      y = Tycho.Args.tensor!(y, "y")
      Tycho.Args.same_rows!(x, y)
      id = Keyword.get(opts, :id, :tycho_sharpness)
      only = Tycho.Kino.Assets.only!(opts, "Tycho.Kino.Sharpness.new/4")
      Sharpness.check!(opts)
      Tycho.Predict.check_input!(model, x)

      profile =
        opts
        |> Keyword.take(@profile)
        |> Keyword.merge(model: model, data: {x, y})
        |> Keyword.put_new(:samples, 512)

      # Built once: an Axon model is compiled here, not for every run.
      evaluate = Tycho.Landscape.evaluator(profile)

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          profile:
            profile |> Keyword.drop([:model, :data, :loss]) |> Keyword.put(:evaluate, evaluate),
          rise: Keyword.get(opts, :rise, 0.1)
        })

      Tycho.listen(
        id,
        fn _measurements, meta ->
          type = Map.get(meta, :type)
          run = label(Map.get(meta, :run))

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

    @doc """
    Measures `params` (a parameter map or an `Axon.ModelState`) under the name `run`, as
    if a run of that name had just ended.
    """
    def measure(widget, run, params) do
      params = Tycho.Landscape.data(params)

      unless is_map(params),
        do:
          raise(
            ArgumentError,
            "measure/3: params must be a map of weights or an Axon.ModelState, " <>
              "got: #{inspect(params)}"
          )

      Kino.JS.Live.cast(widget, {:measure, label(run), nil, params})
      widget
    end

    defp label(nil), do: "run"
    defp label(run), do: to_string(run)

    @impl true
    def init(opts, ctx) do
      {:ok,
       assign(ctx,
         profile: opts.profile,
         rise: opts.rise,
         last: %{},
         left: MapSet.new(),
         notes: [],
         queue: [],
         job: nil,
         progress: nil,
         results: [],
         order: [],
         error: nil
       )}
    end

    @impl true
    def handle_connect(ctx), do: {:ok, view(ctx), ctx}

    @impl true
    def handle_cast({:measure, run, epoch, params}, ctx),
      do: {:noreply, ctx |> seen(run) |> enqueue(run, epoch, params)}

    def handle_cast({{type, run, _, _} = event, pid}, ctx) do
      entry = ctx.assigns.last[run]
      left = MapSet.member?(ctx.assigns.left, {run, pid})

      cond do
        # One left out stays out until it starts again.
        left and type != :start ->
          {:noreply, ctx}

        # Another training of the same name is still on: these weights are not its own.
        entry != nil and not entry.done and entry.pid != pid and alive?(entry.pid) ->
          {:noreply, leave(ctx, run, pid)}

        true ->
          ctx = assign(ctx, left: MapSet.delete(ctx.assigns.left, {run, pid}))
          {:noreply, handle(event, pid, seen(ctx, run))}
      end
    end

    def handle_cast(_other, ctx), do: {:noreply, ctx}

    # The weights a training starts from are those of the epoch before, when it goes on
    # from one.
    defp handle({:start, run, epoch, params}, pid, ctx) do
      epoch = if Tycho.Kino.Follow.goes_on?(%{epoch: epoch}), do: epoch - 1

      put_last(ctx, run, %{pid: pid, epoch: epoch, params: params, done: false})
    end

    # An epoch without weights leaves nothing to measure: not those of an earlier one.
    defp handle({:epoch, run, epoch, params}, pid, ctx),
      do: put_last(ctx, run, %{pid: pid, epoch: epoch, params: params, done: false})

    defp handle({:done, run, _epoch, _params}, _pid, ctx) do
      case ctx.assigns.last[run] do
        # The weights it started from are not where it ended.
        %{params: params, epoch: nil} = entry when params != nil ->
          ctx
          |> put_last(run, %{entry | done: true})
          |> failed("#{run} ended before the end of its first epoch")

        %{params: params, epoch: epoch} = entry when params != nil ->
          ctx
          |> put_last(run, %{entry | done: true})
          |> enqueue(run, epoch, params)

        entry ->
          ctx = if entry, do: put_last(ctx, run, %{entry | done: true}), else: ctx
          failed(ctx, "#{run} ended without weights in its epoch events")
      end
    end

    # The order the runs came in gives each its color, as in Tycho.Kino.Compare.
    defp seen(ctx, run) do
      if run in ctx.assigns.order, do: ctx, else: assign(ctx, order: ctx.assigns.order ++ [run])
    end

    defp put_last(ctx, run, entry), do: assign(ctx, last: Map.put(ctx.assigns.last, run, entry))

    defp leave(ctx, run, pid) do
      ctx = assign(ctx, left: MapSet.put(ctx.assigns.left, {run, pid}))

      note =
        "#{run} trains twice at the same time, and the second is not measured: " <>
          "give each training its own run: name."

      if note in ctx.assigns.notes,
        do: ctx,
        else: broadcast(assign(ctx, notes: ctx.assigns.notes ++ [note]))
    end

    defp alive?(pid) when node(pid) == node(), do: Process.alive?(pid)
    defp alive?(_pid), do: true

    defp enqueue(ctx, run, epoch, params) do
      ctx = assign(ctx, queue: ctx.assigns.queue ++ [{run, epoch, params}])
      ctx = if ctx.assigns.job, do: ctx, else: next(ctx)
      broadcast(ctx)
    end

    defp next(%{assigns: %{queue: []}} = ctx), do: assign(ctx, job: nil, progress: nil)

    defp next(ctx) do
      [{run, epoch, params} | rest] = ctx.assigns.queue
      me = self()
      opts = Keyword.put(ctx.assigns.profile, :on_progress, &send(me, {:progress, &1, &2}))

      {_pid, ref} =
        spawn_monitor(fn ->
          result =
            try do
              {:done, Sharpness.profile(params, opts)}
            rescue
              e -> {:failed, Exception.message(e)}
            end

          exit(result)
        end)

      assign(ctx, queue: rest, job: %{ref: ref, run: run, epoch: epoch}, progress: {0, 1})
    end

    @impl true
    def handle_info({:progress, done, total}, ctx) do
      ctx = assign(ctx, progress: {done, total})

      broadcast_event(ctx, "progress", %{
        run: ctx.assigns.job && ctx.assigns.job.run,
        done: done,
        total: total
      })

      {:noreply, ctx}
    end

    def handle_info(
          {:DOWN, ref, :process, _pid, reason},
          %{assigns: %{job: %{ref: ref} = job}} = ctx
        ) do
      ctx =
        case reason do
          {:done, %{base: nil}} ->
            at = if job.epoch, do: " (epoch #{job.epoch + 1})", else: ""
            results = Enum.reject(ctx.assigns.results, &(&1.run == job.run))

            ctx
            |> assign(results: results)
            |> failed("#{job.run}: the loss at its last weights#{at} is not a number")

          {:done, profile} ->
            result = Map.merge(profile, %{run: job.run, epoch: job.epoch})
            results = Enum.reject(ctx.assigns.results, &(&1.run == job.run)) ++ [result]
            assign(ctx, results: results, error: nil)

          {:failed, message} ->
            failed(ctx, "#{job.run}: #{message}")

          reason ->
            failed(ctx, "#{job.run}: #{Exception.format_exit(reason)}")
        end

      {:noreply, ctx |> next() |> broadcast()}
    end

    def handle_info(_message, ctx), do: {:noreply, ctx}

    defp failed(ctx, message) do
      ctx = assign(ctx, error: message)
      broadcast(ctx)
    end

    defp broadcast(ctx) do
      broadcast_event(ctx, "state", view(ctx))
      ctx
    end

    defp view(ctx) do
      a = ctx.assigns

      %{
        results: Enum.map(a.results, &client/1),
        order: a.order,
        rise: a.rise,
        computing: a.job && a.job.run,
        progress: a.progress && Tuple.to_list(a.progress),
        queued: Enum.map(a.queue, &elem(&1, 0)),
        error: a.error,
        notes: a.notes
      }
    end

    defp client(r) do
      Map.take(r, [:run, :epoch, :base, :radii, :median, :low, :high, :reach, :directions])
    end
  end
end
