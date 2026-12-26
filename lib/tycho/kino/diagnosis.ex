if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Diagnosis do
    @moduledoc """
    Everything the analyses of a training found, in one list, most serious first
    (`Tycho.Diagnosis`), live.

        Tycho.Kino.Diagnosis.new(run: "adam")

    It reads the training's events itself for the health checks (`Tycho.Health`) and
    the timing (`Tycho.Performance`), and gathers what the other analyses report:
    `Tycho.Kino.Calibration`, `Tycho.Kino.Regression`, `Tycho.Kino.Forecast`,
    `Tycho.Kino.Labels`, `Tycho.Kino.Anomaly`, `Tycho.Kino.Slices`, their trackers, and whatever calls `Tycho.Diagnosis.report/3`. Each finding says where it
    comes from, as of which epoch, and which widget shows it.

    With `:on`, findings act on the training when they appear: keep a checkpoint, lower
    the learning rate, stop, break at the end of the epoch, ask a what-if (see
    `Tycho.Diagnosis.act/2`):

        Tycho.Kino.Diagnosis.new(run: "adam", on: %{"overfitting" => :break, "nan" => :stop})

    The widget is one diagnosis: it follows one training at a time, and says which one it
    leaves out. Give it `run:` to pick one when several train at once (a base and its
    forks), or act on all of them with `Tycho.Diagnosis.act/2`, which diagnoses each on its
    own.

    Options: `:run` (only follow this run), `:on`, `:id` (listener id, default
    `:tycho_diagnosis`), and `:loss`, `:batch_size` as in `Tycho.Diagnosis.new/1`.
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "diagnosis.js"

    alias Tycho.Diagnosis
    alias Tycho.Kino.{Follow, Relay}

    @flush 300
    # Reports kept for a training that has not started: a search may check many.
    @ahead 50

    def new(opts \\ []) do
      Tycho.Args.options!(
        opts,
        ~w(run id loss batch_size on)a,
        "Tycho.Kino.Diagnosis.new/1"
      )

      id = Keyword.get(opts, :id, :tycho_diagnosis)
      on = Diagnosis.actions!(Keyword.get(opts, :on, %{}))
      scale = Relay.scale()

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          state: Diagnosis.new(Keyword.take(opts, [:loss, :batch_size])),
          run: opts[:run],
          on: on,
          scale: scale
        })

      Tycho.listen(
        id,
        fn measurements, meta ->
          type = meta[:type]
          # With actions, the training waits for the decision on its epoch, and on the
          # findings it reports itself (see Breakpoints in Tycho.Diagnosis.act/2).
          wait? = on != %{} and (type == :epoch or (type == :findings and meta[:wait] == true))

          cond do
            wait? ->
              try do
                event = {:event, measurements, Relay.load(scale, meta), self()}
                Kino.JS.Live.call(widget, event, 5_000)
              catch
                :exit, _ -> :ok
              end

            type in [:start, :step, :epoch, :samples, :findings, :done] or
                (type == :predictions and is_map(meta[:predictions][:inputs])) ->
              Kino.JS.Live.cast(widget, {:event, measurements, Relay.load(scale, meta), self()})

            true ->
              :ok
          end
        end,
        Tycho.Kino.Assets.listening(widget, opts)
      )

      widget
    end

    @impl true
    def init(opts, ctx) do
      {:ok,
       assign(ctx,
         state: opts.state,
         fresh: opts.state,
         follow: Follow.new(),
         left: nil,
         ahead: [],
         run: opts.run,
         on: opts.on,
         scale: opts.scale,
         acted: MapSet.new(),
         scheduled: false
       )}
    end

    @impl true
    def handle_connect(ctx) do
      {:ok, payload(ctx.assigns), ctx}
    end

    @impl true
    def handle_cast({:event, measurements, meta, pid}, ctx) do
      {:noreply, handled(ctx, measurements, meta, pid)}
    end

    @impl true
    def handle_call({:event, measurements, meta, pid}, _from, ctx) do
      {:reply, :ok, handled(ctx, measurements, meta, pid)}
    end

    defp handled(ctx, measurements, meta, pid) do
      ctx = follow(ctx, measurements, meta, pid)
      Relay.unload(ctx.assigns.scale, meta)
      ctx
    end

    # What is reported of no epoch (the check of the data) comes before the training it is of,
    # or while another is shown: it is kept for the start of its own.
    defp follow(ctx, measurements, %{type: :findings} = meta, pid) do
      %{follow: follow} = ctx.assigns
      ctx = if meta[:epoch] == nil, do: keep_ahead(ctx, measurements, meta), else: ctx

      # Before any training is followed, or of none in particular: taken as it is.
      if follow.pid == nil or (meta[:run] == nil and meta[:epoch] == nil),
        do: act(ctx, measurements, meta),
        else: followed(ctx, measurements, meta, pid)
    end

    defp follow(ctx, measurements, meta, pid), do: followed(ctx, measurements, meta, pid)

    defp followed(ctx, measurements, meta, pid) do
      case Follow.event(ctx.assigns.follow, meta, pid) do
        {:leave, follow, nil} ->
          assign(ctx, follow: follow)

        {:leave, follow, name} ->
          ctx
          |> assign(follow: follow, left: Follow.left_out(name, follow))
          |> schedule()

        {:keep, follow} ->
          ctx |> assign(follow: follow) |> act(measurements, meta)

        # Another training starts over. Of the same one, going on from an epoch, the health
        # checks go on.
        {how, follow} ->
          state = restart(ctx.assigns, meta[:run])

          state =
            if how == :goes_on,
              do: Map.merge(state, Map.take(ctx.assigns.state, [:health, :run])),
              else: state

          ctx
          |> assign(follow: follow, left: nil, state: state)
          |> assign(acted: MapSet.new())
          |> act(measurements, meta)
      end
    end

    # The latest of each reporter, the newest first.
    defp keep_ahead(ctx, measurements, meta) do
      key = &{&1[:run], to_string(Map.get(&1, :source, "other")), &1[:key]}
      others = Enum.reject(ctx.assigns.ahead, fn {_, m} -> key.(m) == key.(meta) end)
      assign(ctx, ahead: Enum.take([{measurements, meta} | others], @ahead))
    end

    # A diagnosis with nothing but what was reported of `run`, or of none, before it started.
    defp restart(a, run) do
      for {measurements, meta} <- Enum.reverse(a.ahead),
          meta[:run] in [nil, run],
          reduce: a.fresh do
        state -> Diagnosis.observe(state, measurements, meta)
      end
    end

    defp act(ctx, _measurements, %{type: :done}), do: ctx

    defp act(ctx, measurements, meta) do
      a = ctx.assigns

      {state, acted} =
        Diagnosis.step_acting(a.state, a.acted, a.on, a.run || meta[:run], measurements, meta)

      ctx |> assign(state: state, acted: acted) |> schedule()
    end

    @impl true
    def handle_info(:flush, ctx) do
      broadcast_event(ctx, "update", payload(ctx.assigns))
      {:noreply, assign(ctx, scheduled: false)}
    end

    def handle_info(_msg, ctx), do: {:noreply, ctx}

    defp schedule(%{assigns: %{scheduled: true}} = ctx), do: ctx

    defp schedule(ctx) do
      Process.send_after(self(), :flush, @flush)
      assign(ctx, scheduled: true)
    end

    defp payload(a) do
      summary = Diagnosis.summary(a.state)

      %{
        run: a.run && to_string(a.run),
        left: a.left,
        headline: summary.headline,
        counts: summary.counts,
        epoch: summary.epoch,
        findings:
          Enum.map(summary.findings, fn f ->
            %{f | widget: f.widget && inspect(f.widget)} |> Map.drop([:since])
          end)
      }
    end
  end
end
