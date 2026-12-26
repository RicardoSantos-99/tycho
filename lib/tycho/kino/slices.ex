if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Slices do
    @moduledoc """
    For whom does the model fail, live: the error on groups of examples, epoch by
    epoch, and the slices where the errors concentrate (`Tycho.Slices`).

        Tycho.Kino.Slices.new(model, x_val, y_val,
          by: [:class, {:feature, "income"}],
          features: feature_names
        )

    * **The error by group** at the epoch shown: a bar per group with its uncertainty
      (± two standard errors), and the average as a dashed line. With `:group` (rows that
      go together: the positions of a game, the visits of a patient) it is the
      uncertainty over those, not over rows.
    * **The error by epoch** of each group, and the average dashed: a group that climbs
      while the average falls pays for the improvement.
    * **Slices found**: where the errors concentrate, in words, without being told the
      groups, searched again as the training goes; their error by epoch, from the start.
    * The **findings** in words, which go to `Tycho.Diagnosis` too.

    A selector picks the grouping (each of `:by`, and the slices found); an epoch slider
    and ▶ replay the training. It needs the weights in the epoch events (the default of
    `Tycho.Axon.attach/2`); a new run (`:start` event) starts over. It follows one training at
    a time, and says which one it leaves out.

    Options: those of `Tycho.Slices`, and `:run` (only follow this run), `:id`
    (listener id, default `:tycho_slices`).
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Sent
    use Tycho.Kino.Assets, "slices.js"

    alias Tycho.Kino.Follow
    alias Tycho.Slices

    @flush 250

    @doc """
    The widget without the model or the data: it draws the predictions that a training sends
    by itself, from Python (`run.predictions`) or with `Tycho.Predictions.emit/3`. Options:
    `:by`, `:features`, `:categories`, `:text`, `:classes`, `:discover`, `:error`, `:metric`,
    `:min_size`, `:top`, `:inverse`, `:run` and `:id`, as in `new/4`.
    """
    def new(opts) when is_list(opts) do
      Tycho.Args.options!(
        opts,
        ~w(by features categories text classes discover error metric min_size top inverse run id)a,
        "Tycho.Kino.Slices.new/1"
      )

      Tycho.Kino.Sent.widget(__MODULE__, :any, opts, :tycho_slices, true)
    end

    @doc """
    The predictions of `model` for the rows of `x`, with the weights of each epoch: see the
    moduledoc.
    """
    def new(model, x, y, opts \\ []) do
      Tycho.Args.options!(
        opts,
        ~w(by features categories text classes task discover group confirm error metric min_size top
           output inverse samples run id)a,
        "Tycho.Kino.Slices.new/4"
      )

      id = Keyword.get(opts, :id, :tycho_slices)
      widget = Kino.JS.Live.new(__MODULE__, setup(model, x, y, opts))
      relay = Tycho.Kino.Relay.start(widget)

      Tycho.listen(
        id,
        fn _measurements, meta ->
          case meta do
            %{type: :start} ->
              Tycho.Kino.Relay.cast(relay, {:event, brief(meta), self(), nil})

            %{type: :epoch} ->
              message = {:event, brief(meta), self(), meta[:params]}
              Tycho.Kino.Relay.cast(relay, message, {:epoch, meta[:run], self()})

            %{type: :done} ->
              Tycho.Kino.Relay.cast(relay, {:event, brief(meta), self(), nil})
              Tycho.Kino.Relay.finish(relay)

            _ ->
              :ok
          end
        end,
        Tycho.Kino.Assets.listening(widget, opts)
      )

      widget
    end

    @doc false
    def setup(model, x, y, opts) do
      model =
        if is_map(model) and not is_struct(model), do: Tycho.Topology.from(model), else: model

      {setup, xs} = Slices.prepare!(model, x, y, opts, "Tycho.Kino.Slices")
      id = Keyword.get(opts, :id, :tycho_slices)

      %{
        setup: setup,
        x: xs,
        id: id,
        predict: Slices.predictor(model, setup, opts)
      }
    end

    @impl true
    def init(opts, ctx) do
      {:ok,
       assign(ctx,
         setup: opts.setup,
         x: opts.x,
         id: opts.id,
         predict: opts.predict,
         run: nil,
         follow: Follow.new(),
         left: nil,
         ended: nil,
         entries: [],
         last: nil,
         views: [],
         pending: [],
         found: [],
         findings: [],
         scheduled: false,
         error: nil
       )}
    end

    @impl true
    def handle_connect(ctx) do
      a = ctx.assigns
      s = a.setup

      {:ok,
       %{
         n: s.n,
         task: s.task,
         metric: s.metric,
         rate: s.rate?,
         searched: s.searched,
         why_not: s.why_not,
         conditions: length(s.candidates),
         pairs: s.pairs,
         group: Slices.group(s),
         confirm: s.confirm && length(s.confirm.rows),
         groupings: Enum.map(s.groupings, &Map.take(&1, [:name, :labels, :counts, :units])),
         epochs: Enum.reverse(a.views),
         found: a.found,
         findings: a.findings,
         error: a.error,
         left: a.left,
         ended: a.ended
       }, ctx}
    end

    @impl true
    def handle_cast({:event, meta, pid, params}, ctx) do
      case Follow.event(ctx.assigns.follow, meta, pid) do
        {:leave, follow, nil} ->
          {:noreply, assign(ctx, follow: follow)}

        {:leave, follow, name} ->
          left = Follow.left_out(name, follow)
          broadcast_event(ctx, "left", %{text: left})
          {:noreply, assign(ctx, follow: follow, left: left)}

        {:keep, follow} ->
          ctx = ctx |> assign(follow: follow) |> Follow.ended(meta, ctx.assigns.entries == [])
          {:noreply, epoch(ctx, meta, params)}

        # Another training, or the same one going on from an epoch: it starts over.
        {_clear_or_goes_on, follow} ->
          broadcast_event(ctx, "reset", %{})

          ctx =
            assign(ctx,
              follow: follow,
              left: nil,
              ended: nil,
              entries: [],
              last: nil,
              views: [],
              pending: [],
              found: [],
              findings: [],
              error: nil
            )

          {:noreply, epoch(ctx, meta, params)}
      end
    end

    # The run ended: what is not out yet goes now.
    def handle_cast({:finish, ref}, ctx) do
      ctx = flush(ctx)
      Tycho.Kino.Relay.finished(ref)
      {:noreply, ctx}
    end

    defp epoch(ctx, %{type: :epoch} = meta, params) when params != nil do
      {epoch, run} = {meta[:epoch], meta[:run]}
      a = ctx.assigns
      errors = params |> a.predict.(a.x) |> Slices.measure(a.setup)
      obs = errors |> Slices.observe(a.setup) |> Map.put(:epoch, epoch)
      view = view(obs)

      ctx =
        assign(ctx,
          entries: [{obs, Slices.pack(errors)} | a.entries],
          last: errors,
          views: [view | a.views],
          pending: [view | a.pending],
          run: run,
          error: nil
        )

      schedule(ctx)
    rescue
      e ->
        message = Exception.message(e)
        broadcast_event(ctx, "error", %{message: message})
        assign(ctx, error: message)
    end

    defp epoch(ctx, _meta, _params), do: ctx

    defp brief(meta), do: Map.take(meta, [:type, :run, :epoch])

    @impl true
    def handle_info(:flush, ctx), do: {:noreply, ctx |> flush() |> assign(scheduled: false)}

    def handle_info(_msg, ctx), do: {:noreply, ctx}

    defp flush(%{assigns: %{pending: []}} = ctx), do: ctx

    defp flush(ctx) do
      a = ctx.assigns
      entries = Enum.reverse(a.entries)
      by_epoch = for {obs, packed} <- entries, do: {obs.epoch, packed}

      found =
        (a.last || [])
        |> Slices.discover(a.setup)
        |> Enum.map(fn s ->
          s
          |> Map.put(:history, Slices.history(s, a.setup, by_epoch))
          |> Map.update!(:rows, &Enum.take(&1, 50))
          |> Map.update!(:confirm, &(&1 && Map.delete(&1, :rows)))
        end)

      findings =
        entries |> Enum.map(&elem(&1, 0)) |> Slices.analyze(a.setup, found) |> Map.get(:findings)

      Tycho.Diagnosis.report(:slices, findings,
        run: a.run,
        epoch: elem(List.last(entries), 0).epoch,
        key: a.id
      )

      # (An epoch may have failed since: its message stays.)
      broadcast_event(ctx, "update", %{
        epochs: Enum.reverse(a.pending),
        found: found,
        findings: findings,
        error: ctx.assigns.error
      })

      assign(ctx, pending: [], found: found, findings: findings)
    end

    defp schedule(%{assigns: %{scheduled: true}} = ctx), do: ctx

    defp schedule(ctx) do
      Process.send_after(self(), :flush, @flush)
      assign(ctx, scheduled: true)
    end

    # What the browser draws of an epoch: the error overall and, per grouping, each
    # group's [error, standard error] (nil for an empty group; the standard error nil
    # when all its rows go together).
    defp view(obs) do
      %{
        epoch: obs.epoch,
        error: obs.error,
        # Some errors are negative: the bars go to both sides of 0.
        signed: obs.error != nil and Slices.signed?(obs.error, obs.typical),
        groups:
          for {g, uncertainty} <- Enum.zip(obs.groups, obs.uncertainty) do
            g &&
              Enum.zip_with(g, uncertainty, fn
                nil, _ -> nil
                [_, mean, _], [se, _] -> [mean, se]
              end)
          end
      }
    end
  end
end
