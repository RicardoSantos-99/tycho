if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Performance do
    @moduledoc """
    Where the time of a training goes, live: the steps themselves, waiting for data
    between them, Tycho's own events, and the work after each epoch (validation,
    gradients, copying the weights); steps (and samples) per second, the memory (of the BEAM;
    in Python, of the GPU or the process), and what is slowing the training down. See `Tycho.Performance`.

        Tycho.Kino.Performance.new(batch_size: 64)

    Needs the timing of `Tycho.Axon.attach/2` (on by default) or of `Tycho.Loop` (which times
    its steps with `Tycho.Loop.step/2`, and the wait for data apart with `data/2`), or a
    training in Python, whose batches `run.data(loader)` tells from its steps. A new run (`:start` event)
    starts over. It follows one training at a time, and says which one it leaves out: give
    it `run:` to pick one when several train at once (`Tycho.Fork`).

    Options:
      * `:batch_size`: to show samples per second;
      * `:run`: only watch the run with this name;
      * `:id`: listener id (default `:tycho_performance`).
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "performance.js"

    alias Tycho.Kino.Follow
    alias Tycho.Performance

    @refresh 300

    @doc "See the moduledoc."
    def new(opts \\ []) do
      Tycho.Args.options!(opts, ~w(batch_size run id)a, "Tycho.Kino.Performance.new/1")

      widget =
        Kino.JS.Live.new(__MODULE__, %{perf: Performance.new(Keyword.take(opts, [:batch_size]))})

      Tycho.listen(
        Keyword.get(opts, :id, :tycho_performance),
        fn _measurements, meta ->
          if Map.get(meta, :type) in [:start, :step, :epoch, :done] or
               match?(%{type: :findings, source: :performance}, meta) do
            Kino.JS.Live.cast(widget, {:event, Map.drop(meta, [:params, :gradients]), self()})
          end

          :ok
        end,
        Tycho.Kino.Assets.listening(widget, opts)
      )

      widget
    end

    @impl true
    def init(%{perf: perf}, ctx) do
      {:ok,
       assign(ctx,
         perf: perf,
         fresh: perf,
         status: "waiting",
         pending: false,
         untimed: false,
         follow: Follow.new(),
         left: nil
       )}
    end

    @impl true
    def handle_connect(ctx), do: {:ok, view(ctx.assigns), ctx}

    @impl true
    def handle_cast({:event, meta, pid}, ctx) do
      case Follow.event(ctx.assigns.follow, meta, pid) do
        {:leave, follow, nil} ->
          {:noreply, assign(ctx, follow: follow)}

        {:leave, follow, name} ->
          {:noreply,
           ctx |> assign(follow: follow, left: Follow.left_out(name, follow)) |> flush()}

        {:keep, follow} ->
          {:noreply, ctx |> assign(follow: follow) |> observe(meta)}

        # Another training, or the same one going on from an epoch: it starts over.
        {_clear_or_goes_on, follow} ->
          ctx = assign(ctx, follow: follow, left: nil, perf: ctx.assigns.fresh, untimed: false)
          {:noreply, observe(ctx, meta)}
      end
    end

    # What the training waited for the widgets, said after its end.
    defp observe(ctx, %{type: :findings} = meta),
      do: ctx |> assign(perf: Performance.observe(ctx.assigns.perf, meta)) |> flush()

    defp observe(ctx, meta) do
      status = if meta.type == :done, do: "done", else: "running"

      # Steps that carry no timing: Tycho.Axon.attach/2 given timing: false, an older Python
      # package, events of one's own.
      untimed =
        case meta.type do
          :start -> false
          :step -> ctx.assigns.untimed or not is_map(meta[:timing])
          _ -> ctx.assigns.untimed
        end

      ctx =
        assign(ctx,
          perf: Performance.observe(ctx.assigns.perf, meta),
          status: status,
          untimed: untimed
        )

      # Steps can come fast: the browser is updated a few times a second at most.
      ctx =
        cond do
          meta.type in [:start, :done, :epoch] ->
            flush(ctx)

          ctx.assigns.pending ->
            ctx

          true ->
            Process.send_after(self(), :flush, @refresh)
            assign(ctx, pending: true)
        end

      ctx
    end

    @impl true
    def handle_info(:flush, ctx), do: {:noreply, flush(ctx)}

    defp flush(ctx) do
      broadcast_event(ctx, "state", view(ctx.assigns))
      assign(ctx, pending: false)
    end

    defp view(%{perf: perf, status: status} = assigns) do
      %{
        status: status,
        left: assigns.left,
        untimed: assigns.untimed,
        batch_size: perf.batch_size,
        python: perf.language == "python",
        summary: Performance.summary(perf),
        intervals:
          Enum.map(
            perf.intervals,
            &Map.take(&1, [:step, :epoch, :steps, :compute, :data, :overhead, :widgets])
          ),
        epochs: perf.epochs
      }
    end
  end
end
