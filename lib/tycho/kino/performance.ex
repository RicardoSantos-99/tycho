if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Performance do
    @moduledoc """
    Where the time of a training goes, live: the steps themselves, waiting for data
    between them, Tycho's own events, and the work after each epoch (validation,
    gradients, copying the weights); steps (and samples) per second, the memory of the
    BEAM, and what is slowing the training down. See `Tycho.Performance`.

        Tycho.Kino.Performance.new(batch_size: 64)

    Needs the timing of `Tycho.Axon.attach/2` (on by default). A new run (`:start` event)
    starts over, so give it `run:` when several runs train at once (`Tycho.Fork`): with
    the events of all of them, each figure is from the last one to report, and the widget
    says so.

    Options:
      * `:batch_size`: to show samples per second;
      * `:run`: only watch the run with this name;
      * `:id`: listener id (default `:tycho_performance`).
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "performance.js"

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
          if Map.get(meta, :type) in [:start, :step, :epoch, :done] do
            Kino.JS.Live.cast(widget, {:event, Map.drop(meta, [:params, :gradients])})
          end

          :ok
        end,
        Tycho.Kino.Assets.listening(widget, opts)
      )

      widget
    end

    @impl true
    def init(%{perf: perf}, ctx),
      do: {:ok, assign(ctx, perf: perf, status: "waiting", pending: false, untimed: false)}

    @impl true
    def handle_connect(ctx), do: {:ok, view(ctx.assigns), ctx}

    @impl true
    def handle_cast({:event, meta}, ctx) do
      # Another run may still train after one is done.
      status = if meta.type == :done, do: "done", else: "running"

      # Steps that carry no timing: Tycho.Axon.attach/2 given timing: false, a Tycho.Loop,
      # the Python package, events of one's own.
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

      {:noreply, ctx}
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
        untimed: assigns.untimed,
        batch_size: perf.batch_size,
        summary: Performance.summary(perf),
        intervals:
          Enum.map(
            perf.intervals,
            &Map.take(&1, [:step, :epoch, :steps, :compute, :data, :overhead])
          ),
        epochs: perf.epochs
      }
    end
  end
end
