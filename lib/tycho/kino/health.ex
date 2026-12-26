if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Health do
    @moduledoc """
    A panel of training problems, as they appear: NaN, divergence, spikes, a noisy loss,
    plateau, overfitting, exploding or vanishing gradients, dead ReLUs, updates that are
    too big, layers that stopped changing. Each alert says when it started, what was seen
    and what to try. See `Tycho.Health` for the rules.

        Tycho.Kino.Health.new(model: model, inputs: x, halt_on: [:nan, :diverging])

    Gradient checks need `gradients:` in `Tycho.Axon.attach/2` or `Tycho.Loop.new/3`;
    overfitting needs `validation:`, or a `"validation_loss"` from the function of the loop; dead neurons need `:model` and `:inputs` here.

    Options:
      * `:model`, `:inputs`: an Axon model (or a topology) and what it takes, a tensor or the
        map of several inputs, to check dead ReLU neurons, and channels of convolutions. Give
        more than a few rows: on few of them, a neuron that rarely fires looks dead;
      * `:dead`: the share of a layer that must be dead for the warning (default 0.5); from
        half of that share there is a lighter note;
      * `:loss`: name of the loss measurement (default `"loss"`);
      * `:group`: how alerts name the layers of a large model: `:auto` (default: by
        block beyond 16 layers), `false` or a function (see `Tycho.Blocks`);
      * `:halt_on`: alert ids that stop the training (through `Tycho.Control`) as
        soon as they appear, e.g. `[:nan, :diverging, :exploding]`;
      * `:run`: only watch the run with this name. Without it, the panel follows one
        training at a time, and says which one it leaves out;
      * `:id`: listener id (default `:tycho_health`).
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "health.js"

    alias Tycho.Kino.{Follow, Relay}

    def new(opts \\ []) do
      Tycho.Args.options!(
        opts,
        ~w(model inputs dead loss group halt_on run id)a,
        "Tycho.Kino.Health.new/1"
      )

      id = Keyword.get(opts, :id, :tycho_health)
      halt_on = halt_on!(opts[:halt_on])
      scale = Relay.scale()

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          health: Tycho.Health.new(Keyword.take(opts, [:model, :inputs, :dead, :loss, :group])),
          halt_on: halt_on,
          scale: scale
        })

      Tycho.listen(
        id,
        fn measurements, meta ->
          if Map.get(meta, :type) in [:start, :step, :epoch, :samples, :done] do
            Kino.JS.Live.cast(widget, {:event, measurements, Relay.load(scale, meta), self()})
          end

          :ok
        end,
        Tycho.Kino.Assets.listening(widget, opts)
      )

      widget
    end

    # A name that is none of them would never stop anything, and not say it.
    defp halt_on!(ids) do
      ids = ids |> List.wrap() |> Enum.map(&to_string/1)

      case ids -- Tycho.Health.ids() do
        [] ->
          ids

        unknown ->
          raise ArgumentError,
                "halt_on: there is no alert called #{Enum.map_join(unknown, ", ", &inspect/1)}. " <>
                  "The alerts: #{Enum.join(Tycho.Health.ids(), ", ")}"
      end
    end

    @impl true
    def init(opts, ctx),
      do:
        {:ok,
         assign(ctx,
           health: opts.health,
           fresh: opts.health,
           halt_on: opts.halt_on,
           scale: opts.scale,
           halted: nil,
           follow: Follow.new(),
           left: nil
         )}

    @impl true
    def handle_connect(ctx), do: {:ok, view(ctx.assigns), ctx}

    @impl true
    def handle_cast({:event, measurements, meta, pid}, ctx) do
      done = take(ctx, measurements, meta, pid)
      Relay.unload(ctx.assigns.scale, meta)
      done
    end

    defp take(ctx, measurements, meta, pid) do
      case Follow.event(ctx.assigns.follow, meta, pid) do
        {:leave, follow, nil} ->
          {:noreply, assign(ctx, follow: follow)}

        {:leave, follow, name} ->
          ctx = assign(ctx, follow: follow, left: Follow.left_out(name, follow))
          broadcast_event(ctx, "state", view(ctx.assigns))
          {:noreply, ctx}

        {:keep, follow} ->
          {:noreply, ctx |> assign(follow: follow) |> observe(measurements, meta)}

        # Another training starts over; the same one, going on from an epoch, does not.
        {how, follow} ->
          health = if how == :goes_on, do: ctx.assigns.health, else: ctx.assigns.fresh

          health =
            if meta[:type] == :start and Follow.goes_on?(meta),
              do: Tycho.Health.goes_on(health, meta),
              else: health

          ctx = assign(ctx, follow: follow, left: nil, health: health, halted: nil)
          broadcast_event(ctx, "state", view(ctx.assigns))
          {:noreply, observe(ctx, measurements, meta)}
      end
    end

    defp observe(ctx, _measurements, %{type: :start}), do: ctx

    # Stopped between two of the counts sent: the last one.
    defp observe(ctx, _measurements, %{type: :done}) do
      broadcast_event(ctx, "state", view(ctx.assigns))
      ctx
    end

    defp observe(ctx, measurements, meta) do
      before = ctx.assigns.health.alerts
      health = Tycho.Health.observe(ctx.assigns.health, measurements, meta)
      ctx = assign(ctx, health: health) |> maybe_halt(meta)

      # Steps can come by the thousand: the count is sent every 25 of them, and always
      # at the first event and at the end of an epoch.
      if health.alerts != before or health.checks == 1 or rem(health.checks, 25) == 0 or
           Map.get(meta, :type) == :epoch do
        broadcast_event(ctx, "state", view(ctx.assigns))
      end

      ctx
    end

    defp maybe_halt(%{assigns: %{halted: nil, halt_on: [_ | _] = ids}} = ctx, meta) do
      case Enum.find(Tycho.Health.alerts(ctx.assigns.health), &(&1.active and &1.id in ids)) do
        nil ->
          ctx

        alert ->
          Tycho.Control.request(Map.get(meta, :run), :stop)
          assign(ctx, halted: "Training stopped because of: #{alert.title} (#{alert.since}).")
      end
    end

    defp maybe_halt(ctx, _), do: ctx

    defp view(assigns) do
      %{
        alerts:
          Enum.map(
            Tycho.Health.alerts(assigns.health),
            &Map.take(&1, [:id, :level, :title, :detail, :hint, :since, :last, :count, :active])
          ),
        not_looked: Tycho.Health.not_looked(assigns.health),
        checks: assigns.health.checks,
        halted: assigns.halted,
        left: assigns.left,
        # Which training it shows, when it followed others before (a recording replayed).
        run: assigns.follow.run,
        shown: Follow.shown(assigns.follow)
      }
    end
  end
end
