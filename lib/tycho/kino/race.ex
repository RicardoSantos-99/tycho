if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Race do
    @moduledoc """
    An optimizer race, drawn: one ball per optimizer rolling down a 2D function, as a map
    (colors and contour lines) or in 3D, with play and a step slider. See
    `Tycho.Race` for the functions, the optimizers and how a run is judged.

    > #### Experimental {: .warning}
    >
    > Its functions and options may still change in a 0.x version.

        Tycho.Kino.Race.new(:rosenbrock, sgd: 1.0e-3, momentum: 1.0e-3, adam: 0.05)

    It is a playground: click the map to start everyone from another point, move an
    optimizer's learning-rate slider, or switch the function (when it is a built-in one).
    Each change runs the race again on the server.

    The scoreboard follows the animation: who reached a minimum and at which step, who
    diverged, and, at the end, who got stuck (in a local minimum or at a saddle) and who
    is still moving.

    Options: `:start`, `:steps` and `:tolerance`, as in `Tycho.Race.run/3`.
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "race.js"

    alias Tycho.Race

    @resolution 71

    def new(function, optimizers, opts \\ []) do
      Tycho.Args.options!(opts, ~w(start steps tolerance)a, "Tycho.Kino.Race.new/3")
      f = Race.resolve(function)
      {start, steps, tolerance} = Race.settings!(f, opts)
      # lr0: the learning rate given, the middle of its slider.
      list = optimizers |> Race.optimizers() |> Enum.map(&Map.put(&1, :lr0, &1.learning_rate))

      Kino.JS.Live.new(__MODULE__, %{
        function: function,
        choices: if(is_atom(function), do: Race.functions(), else: []),
        f: f,
        optimizers: list,
        start: start,
        steps: steps,
        tolerance: tolerance
      })
    end

    @impl true
    def init(opts, ctx) do
      ctx = assign(ctx, Map.merge(opts, %{race: nil, surface: nil, computing: nil, error: nil}))
      {:ok, compute(ctx, true)}
    end

    @impl true
    def handle_connect(ctx), do: {:ok, payload(ctx.assigns), ctx}

    @impl true
    def handle_event("start", %{"x" => x, "y" => y}, ctx) when is_number(x) and is_number(y) do
      {:noreply, ctx |> assign(start: {x * 1.0, y * 1.0}) |> compute(false)}
    end

    # By its place in the list: two optimizers can have the same name.
    def handle_event("lr", %{"i" => i, "lr" => lr}, ctx)
        when is_integer(i) and i >= 0 and is_number(lr) and lr > 0 do
      case Enum.at(ctx.assigns.optimizers, i) do
        nil ->
          {:noreply, ctx}

        _ ->
          list = List.update_at(ctx.assigns.optimizers, i, &%{&1 | learning_rate: lr * 1.0})
          {:noreply, ctx |> assign(optimizers: list) |> compute(false)}
      end
    end

    def handle_event("function", %{"name" => name}, ctx) do
      case Enum.find(ctx.assigns.choices, &(Atom.to_string(&1) == name)) do
        nil ->
          {:noreply, ctx}

        atom ->
          f = Race.resolve(atom)
          ctx = assign(ctx, function: atom, f: f, start: f.start)
          {:noreply, compute(ctx, true)}
      end
    end

    def handle_event(_, _, ctx), do: {:noreply, ctx}

    @impl true
    def handle_info({:computed, ref, outcome}, %{assigns: %{computing: ref}} = ctx) do
      ctx =
        case outcome do
          {:ok, race, surface} ->
            assign(ctx, race: race, surface: surface || ctx.assigns.surface, error: nil)

          {:error, message} ->
            assign(ctx, error: message)
        end

      ctx = assign(ctx, computing: nil)
      broadcast_event(ctx, "race", payload(ctx.assigns))
      {:noreply, ctx}
    end

    def handle_info(_, ctx), do: {:noreply, ctx}

    # The race runs in a task: the widget keeps answering while it does, and only the
    # latest request counts.
    defp compute(ctx, surface?) do
      ref = make_ref()
      me = self()
      %{f: f, optimizers: list, start: start, steps: steps, tolerance: tol} = ctx.assigns

      Task.start(fn ->
        outcome =
          try do
            runs = Enum.map(list, &Race.race(f, &1, start, steps, tol))

            race = %{
              function: Race.describe(f),
              start: start,
              steps: steps,
              runs: runs
            }

            {:ok, race, if(surface?, do: Race.surface(f, @resolution))}
          rescue
            e -> {:error, Exception.message(e)}
          end

        send(me, {:computed, ref, outcome})
      end)

      broadcast_event(ctx, "computing", %{})
      assign(ctx, computing: ref, surface: if(surface?, do: nil, else: ctx.assigns.surface))
    end

    defp payload(a) do
      %{
        choices: Enum.map(a.choices, &Atom.to_string/1),
        function: if(is_atom(a.function), do: Atom.to_string(a.function)),
        computing: a.computing != nil,
        error: a.error,
        surface: a.surface,
        race: a.race && client_race(a.race, a.optimizers, a.f)
      }
    end

    defp client_race(race, optimizers, fun) do
      f = race.function
      {x0, x1} = f.x
      {y0, y1} = f.y

      %{
        name: f.name,
        x: [x0, x1],
        y: [y0, y1],
        minima: Enum.map(f.minima, fn {x, y} -> [x, y, height(fun, x, y)] end),
        log: f.log,
        start: Tuple.to_list(race.start),
        steps: race.steps,
        runs:
          for {r, o} <- Enum.zip(race.runs, optimizers) do
            %{
              name: r.name,
              lr: r.learning_rate,
              lr0: o.lr0,
              status: Atom.to_string(r.status),
              at: r.at,
              kind: r.kind && Atom.to_string(r.kind),
              points: Enum.map(r.points, fn p -> Enum.map(p, &round5/1) end)
            }
          end
      }
    end

    defp height(f, x, y) do
      case Nx.to_number(f.fun.(Nx.tensor(x, type: :f32), Nx.tensor(y, type: :f32))) do
        v when is_number(v) -> v * 1.0
        _ -> nil
      end
    end

    defp round5(v) when is_float(v), do: Float.round(v, 5)
    defp round5(v), do: v
  end
end
