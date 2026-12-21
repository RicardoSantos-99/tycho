if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Generations do
    @moduledoc """
    The evolution of a population, generation by generation. Listens to the events of
    `Tycho.Genetic.generation/3`.

    > #### Experimental {: .warning}
    >
    > Its functions and options may still change in a 0.x version.

        Tycho.Kino.Generations.new()

      * **fitness**: every individual is a dot in its generation's column; the blue band
        goes from the first to the third quartile; the lines are the best (green), the
        mean (blue) and the worst (orange); the dashed line is the record so far;
      * **distribution**: on the right, the histogram of the generation under the mouse
        (or of the last one), on the same fitness axis;
      * **diversity**: the mean standard deviation of the genes. When it drops near zero
        the population has become copies of one individual and evolution stops exploring;
      * at the top, how many generations the record has not improved (stagnation).

    It follows one evolution: a generation that does not come after the last one shown
    (the same cell run again), or another run's, starts the panel over; another evolution
    running at the same time is left out, and the panel says so (`run:` picks which). One
    left out stays out until it starts over, even once the one shown ends.

    Options:
      * `:title`: panel title (default "Evolution");
      * `:range`: a fixed `{min, max}` for the fitness axis (default: automatic);
      * `:run`: only listen to the run with this name;
      * `:id`: listener id (default `:tycho_generations`).
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "generations.js"

    alias Tycho.Kino.Follow

    @max_history 2000
    @max_points 200

    def new(opts \\ []) do
      Tycho.Args.options!(opts, ~w(title range run id)a, "Tycho.Kino.Generations.new/1")
      id = Keyword.get(opts, :id, :tycho_generations)

      range =
        case Keyword.get(opts, :range) do
          nil -> nil
          {a, b} when is_number(a) and is_number(b) and a < b -> [a, b]
          r -> raise ArgumentError, ":range must be {min, max}, got: #{inspect(r)}"
        end

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          title: Keyword.get(opts, :title, "Evolution"),
          range: range
        })

      Tycho.listen(
        id,
        fn
          _measurements, %{type: :generation} = meta ->
            Kino.JS.Live.cast(widget, {:generation, summary(meta), Map.get(meta, :run), self()})

          _, _ ->
            :ok
        end,
        Tycho.Kino.Assets.listening(widget, opts)
      )

      widget
    end

    @doc false
    def summary(%{generation: g, fitness: fitness} = meta) do
      sorted = Enum.sort(fitness)
      n = length(sorted)
      q = fn p -> Enum.at(sorted, round(p * (n - 1))) end

      points =
        if n <= @max_points,
          do: sorted,
          else: for(i <- 0..(@max_points - 1), do: q.(i / (@max_points - 1)))

      %{
        g: g,
        n: n,
        best: List.last(sorted),
        worst: hd(sorted),
        mean: Enum.sum(sorted) / n,
        q1: q.(0.25),
        median: q.(0.5),
        q3: q.(0.75),
        div: Map.get(meta, :diversity),
        points: points
      }
    end

    @impl true
    def init(opts, ctx),
      do:
        {:ok, assign(ctx, opts: opts, history: [], follow: Follow.new(), left: nil, beside: %{})}

    @impl true
    def handle_connect(ctx) do
      a = ctx.assigns
      {:ok, %{opts: a.opts, history: Enum.reverse(a.history), left: a.left}, ctx}
    end

    @impl true
    def handle_cast({:generation, r, run, pid}, ctx) do
      a = ctx.assigns
      f = a.follow

      # An evolution has no start event: one starts with the first generation, another
      # run's, or one that does not come after the last shown. One left out goes on from
      # where it was: once the one shown ends, it is not taken up halfway.
      key = {pid, run}

      fresh =
        cond do
          f.pid == nil -> true
          Map.has_key?(a.beside, key) -> r.g <= a.beside[key]
          run != f.run or pid != f.pid -> true
          true -> match?([%{g: last} | _] when r.g <= last, a.history)
        end

      case Follow.event(f, %{run: run, type: if(fresh, do: :start, else: :step)}, pid) do
        {:leave, follow, nil} ->
          {:noreply, assign(ctx, follow: follow, beside: Map.put(a.beside, key, r.g))}

        {:leave, follow, name} ->
          left = Follow.left_out(name, follow)
          broadcast_event(ctx, "left", left)
          beside = Map.put(a.beside, key, r.g)
          {:noreply, assign(ctx, follow: follow, left: left, beside: beside)}

        {:clear, follow} ->
          broadcast_event(ctx, "reset", nil)
          beside = Map.delete(a.beside, key)
          ctx |> assign(follow: follow, history: [], left: nil, beside: beside) |> add(r)

        {_, follow} ->
          ctx |> assign(follow: follow) |> add(r)
      end
    end

    defp add(ctx, r) do
      broadcast_event(ctx, "generation", r)
      {:noreply, update(ctx, :history, &Enum.take([r | &1], @max_history))}
    end
  end
end
