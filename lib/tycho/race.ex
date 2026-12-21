defmodule Tycho.Race do
  # Axon is optional: these calls are only made with an Axon model.
  @compile {:no_warn_undefined,
            [
              Axon,
              Polaris.Optimizers,
              {Tycho.Topology, :named_nodes, 1},
              {Tycho.Topology, :from_axon, 1}
            ]}

  @moduledoc """
  An optimizer race: several optimizers start from the same point of a 2D function and
  each one walks downhill, step by step. Where each one ends tells how it behaves: which
  reaches the minimum first, which gets stuck in a local minimum or at a saddle, which
  diverges.

  > #### Experimental {: .warning}
  >
  > Its functions and options may still change in a 0.x version.

      race = Tycho.Race.run(:rosenbrock, [sgd: 1.0e-3, momentum: 1.0e-3, adam: 0.05])
      for r <- race.runs, do: {r.name, r.status, r.at}

  The gradients come from `Nx.Defn.value_and_grad` and the optimizers are Polaris's, the
  same as in a real training. `Tycho.Kino.Race` draws the race.

  ## Functions

  Built in, each with its known minima and a classic starting point:

    * `:rosenbrock`: a long, narrow, curved valley; the minimum is at its end, (1, 1);
    * `:himmelblau`: four minima of the same depth;
    * `:rastrigin`: a bowl covered in local minima; the global one is at (0, 0);
    * `:beale`: flat plateaus and steep walls; the minimum is at (3, 0.5);
    * `:saddle`: `x² + y⁴/4 − y²/2`: a saddle at the origin between two minima at
      (0, ±1). Starting near the saddle, a plain gradient barely moves at first.

  Or your own, with `function/2`.

  ## Optimizers

  A list of `{name, learning_rate}` with a known name: `:sgd`, `:momentum` (SGD with
  momentum 0.9), `:nesterov`, `:adagrad`, `:rmsprop`, `:adam`, `:adamw`, `:adabelief`,
  `:yogi`, `:radam`, `:lamb`; or of `{name, {fun, opts}}` with any Polaris optimizer:
  `{"adam β1 0.5", {&Polaris.Optimizers.adam/1, learning_rate: 0.05, b1: 0.5}}` (without
  `:learning_rate`, 1.0e-3). A learning rate is a number above 0.

  Each is Polaris's with its own defaults, except `:adamw`, given a weight decay of 0.01
  (PyTorch's default): with Polaris's, 0, it walks exactly as `:adam`. And
  `:adabelief`, in Polaris 0.2.0, also walks as `:adam`: its second moment is the
  gradient's own, where AdaBelief's is the gradient's distance from its running mean.

  ## Options

    * `:start`: `{x, y}`, on the map (default: the function's);
    * `:steps`: how many steps, 1 or more (default 500);
    * `:tolerance`: a run has reached a minimum when it is within this fraction of the
      map's diagonal from it, above 0 and below 1 (default 0.01).

  ## Result

  `%{function: %{name, x, y, minima, log}, start, steps, runs}`. Each run is
  `%{name, learning_rate, points, status, at, kind, final}`: `points` is
  `[[x, y, f(x, y)], ...]` from the start, and `status` is

    * `:reached`: within the tolerance of a minimum, first at step `at`;
    * `:stuck`: settled from step `at` on, at a point where the slope is zero (a Newton
      step from its last point, with the gradient and the curvature there, stays within
      the tolerance) away from any known minimum; `kind` says `:local_minimum` or
      `:saddle` (from the curvature there);
    * `:diverged`: the value stopped being finite or the point flew far off the map, at
      step `at` (the points stop before it);
    * `:moving`: none of these by the last step. A run that has slowed to a crawl where
      the slope is not zero, along a flat valley or with steps that shrank, is still
      moving: given more steps, it goes on.
  """

  defmodule Function do
    @moduledoc false
    defstruct [:name, :fun, :x, :y, :start, minima: [], log: false]
  end

  @optimizers %{
    sgd: {&Polaris.Optimizers.sgd/1, []},
    momentum: {&Polaris.Optimizers.sgd/1, [momentum: 0.9]},
    nesterov: {&Polaris.Optimizers.sgd/1, [momentum: 0.9, nesterov: true]},
    adagrad: {&Polaris.Optimizers.adagrad/1, []},
    rmsprop: {&Polaris.Optimizers.rmsprop/1, []},
    adam: {&Polaris.Optimizers.adam/1, []},
    adamw: {&Polaris.Optimizers.adamw/1, [decay: 0.01]},
    adabelief: {&Polaris.Optimizers.adabelief/1, []},
    yogi: {&Polaris.Optimizers.yogi/1, []},
    radam: {&Polaris.Optimizers.radam/1, []},
    lamb: {&Polaris.Optimizers.lamb/1, []}
  }

  @doc "The names of the built-in functions."
  def functions, do: [:rosenbrock, :himmelblau, :rastrigin, :beale, :saddle]

  @doc """
  A function of your own: `fun` takes two tensors, `x` and `y`, and returns `f(x, y)`
  with Nx operations (it is called with scalars for the gradient and with a grid for the
  map, so it must broadcast).

      Tycho.Race.function(
        fn x, y -> Nx.add(Nx.pow(x, 2), Nx.multiply(10, Nx.pow(y, 2))) end,
        x: {-2, 2}, y: {-2, 2}, minima: [{0, 0}], start: {-1.8, 1.5}, name: "elongated bowl"
      )

  Options: `:x` and `:y` (the map's ranges, required), `:minima` (known minima, used to
  decide whether a run reached one), `:start` (default: a corner of the map), `:name`,
  `:log` (draw the height on a log scale, for functions with steep walls).
  """
  def function(fun, opts) when is_function(fun, 2) do
    Tycho.Args.options!(opts, ~w(x y minima start name log)a, "Tycho.Race.function/2")
    {x0, x1} = range!(opts, :x)
    {y0, y1} = range!(opts, :y)

    minima =
      case Keyword.get(opts, :minima, []) do
        list when is_list(list) -> Enum.map(list, &point!(&1, :minima))
        other -> raise ArgumentError, "minima: must be a list of {x, y}, got: #{inspect(other)}"
      end

    %Function{
      name: to_string(Keyword.get(opts, :name, "f(x, y)")),
      fun: fun,
      x: {x0, x1},
      y: {y0, y1},
      minima: minima,
      start:
        point!(Keyword.get(opts, :start, {x0 + 0.1 * (x1 - x0), y1 - 0.1 * (y1 - y0)}), :start),
      log: Keyword.get(opts, :log, false)
    }
  end

  def function(fun, _opts) do
    raise ArgumentError,
          "Tycho.Race.function/2: expects a function of two tensors, x and y, got: #{inspect(fun)}"
  end

  defp range!(opts, key) do
    case Keyword.fetch(opts, key) do
      {:ok, {lo, hi}} when is_number(lo) and is_number(hi) and hi > lo -> {lo * 1.0, hi * 1.0}
      _ -> raise ArgumentError, "#{key}: must be a range {lo, hi}"
    end
  end

  defp point!({x, y}, _key) when is_number(x) and is_number(y), do: {x * 1.0, y * 1.0}

  defp point!(other, key),
    do: raise(ArgumentError, "#{key}: expects points {x, y} of numbers, got: #{inspect(other)}")

  @doc false
  def resolve(%Function{} = f), do: f

  def resolve(:rosenbrock) do
    function(
      fn x, y ->
        Nx.add(
          Nx.pow(Nx.subtract(1, x), 2),
          Nx.multiply(100, Nx.pow(Nx.subtract(y, Nx.pow(x, 2)), 2))
        )
      end,
      name: "Rosenbrock",
      x: {-2.0, 2.0},
      y: {-1.0, 3.0},
      minima: [{1.0, 1.0}],
      start: {-1.5, 2.5},
      log: true
    )
  end

  def resolve(:himmelblau) do
    function(
      fn x, y ->
        Nx.add(
          Nx.pow(Nx.subtract(Nx.add(Nx.pow(x, 2), y), 11), 2),
          Nx.pow(Nx.subtract(Nx.add(x, Nx.pow(y, 2)), 7), 2)
        )
      end,
      name: "Himmelblau",
      x: {-5.0, 5.0},
      y: {-5.0, 5.0},
      minima: [{3.0, 2.0}, {-2.805118, 3.131312}, {-3.779310, -3.283186}, {3.584428, -1.848126}],
      start: {-0.3, -0.9},
      log: true
    )
  end

  def resolve(:rastrigin) do
    wave = fn t ->
      Nx.subtract(Nx.pow(t, 2), Nx.multiply(10, Nx.cos(Nx.multiply(2 * :math.pi(), t))))
    end

    function(fn x, y -> Nx.add(20, Nx.add(wave.(x), wave.(y))) end,
      name: "Rastrigin",
      x: {-5.12, 5.12},
      y: {-5.12, 5.12},
      minima: [{0.0, 0.0}],
      start: {3.7, 3.3}
    )
  end

  def resolve(:beale) do
    term = fn c, x, y, k -> Nx.pow(Nx.add(Nx.subtract(c, x), Nx.multiply(x, Nx.pow(y, k))), 2) end

    function(
      fn x, y ->
        Nx.add(term.(1.5, x, y, 1), Nx.add(term.(2.25, x, y, 2), term.(2.625, x, y, 3)))
      end,
      name: "Beale",
      x: {-4.5, 4.5},
      y: {-4.5, 4.5},
      minima: [{3.0, 0.5}],
      start: {1.0, 1.5},
      log: true
    )
  end

  def resolve(:saddle) do
    function(
      fn x, y ->
        Nx.add(Nx.pow(x, 2), Nx.subtract(Nx.divide(Nx.pow(y, 4), 4), Nx.divide(Nx.pow(y, 2), 2)))
      end,
      name: "Saddle",
      x: {-2.0, 2.0},
      y: {-2.0, 2.0},
      minima: [{0.0, 1.0}, {0.0, -1.0}],
      start: {1.8, 1.0e-3}
    )
  end

  def resolve(other) do
    raise ArgumentError,
          "unknown function #{inspect(other)}; use one of #{inspect(functions())} or Tycho.Race.function/2"
  end

  @doc false
  def optimizers(list) do
    if Enum.empty?(list), do: raise(ArgumentError, "give at least one optimizer")

    for {name, spec} <- list do
      case spec do
        lr when is_number(lr) ->
          case Map.fetch(@optimizers, name) do
            {:ok, {fun, opts}} ->
              %{name: to_string(name), learning_rate: rate!(name, lr), fun: fun, opts: opts}

            :error ->
              raise ArgumentError,
                    "unknown optimizer #{inspect(name)}; known: #{inspect(Map.keys(@optimizers) |> Enum.sort())}, or give {fun, opts}"
          end

        {fun, opts} when is_function(fun, 1) and is_list(opts) ->
          %{
            name: to_string(name),
            learning_rate: rate!(name, Keyword.get(opts, :learning_rate, 1.0e-3)),
            fun: fun,
            opts: Keyword.delete(opts, :learning_rate)
          }

        other ->
          raise ArgumentError,
                "#{name}: expects a learning rate or {fun, opts} with a Polaris optimizer, got: #{inspect(other)}"
      end
    end
  end

  # A rate of 0 never moves and a negative one climbs: neither is a race.
  defp rate!(_name, lr) when is_number(lr) and lr > 0, do: lr * 1.0

  defp rate!(name, lr),
    do:
      raise(
        ArgumentError,
        "#{name}: the learning rate must be a number above 0, got: #{inspect(lr)}"
      )

  @doc false
  # The options of a race, checked: {start, steps, tolerance}.
  def settings!(%Function{} = f, opts) do
    {x0, x1} = f.x
    {y0, y1} = f.y
    {x, y} = point!(Keyword.get(opts, :start, f.start), :start)

    unless x >= x0 and x <= x1 and y >= y0 and y <= y1,
      do:
        raise(
          ArgumentError,
          "start: #{inspect({x, y})} is off the map, x #{inspect(f.x)} and y #{inspect(f.y)}"
        )

    steps =
      case Keyword.get(opts, :steps, 500) do
        n when is_integer(n) and n >= 1 ->
          n

        other ->
          raise ArgumentError, "steps: must be an integer of 1 or more, got: #{inspect(other)}"
      end

    tolerance =
      case Keyword.get(opts, :tolerance, 0.01) do
        t when is_number(t) and t > 0 and t < 1 ->
          t

        other ->
          raise ArgumentError,
                "tolerance: must be a number above 0 and below 1, got: #{inspect(other)}"
      end

    {{x, y}, steps, tolerance}
  end

  @doc "Runs the race (see the moduledoc)."
  def run(function, optimizers, opts \\ []) do
    Tycho.Args.options!(opts, ~w(start steps tolerance)a, "Tycho.Race.run/3")
    f = resolve(function)
    {start, steps, tolerance} = settings!(f, opts)

    runs =
      optimizers
      |> optimizers()
      |> Enum.map(&race(f, &1, start, steps, tolerance))

    %{function: describe(f), start: start, steps: steps, runs: runs}
  end

  @doc false
  def race(%Function{} = f, optimizer, start, steps, tolerance) do
    {init, update} = optimizer.fun.([{:learning_rate, optimizer.learning_rate} | optimizer.opts])
    loss = loss_fun(f)

    step =
      Nx.Defn.jit(fn p, state ->
        {value, grad} = Nx.Defn.value_and_grad(p, loss)
        {updates, state} = update.(grad, state, p)
        {Nx.add(p, updates), state, value}
      end)

    p0 = Nx.tensor(Tuple.to_list(start), type: :f32)
    {points, diverged} = walk(step, p0, init.(p0), steps, f)
    verdict(f, optimizer, points, diverged, tolerance)
  end

  defp loss_fun(f), do: fn p -> f.fun.(p[0], p[1]) end

  # [[x, y, f], ...] from the start; stops at the first step that diverges.
  defp walk(step, p0, state, steps, f) do
    {x0, x1} = f.x
    {y0, y1} = f.y
    sx = x1 - x0
    sy = y1 - y0
    far? = fn x, y -> x < x0 - 2 * sx or x > x1 + 2 * sx or y < y0 - 2 * sy or y > y1 + 2 * sy end

    Enum.reduce_while(0..steps//1, {[], p0, state}, fn k, {acc, p, state} ->
      {next, state, value} = step.(p, state)
      [x, y] = Nx.to_flat_list(p)
      v = Nx.to_number(value)

      cond do
        not (finite?(x) and finite?(y) and finite?(v)) or far?.(x, y) ->
          {:halt, {acc, k}}

        k == steps ->
          {:halt, {[[x, y, v] | acc], nil}}

        true ->
          {:cont, {[[x, y, v] | acc], next, state}}
      end
    end)
    |> case do
      {acc, at} when is_list(acc) -> {Enum.reverse(acc), at}
      {acc, _p, _state} -> {Enum.reverse(acc), nil}
    end
  end

  defp finite?(v), do: is_float(v) or is_integer(v)

  defp verdict(f, optimizer, points, diverged, tolerance) do
    tol = tolerance * diagonal(f)

    near? = fn [x, y, _] ->
      Enum.any?(f.minima, fn {mx, my} -> hypot(x - mx, y - my) <= tol end)
    end

    reached = Enum.find_index(points, near?)
    final = List.last(points)

    base = %{
      name: optimizer.name,
      learning_rate: optimizer.learning_rate,
      points: points,
      final: final && Enum.at(final, 2),
      kind: nil
    }

    cond do
      reached != nil ->
        Map.merge(base, %{status: :reached, at: reached})

      diverged != nil ->
        Map.merge(base, %{status: :diverged, at: diverged})

      true ->
        # Settled: the last fifth of the run, at least, within a tenth of the tolerance,
        # at a point where the slope is zero. A run crawling along a flat valley can move
        # less than that, and a run whose steps shrank (Adagrad's, LAMB's near the origin)
        # too: only the gradient tells them from a run in a minimum.
        settled = settled_at(points, tol / 10)
        [x, y, _] = final

        with true <- settled != nil and settled <= 0.8 * (length(points) - 1),
             {kind, off} when off <= tol <- critical(f, x, y) do
          Map.merge(base, %{status: :stuck, at: settled, kind: kind})
        else
          _ -> Map.merge(base, %{status: :moving, at: nil})
        end
    end
  end

  # The first step from which every point stays within `tol` of the last one.
  defp settled_at(points, tol) do
    [lx, ly, _] = List.last(points)

    points
    |> Enum.with_index()
    |> Enum.reverse()
    |> Enum.reduce_while(nil, fn {[x, y, _], k}, acc ->
      if hypot(x - lx, y - ly) <= tol, do: {:cont, k}, else: {:halt, acc}
    end)
  end

  defp diagonal(%{x: {x0, x1}, y: {y0, y1}}), do: hypot(x1 - x0, y1 - y0)

  defp hypot(a, b), do: :math.sqrt(a * a + b * b)

  @doc false
  # The point where the slope is zero next to (x, y), by one Newton step: `{kind, how
  # far}`. The curvature is the Hessian, by finite differences of the gradient; a saddle
  # has curvatures of opposite signs. A flat curvature puts it infinitely far.
  def critical(f, x, y) do
    grad = Nx.Defn.jit(fn p -> Nx.Defn.grad(p, loss_fun(f)) end)
    at = fn x, y -> grad.(Nx.tensor([x, y], type: :f32)) |> Nx.to_flat_list() end
    h = 1.0e-3 * diagonal(f)

    column = fn dx, dy ->
      Enum.zip_with(at.(x + dx, y + dy), at.(x - dx, y - dy), &((&1 - &2) / (2 * h)))
    end

    [a, c] = column.(h, 0.0)
    [b, d] = column.(0.0, h)
    s = (b + c) / 2
    det = a * d - s * s
    [gx, gy] = at.(x, y)
    kind = if det < 0, do: :saddle, else: :local_minimum

    cond do
      not finite?(det) or not finite?(gx) or not finite?(gy) -> {kind, :infinity}
      # Flat, no slope at all: on a plateau, where it is.
      gx == 0 and gy == 0 -> {kind, 0.0}
      det == 0 -> {kind, :infinity}
      true -> {kind, hypot((d * gx - s * gy) / det, (a * gy - s * gx) / det)}
    end
  end

  @doc """
  The function over a grid, for drawing: `%{xs, ys, zs}`, with `zs` as rows (one per `y`).
  """
  def surface(function, resolution \\ 61) do
    unless is_integer(resolution) and resolution >= 2,
      do:
        raise(
          ArgumentError,
          "resolution: must be an integer of 2 or more, got: #{inspect(resolution)}"
        )

    f = resolve(function)
    {x0, x1} = f.x
    {y0, y1} = f.y
    xs = Nx.linspace(x0, x1, n: resolution, type: :f32)
    ys = Nx.linspace(y0, y1, n: resolution, type: :f32)
    gx = Nx.broadcast(Nx.new_axis(xs, 0), {resolution, resolution})
    gy = Nx.broadcast(Nx.new_axis(ys, 1), {resolution, resolution})
    zs = f.fun.(gx, gy)

    %{
      xs: Nx.to_flat_list(xs),
      ys: Nx.to_flat_list(ys),
      zs: zs |> Nx.to_list() |> Enum.map(fn row -> Enum.map(row, &clean/1) end)
    }
  end

  defp clean(v) when is_float(v), do: v
  defp clean(v) when is_integer(v), do: v * 1.0
  defp clean(_), do: nil

  @doc false
  def describe(%Function{} = f) do
    %{
      name: f.name,
      x: f.x,
      y: f.y,
      minima: f.minima,
      start: f.start,
      log: f.log
    }
  end
end
