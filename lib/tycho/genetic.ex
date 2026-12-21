defmodule Tycho.Genetic do
  @moduledoc """
  Emitter for genetic algorithms and neuroevolution.

  > #### Experimental {: .warning}
  >
  > Its functions and options may still change in a 0.x version.

  The algorithm is yours: selection, crossover and mutation live in your code. On every
  generation, call `generation/3` with the population's fitness:

      Tycho.Genetic.generation(g, fitness,
        population: population,
        topology: model,
        run: "xor"
      )

  It emits three events, so every widget works unchanged:

    * `type: :generation`: the fitness of every individual and the population's
      diversity, for `Tycho.Kino.Generations`;
    * `type: :step` (with `step` = generation): `"best"`, `"mean"` and `"worst"`, for
      `Tycho.Kino.Curves` and `Tycho.Kino.Compare`;
    * `type: :epoch` (with `epoch` = generation): the weights of the best individual, for
      `Tycho.Kino.Graph`, `Decision`, `Confusion` and `Histograms`. Only when there is
      a `:topology` and a genome (`:best` or `:population`).

  ## Genome

  In neuroevolution an individual is a vector of weights. `size/1` tells how many genes
  the network needs, `to_params/2` turns a genome into the network parameters (with
  Axon's names) and `predict/3` runs the whole population at once. Genes are laid out
  layer by layer: the `{inputs, units}` kernel row by row, then the bias (none for a layer
  made with `use_bias: false`).

  The topology can be an Axon model or `Tycho.Topology.new/2`.
  """

  alias Tycho.Topology

  @doc """
  How many genes (weights and biases) the network has.

      iex> Tycho.Topology.new(2, [{3, :relu}, {1, :sigmoid}]) |> Tycho.Genetic.size()
      13
  """
  def size(topology) do
    topology
    |> Topology.from()
    |> shapes()
    |> Enum.reduce(0, fn {_, i, u, _, b}, acc -> acc + i * u + b end)
  end

  @doc """
  Turns a genome (a `{genes}` tensor or a list) into the network parameters:
  `%{"dense_0" => %{"kernel" => ..., "bias" => ...}, ...}`.
  """
  def to_params(genome, topology) do
    genome = Nx.as_type(Nx.tensor(genome), :f32)
    topology = Topology.from(topology)
    expected = size(topology)

    unless Nx.shape(genome) == {expected} do
      raise ArgumentError,
            "the genome must have shape {#{expected}} for this network, got: #{inspect(Nx.shape(genome))}"
    end

    topology
    |> shapes()
    |> Enum.map_reduce(0, fn {name, i, u, _, b}, start ->
      kernel = genome |> Nx.slice([start], [i * u]) |> Nx.reshape({i, u})

      params =
        if b == 0,
          do: %{"kernel" => kernel},
          else: %{"kernel" => kernel, "bias" => Nx.slice(genome, [start + i * u], [u])}

      {{name, params}, start + i * u + b}
    end)
    |> elem(0)
    |> Map.new()
  end

  @doc """
  The network output for every individual: `population` is `{individuals, genes}`, `x` is
  `{samples, inputs}` and the result is `{individuals, samples, outputs}`.
  """
  def predict(population, topology, x) do
    topology = Topology.from(topology)
    population = Nx.tensor(population)
    x = Nx.tensor(x)
    expected = size(topology)
    inputs = topology.input.units

    {p, g} =
      case Nx.shape(population) do
        {p, g} ->
          {p, g}

        other ->
          raise ArgumentError,
                "the population must be {individuals, genes}, got: #{inspect(other)}"
      end

    if g != expected do
      raise ArgumentError, "the population must have #{expected} genes per individual, got: #{g}"
    end

    n =
      case Nx.shape(x) do
        {n, ^inputs} -> n
        other -> raise ArgumentError, "x must be {samples, #{inputs}}, got: #{inspect(other)}"
      end

    h = Nx.broadcast(Nx.as_type(x, :f32), {p, n, inputs})

    topology
    |> shapes()
    |> Enum.reduce({h, 0}, fn {_, i, u, {activation, options}, b}, {h, start} ->
      w = population |> Nx.slice_along_axis(start, i * u, axis: 1) |> Nx.reshape({p, i, u})
      z = Nx.dot(h, [2], [0], w, [1], [0])

      z =
        if b == 0,
          do: z,
          else:
            population
            |> Nx.slice_along_axis(start + i * u, u, axis: 1)
            |> Nx.reshape({p, 1, u})
            |> Nx.add(z)

      {Topology.activate(z, activation, options), start + i * u + b}
    end)
    |> elem(0)
  end

  @doc """
  Emits the events of one generation. `fitness` is an `{individuals}` tensor or a list;
  higher is better.

  Options:
    * `:population`: an `{individuals, genes}` tensor: gives the diversity (mean standard
      deviation of the genes) and, together with `:topology`, the best individual's weights;
    * `:best`: the genome to show in the network widgets (default: the fittest one);
    * `:topology`: an Axon model or `Tycho.Topology.new/2`;
    * `:metrics`: other metrics of the generation, e.g. `%{"best accuracy" => 0.9}`;
    * `:run`, `:hyperparams`: as in `Tycho.Axon.attach/2`.

  Every fitness must be a finite number: give an individual that failed the lowest score
  it can get.

  The first generation a process reports for a run, and one numbered no higher than the
  one before it (the same cell run again), also emit a `:start` event, so the widgets
  start over instead of mixing two evolutions.
  """
  def generation(n, fitness, opts \\ [])

  def generation(n, fitness, opts) when is_integer(n) do
    Tycho.Args.options!(
      opts,
      ~w(population best topology metrics run hyperparams)a,
      "Tycho.Genetic.generation/3"
    )

    if fitness == [], do: raise(ArgumentError, "the population is empty")

    fit =
      case fitness do
        %Nx.Tensor{} = t -> t |> Nx.as_type(:f64) |> Nx.flatten()
        list -> list |> Nx.tensor(type: :f64) |> Nx.flatten()
      end

    list = Nx.to_flat_list(fit)

    # NaN or an infinity has no mean, and no place on the chart: the fitness function
    # says what a failed individual scores.
    case Enum.find_index(list, &(not is_float(&1))) do
      nil ->
        :ok

      i ->
        raise ArgumentError,
              "the fitness of individual #{i} is #{inspect(Enum.at(list, i))}: give every " <>
                "individual a number (to one that failed, the lowest score it can get)"
    end

    population = opts[:population] && Nx.tensor(opts[:population])

    case population && Nx.shape(population) do
      nil ->
        :ok

      {p, _} when p != length(list) ->
        raise ArgumentError,
              "the population has #{p} individuals but there are #{length(list)} fitness values"

      {_, _} ->
        :ok

      other ->
        raise ArgumentError,
              "the population must be {individuals, genes}, got: #{inspect(other)}"
    end

    # The best's weights, before any event: a genome that does not fit the network raises
    # with nothing emitted.
    best =
      Keyword.get_lazy(opts, :best, fn ->
        population && population[Nx.to_number(Nx.argmax(fit))]
      end)

    params =
      with %{} = topology <- opts[:topology] && Topology.from(opts[:topology]),
           %Nx.Tensor{} = genome <- best && Nx.tensor(best) do
        genome |> to_params(topology) |> copy()
      end

    measurements =
      Map.merge(
        %{
          "best" => Enum.max(list),
          "mean" => Enum.sum(list) / length(list),
          "worst" => Enum.min(list)
        },
        Tycho.to_numbers(Map.new(Keyword.get(opts, :metrics, %{})))
      )

    base = %{
      run: Keyword.get(opts, :run),
      hyperparams: Map.new(Keyword.get(opts, :hyperparams, %{}))
    }

    # An evolution says when it starts: here, or when its numbering goes back.
    key = {__MODULE__, :last, base.run}
    last = Process.get(key)
    Process.put(key, n)

    if last == nil or n <= last,
      do: Tycho.emit(%{}, Map.merge(base, %{type: :start, epoch: n}))

    Tycho.emit(
      measurements,
      Map.merge(base, %{
        type: :generation,
        generation: n,
        fitness: list,
        diversity: population && diversity(population)
      })
    )

    Tycho.emit(measurements, Map.merge(base, %{type: :step, step: n, epoch: n}))

    if params,
      do: Tycho.emit(measurements, Map.merge(base, %{type: :epoch, epoch: n, params: params}))

    :ok
  end

  def generation(n, _fitness, _opts),
    do: raise(ArgumentError, "the generation must be an integer, got: #{inspect(n)}")

  @doc "Population diversity: the standard deviation of each gene, averaged."
  def diversity(population) do
    population
    |> Nx.as_type(:f32)
    |> Nx.standard_deviation(axes: [0])
    |> Nx.mean()
    |> Nx.to_number()
  end

  defp shapes(%{input: %{units: n}, layers: layers}) do
    layers
    |> Enum.map_reduce(n, fn l, inputs ->
      # The bias genes of a layer: none when it has no bias.
      bias = if l[:bias] == false, do: 0, else: l.units
      {{l.name, inputs, l.units, {l.activation, l[:options]}, bias}, l.units}
    end)
    |> elem(0)
  end

  defp copy(%Nx.Tensor{} = t), do: Nx.backend_copy(t, Nx.BinaryBackend)
  defp copy(%{} = m), do: Map.new(m, fn {k, v} -> {k, copy(v)} end)
end
