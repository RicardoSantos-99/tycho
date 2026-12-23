defmodule Tycho.Inputs do
  # Axon is optional: these calls are only made with an Axon model.
  @compile {:no_warn_undefined, [Axon]}

  @moduledoc false
  # What a model takes: a tensor or, of one with several inputs, the map Axon takes, from the
  # name of each to its tensor (`%{"user" => u, "film" => f}`), all with the same rows.

  alias Tycho.Args

  defguard several(x) when is_map(x) and not is_struct(x)

  @doc """
  The `x` given for `model`, checked. The map of a model with one input is its tensor, and
  what the model does not take is left out, as Axon does.
  """
  def inputs!(x, model, name) do
    takes = takes(model)

    cond do
      several(x) and map_size(x) > 0 ->
        of_model!(x, takes || model, name)

      takes != nil and length(takes) > 1 ->
        raise ArgumentError,
              "#{of(name)}: the model has #{length(takes)} inputs (#{names(takes)}): give a map " <>
                "with a tensor for each, %{#{inspect(hd(takes).name)} => ..., ...}"

      true ->
        Args.tensor!(x, name)
    end
  end

  # `[%{name, shape, optional}]`, nil when it is not an Axon model.
  defp takes(model) do
    if Code.ensure_loaded?(Axon) and is_struct(model, Axon) do
      optional =
        for {_, %{op: :input} = node} <- model.nodes,
            node.opts[:optional],
            into: MapSet.new(),
            do: node.name.(:input, %{})

      for {input, shape} <- Axon.get_inputs(model),
          do: %{name: input, shape: shape, optional: input in optional}
    end
  end

  # A topology takes one.
  defp of_model!(x, %{layers: _}, name) do
    case Map.values(x) do
      [t] ->
        Args.tensor!(t, name)

      _ ->
        raise ArgumentError,
              "#{of(name)}: the model has one input, got a map of #{map_size(x)} (#{names(x)})"
    end
  end

  # What is no model is for who asked to say.
  defp of_model!(x, takes, _name) when not is_list(takes), do: x

  defp of_model!(x, takes, name) do
    missing = for %{name: n, optional: false} <- takes, not is_map_key(x, n), do: %{name: n}

    if missing != [],
      do:
        raise(
          ArgumentError,
          "#{of(name)}: the model takes #{names(takes)}, and the map has no #{names(missing)} " <>
            "(it has #{names(x)})"
        )

    given =
      for %{name: n, shape: shape} <- takes, is_map_key(x, n), into: %{} do
        t = Args.tensor!(x[n], "#{of(name)}: #{inspect(n)}")
        shape!(t, shape, "#{of(name)}: #{inspect(n)}")
        {n, t}
      end

    [{first, t} | rest] = Map.to_list(given)

    for {n, other} <- rest,
        do: Args.same_rows!(t, other, {"#{of(name)}: #{inspect(first)}", inspect(n)})

    if length(takes) == 1, do: t, else: given
  end

  defp shape!(t, shape, what) do
    if Nx.rank(t) == 0,
      do: raise(ArgumentError, "#{what} must have a row per example, got a single number")

    with true <- is_tuple(shape),
         [_ | expected] <- Tuple.to_list(shape),
         true <- Enum.all?(expected, &(is_integer(&1) or is_nil(&1))) do
      [_ | actual] = t |> Nx.shape() |> Tuple.to_list()

      fits? =
        length(actual) == length(expected) and
          Enum.all?(Enum.zip(actual, expected), fn {a, e} -> e == nil or a == e end)

      if not fits?,
        do:
          raise(
            ArgumentError,
            "#{what} must have shape #{inspect(List.to_tuple([:samples | expected]))}, got: " <>
              inspect(Nx.shape(t))
          )
    end

    :ok
  end

  # ("x" or an option, "inputs:".)
  defp of(name), do: String.trim_trailing(name, ":")

  defp names(x) when is_map(x), do: x |> Map.keys() |> Enum.map_join(", ", &inspect/1)
  defp names(list), do: Enum.map_join(list, ", ", &inspect(&1.name))

  @doc "The tensors of `x`, in the order of the names."
  def tensors(x) when several(x), do: Map.values(x)
  def tensors(x), do: [x]

  @doc "`x` with other tensors in the place of its own, in the order of `tensors/1`."
  def put(x, tensors) when several(x), do: x |> Map.keys() |> Enum.zip(tensors) |> Map.new()
  def put(_x, [t]), do: t

  @doc "`fun` of each tensor."
  def map(x, fun), do: put(x, x |> tensors() |> Enum.map(fun))

  def rows(x), do: x |> tensors() |> hd() |> Nx.axis_size(0)

  @doc "The rows `start..(start + count - 1)`."
  def slice(x, start, count), do: map(x, &Nx.slice_along_axis(&1, start, count, axis: 0))

  @doc "As `Tycho.Args.sample/2`, of `x` and of what goes with it (`nil` stays `nil`)."
  def sample(x, others, count) do
    {taken, indices} = Args.sample(tensors(x) ++ others, count)
    {xs, others} = Enum.split(taken, length(tensors(x)))
    {put(x, xs), others, indices}
  end

  @doc "How many numbers an example has."
  def width(x), do: x |> tensors() |> Enum.map(&per_row/1) |> Enum.sum()

  defp per_row(t), do: t |> Nx.shape() |> Tuple.delete_at(0) |> Tuple.product()

  @doc """
  The first `max` numbers of each example, input after input, and what each one is (`nil` for
  a single input): `{rows, ["user", "age[0]", "age[1]"]}`.
  """
  def first(x, max) do
    {parts, names, _} =
      Enum.reduce(named(x), {[], [], max}, fn {name, t}, {parts, names, left} ->
        case min(per_row(t), left) do
          0 ->
            {parts, names, left}

          k ->
            part = Nx.reshape(t, {Nx.axis_size(t, 0), :auto})[[.., 0..(k - 1)]]
            {[Nx.to_list(part) | parts], names ++ columns(name, per_row(t), k), left - k}
        end
      end)

    rows = parts |> Enum.reverse() |> Enum.zip_with(&Enum.concat/1)
    {rows, if(several(x), do: names)}
  end

  defp columns(name, 1, _k), do: [name]
  defp columns(name, _width, k), do: for(i <- 0..(k - 1), do: "#{name}[#{i}]")

  defp named(x) when several(x), do: Map.to_list(x)
  defp named(x), do: [{nil, x}]

  @doc """
  The input drawn as the picture of an example, by the `image:` of a widget: the one named
  `reads`, if any, or else the first that can be. `nil` when none looks like a picture.
  """
  def picture(x, image, reads \\ nil)
  def picture(x, _image, reads) when several(x) and is_map_key(x, reads), do: x[reads]

  def picture(x, image, _reads) when several(x) do
    fits? =
      case image do
        {h, w} -> &(per_row(&1) == h * w)
        {h, w, c} -> &(per_row(&1) == h * w * c)
        _ -> &(Tycho.Image.guess(&1) != nil)
      end

    # (With a layout that none has, or a wrong one, the first says what is wrong with it.)
    Enum.find(tensors(x), fits?) || if(image in [nil, false], do: nil, else: hd(tensors(x)))
  end

  def picture(x, _image, _reads), do: x
end
