defmodule Tycho.Args do
  @moduledoc false
  # Argument checks shared by the public functions. Errors name the function and what
  # it expected, so a typo in an option does not pass silently.

  @doc false
  # Names of the classes or the features: a list, or none.
  def names!(nil, _what), do: nil
  def names!(names, _what) when is_list(names), do: names

  def names!(names, what),
    do: raise(ArgumentError, "#{what}: must be the list of their names, got: #{inspect(names)}")

  @doc false
  # A name in the middle of a sentence: one without letters or numbers, such as a comma, is
  # taken for part of it.
  def shown(name) do
    name = to_string(name)
    if name =~ ~r/[\p{L}\p{N}]/u, do: name, else: "“#{name}”"
  end

  @doc false
  # Those of the classes, as text, of a model of `k` outputs (`nil` when not known yet): one
  # for each, or, without one per class, a name would be read as that of another.
  def class_names!(names, k) do
    names = names |> names!("classes") |> texts()

    cond do
      names == nil or k == nil or length(names) == max(k, 2) ->
        names

      k == 1 ->
        raise ArgumentError,
              "classes: has #{count(names)}, and a model with one output says one of two " <>
                "classes: give both, the one of 0 first"

      true ->
        raise ArgumentError, "classes: has #{count(names)}, the model #{k} classes"
    end
  end

  @doc false
  # Those of the `n` inputs of each row of `x`, as text; a series can be given one per feature.
  def feature_names!(nil, _x, _n), do: []

  def feature_names!(names, x, n) do
    names = names |> names!("features") |> features(x)

    if length(names) != n,
      do: raise(ArgumentError, "features: has #{count(names)}, x #{n} inputs per row")

    texts(names)
  end

  @doc false
  # The columns whose numbers stand for names (`categories:`): `%{column => names, a tuple}`.
  # `names` are those of the columns.
  def categories!(nil, _names), do: %{}

  def categories!(given, names) when is_map(given) or is_list(given) do
    names = List.wrap(texts(names))

    Map.new(given, fn
      {feature, [_ | _] = of} ->
        {column!(feature, names), of |> texts() |> List.to_tuple()}

      other ->
        raise ArgumentError,
              "categories: expects the names that each number of a column stands for, " <>
                "%{\"color\" => [\"red\", \"blue\"]}, got: #{inspect(other)}"
    end)
  end

  def categories!(other, _names),
    do:
      raise(
        ArgumentError,
        "categories: expects a map, %{\"color\" => [\"red\", \"blue\"]}, got: #{inspect(other)}"
      )

  defp column!(c, _names) when is_integer(c) and c >= 0, do: c

  defp column!(feature, names) do
    Enum.find_index(names, &(&1 == to_string(feature))) ||
      raise ArgumentError,
            "categories: no feature named #{inspect(feature)}" <>
              if(names == [],
                do: " (give the names with features:)",
                else: "; the features are #{Enum.join(names, ", ")}"
              )
  end

  @doc false
  # What the value `v` of the column `c` stands for: the name of a category, or itself.
  def category(categories, c, v) do
    case categories do
      %{^c => names} when is_number(v) and v >= 0 and v < tuple_size(names) ->
        elem(names, trunc(v))

      _ ->
        v
    end
  end

  @doc false
  # The rows of numbers of `x`, with the names of the categories in their place.
  def with_categories(rows, opts, x) do
    case categories!(opts[:categories], features(opts[:features], x)) do
      none when none == %{} ->
        rows

      some ->
        for row <- rows, do: for({v, c} <- Enum.with_index(row), do: category(some, c, v))
    end
  end

  defp texts(names), do: names && Enum.map(names, &to_string/1)
  defp count([_]), do: "1 name"
  defp count(names), do: "#{length(names)} names"

  @doc """
  Raises on an option that `where` does not know, suggesting the closest known one.
  Returns `opts`.
  """
  def options!(opts, known, where) do
    unless Keyword.keyword?(opts) do
      raise ArgumentError, "#{where}: options must be a keyword list, got: #{inspect(opts)}"
    end

    case Enum.uniq(Keyword.keys(opts)) -- known do
      [] ->
        opts

      unknown ->
        hints = Enum.map(unknown, &hint(&1, known))

        raise ArgumentError,
              "#{where}: unknown option#{if length(unknown) > 1, do: "s"} " <>
                Enum.join(hints, ", ") <>
                ". Known options: " <> (known |> Enum.sort() |> Enum.map_join(", ", &inspect/1))
    end
  end

  # Options renamed before 0.1, so that every widget names the same thing alike.
  @renamed %{
    inputs: :features,
    outputs: :classes,
    max_samples: :samples,
    sample: :samples,
    samples: :inputs
  }

  defp hint(key, known) do
    name = Atom.to_string(key)
    renamed = @renamed[key]

    if renamed in known,
      do: "#{inspect(key)} (it is #{inspect(renamed)} now)",
      else: closest(key, name, known)
  end

  defp closest(key, name, known) do
    case Enum.max_by(known, &String.jaro_distance(name, Atom.to_string(&1)), fn -> nil end) do
      nil ->
        inspect(key)

      best ->
        if String.jaro_distance(name, Atom.to_string(best)) > 0.8,
          do: "#{inspect(key)} (did you mean #{inspect(best)}?)",
          else: inspect(key)
    end
  end

  @doc "A tensor from a tensor, a number or a (nested) list of numbers."
  def tensor!(%Nx.Tensor{} = t, _name), do: t
  def tensor!(n, _name) when is_number(n), do: Nx.tensor(n)

  def tensor!(list, name) when is_list(list) do
    Nx.tensor(list)
  rescue
    _ -> raise ArgumentError, "#{name} must be a tensor or a list of numbers"
  end

  def tensor!(%{} = inputs, name) when not is_struct(inputs) and map_size(inputs) > 0,
    do:
      raise(
        ArgumentError,
        "#{name} must be one tensor, got a map of #{map_size(inputs)} " <>
          "(#{inputs |> Map.keys() |> Enum.map_join(", ", &inspect/1)}). For a model with " <>
          "several inputs, put them side by side in a tensor and give, in place of the model, " <>
          "a function that takes them apart: fn params, x -> Axon.predict(model, params, " <>
          "%{\"a\" => x[[.., 0]], \"b\" => x[[.., 1]]}) end"
      )

  def tensor!(other, name),
    do: raise(ArgumentError, "#{name} must be a tensor, got: #{inspect(other, limit: 5)}")

  @doc """
  The same for what looks inside the layers of a model, where a function in its place has
  nothing to show.
  """
  def inside!(%{} = inputs, name) when not is_struct(inputs) and map_size(inputs) > 0,
    do:
      raise(
        ArgumentError,
        "#{name} must be one tensor, got a map of #{map_size(inputs)} " <>
          "(#{inputs |> Map.keys() |> Enum.map_join(", ", &inspect/1)}). This looks inside the " <>
          "layers, of a model with one input. The same network on one tensor, its layers with " <>
          "the same names, reads the weights of the one that trains: all = Axon.input(\"all\", " <>
          "shape: {nil, 2}), and in place of each input Axon.nx(all, & &1[[.., 0]])"
      )

  def inside!(other, name), do: tensor!(other, name)

  @doc """
  What the targets `y` hold: `:column` (one value per row), `:classes` (a column per class:
  one-hot rows, or rows of shares that add up to 1) or `:columns` (several values per row,
  that do not say one class: several labels, or several numbers).
  """
  def targets(%Nx.Tensor{} = y) do
    n = Nx.axis_size(y, 0)
    flat = y |> Nx.reshape({n, :auto}) |> Nx.as_type(:f32)

    cond do
      Nx.axis_size(flat, 1) == 1 -> :column
      # (What the first rows are not, all of them are not: of many columns it takes long.)
      classes?(flat[0..(min(n, 500) - 1)]) and (n <= 500 or classes?(flat)) -> :classes
      true -> :columns
    end
  end

  defp classes?(flat), do: shares?(flat) or one_up?(flat)

  @doc "Whether `y` has several labels a row: columns of 0 and 1 that are not one class per row."
  def labels?(%Nx.Tensor{} = y),
    do: targets(y) == :columns and not positions?(Nx.shape(y)) and yes_or_no?(y)

  def labels?(_y), do: false

  # (Value by value: it stops at the first that is something else.)
  defp yes_or_no?(y) do
    case Nx.type(y) do
      {:bf, _} ->
        y |> Nx.as_type(:f32) |> yes_or_no?()

      {:f, size} when size in [16, 32, 64] ->
        y |> Nx.to_binary() |> marks?(:float, size)

      {kind, size} when kind in [:u, :s] and size >= 8 ->
        y |> Nx.to_binary() |> marks?(:int, size)

      _ ->
        y |> Nx.equal(0) |> Nx.logical_or(Nx.equal(y, 1)) |> Nx.all() |> true?()
    end
  end

  defp marks?(<<>>, _kind, _size), do: true

  defp marks?(bin, :float, size) do
    case bin do
      <<v::float-size(size)-native, rest::binary>> when v == 0 or v == 1 ->
        marks?(rest, :float, size)

      _ ->
        false
    end
  end

  defp marks?(bin, :int, size) do
    case bin do
      <<v::integer-size(size)-native, rest::binary>> when v in [0, 1] -> marks?(rest, :int, size)
      _ -> false
    end
  end

  defp shares?(t) do
    positive = t |> Nx.greater_equal(0) |> Nx.all()
    off = t |> Nx.sum(axes: [1]) |> Nx.subtract(1) |> Nx.abs()
    positive |> Nx.logical_and(off |> Nx.less(0.01) |> Nx.all()) |> true?()
  end

  # Two values in all, the higher one once per row: -1 and 1, say.
  defp one_up?(t) do
    top = Nx.reduce_max(t)
    up = Nx.equal(t, top)

    up
    |> Nx.logical_or(Nx.equal(t, Nx.reduce_min(t)))
    |> Nx.all()
    |> Nx.logical_and(up |> Nx.sum(axes: [1]) |> Nx.equal(1) |> Nx.all())
    |> true?()
  end

  defp true?(t), do: Nx.to_number(t) == 1

  @doc """
  Whether a tensor of this shape has an answer for each position of a row (a class per pixel,
  a tag per word), and not one per row: more than one axis besides the rows and the last one.
  Axes of size 1 do not count.
  """
  def positions?(shape) when tuple_size(shape) > 2,
    do: shape |> Tuple.to_list() |> tl() |> Enum.count(&(&1 != 1)) > 1

  def positions?(_shape), do: false

  @doc "Raises when the targets, or the predictions, have an answer for each position of a row."
  def one_answer!(shape, who, what) do
    if positions?(shape) do
      raise ArgumentError,
            "#{who} takes one answer per row, and #{what} #{inspect(shape)}: an answer for " <>
              "each position of a row (each pixel of a mask, each word). See the guide " <>
              "\"One answer per pixel\": the positions as rows, one error per row in " <>
              "Tycho.Slices.from_errors/3, or a single position"
    end

    :ok
  end

  @doc "Raises unless `x` and `y` have as many rows."
  def same_rows!(x, y, names \\ {"x", "y"})
  def same_rows!(_x, nil, _names), do: :ok

  def same_rows!(x, y, {xn, yn}) do
    {a, b} = {rows(x), rows(y)}

    if a != b,
      do: raise(ArgumentError, "#{xn} has #{a} rows but #{yn} has #{b}: they must match")

    :ok
  end

  @doc """
  The names of the columns of `x` once flat, from those given. A series (`{n, steps,
  features}`) can be given one name per feature: each then says its step too, from 1.
  Any other count is left as it came, for who asked to complain.
  """
  def features(nil, _x), do: nil

  def features(names, x) do
    case Nx.shape(x) do
      {_, steps, k} when steps > 1 and k == length(names) ->
        for step <- 1..steps, name <- names, do: "#{name} (step #{step})"

      _ ->
        names
    end
  end

  @doc """
  The names of the features, each a different one: those given to several columns also say
  which column each is.
  """
  def distinct(names) do
    times = Enum.frequencies(names)

    for {name, i} <- Enum.with_index(names),
        do: if(times[name] > 1, do: "#{name} (column #{i})", else: name)
  end

  @doc """
  The tensor, or an error that says what it means when some of it is NaN or infinite: the
  arithmetic that would fail further on says nothing to who reads it.
  """
  def finite!(%Nx.Tensor{} = t, what) do
    odd = t |> Nx.is_nan() |> Nx.logical_or(Nx.is_infinity(t)) |> Nx.any() |> Nx.to_number()

    if odd == 1,
      do:
        raise(
          ArgumentError,
          "#{what} are not all numbers (NaN or infinite): did the training diverge?"
        )

    t
  end

  @doc """
  The rows of `x` (`{rows, inputs}`) that are all numbers, with those of `y`, and how many are
  left out for a NaN or an infinite: `{[x, y], lost}`. A chart has no place for those.
  """
  def whole_rows!(x, y) do
    case whole([x]) do
      [] ->
        raise ArgumentError, "x has a NaN or an infinite in every row: there is nothing to draw"

      whole ->
        lost = Nx.axis_size(x, 0) - length(whole)
        take = &Nx.take(&1, Nx.tensor(whole))
        {if(lost == 0, do: [x, y], else: [take.(x), take.(y)]), lost}
    end
  end

  @doc "The indices of the rows that are all numbers in every one of the tensors."
  def whole([_ | _] = tensors) do
    odd =
      for t <- tensors do
        flat = Nx.reshape(t, {Nx.axis_size(t, 0), :auto})
        flat |> Nx.is_nan() |> Nx.logical_or(Nx.is_infinity(flat)) |> Nx.any(axes: [1])
      end

    odd = Enum.reduce(odd, &Nx.logical_or/2)
    for {0, i} <- odd |> Nx.to_flat_list() |> Enum.with_index(), do: i
  end

  defp rows(%Nx.Tensor{shape: {}}), do: 1
  defp rows(t), do: Nx.axis_size(t, 0)

  @doc "How many rows the data has: more than `x`, when that is a sample of them."
  def rows_of_data(_x, {:given, _indices, rows}), do: rows
  def rows_of_data(x, _samples), do: rows(x)

  @doc "`count` row indices evenly spaced over `n` rows (all of them when `n <= count`)."
  def evenly(n, count) when n <= count, do: Enum.to_list(0..(n - 1)//1)
  def evenly(_n, count) when count <= 1, do: [0]
  def evenly(n, count), do: for(i <- 0..(count - 1), do: round(i * (n - 1) / (count - 1)))

  @doc """
  The same evenly spaced rows of each tensor (`nil` stays `nil`), and their indices:
  `{[x, y], indices}`. Sorted data (by class, by time) keeps every part.
  """
  # The rows are a sample already, taken where the training is.
  def sample(tensors, {:given, indices, _rows}), do: {tensors, indices}

  def sample([first | _] = tensors, count) do
    unless (is_integer(count) and count > 0) or count in [nil, :all, :infinity],
      do:
        raise(
          ArgumentError,
          "samples: must be a number of rows, or :all, got: #{inspect(count)}"
        )

    n = Nx.axis_size(first, 0)
    idx = evenly(n, count)

    taken =
      if length(idx) == n,
        do: tensors,
        else: Enum.map(tensors, &(&1 && Nx.take(&1, Nx.tensor(idx))))

    {taken, idx}
  end
end
