defmodule Tycho.Blocks do
  @moduledoc """
  Layers grouped into blocks, for models with many layers: a transformer has a few
  hundred kernels, and a panel or an alert per kernel says nothing.

      Tycho.Blocks.group(["encoder.blocks.0.attention.query", "encoder.blocks.0.ffn.output",
                             "encoder.blocks.1.attention.query", ...])
      #=> [{"encoder.blocks.0", [...]}, {"encoder.blocks.1", [...]}, ...]

  With `:auto` (the default of the widgets), up to `max` layers (16) stay one per group.
  Beyond that, a layer belongs to the block named by its path up to the first number
  (`encoder.blocks.3.attention.query` is in `encoder.blocks.3`), as Bumblebee and most
  hand-built models name their parameters; when that still leaves more than `max`
  groups (or the names have no such path, as Axon's `dense_0`, `dense_1`...), consecutive
  groups are merged into `max` runs named after their first and last members
  (`"dense_0 … dense_7"`).

  `Tycho.Kino.Histograms` draws one panel per group; `Tycho.Health` names groups
  instead of every layer in its alerts.
  """

  @max 16

  @doc """
  `[{label, [name]}]` in the order of `names`. `how` is `:auto`, `false` (one group per
  layer) or a function from a layer name to its group label. With `:auto`, names are
  grouped by their path up to the first number once there are more than `:max`.

      iex> names = ["encoder.0.attn", "encoder.0.mlp", "encoder.1.attn", "encoder.1.mlp", "head"]
      iex> Tycho.Blocks.group(names, :auto, max: 3)
      [
        {"encoder.0", ["encoder.0.attn", "encoder.0.mlp"]},
        {"encoder.1", ["encoder.1.attn", "encoder.1.mlp"]},
        {"head", ["head"]}
      ]
  """
  def group(names, how \\ :auto, opts \\ [])

  def group(names, false, _opts), do: Enum.map(names, &{&1, [&1]})

  def group(names, fun, _opts) when is_function(fun, 1), do: by_label(names, fun)

  def group(names, :auto, opts) do
    max = Keyword.get(opts, :max, @max)

    if length(names) <= max do
      group(names, false)
    else
      names |> by_label(&prefix/1) |> merge(max)
    end
  end

  @doc false
  # `how`, or an error that says what to give.
  def group!(how) when how in [:auto, false] or is_function(how, 1), do: how

  def group!(other),
    do:
      raise(
        ArgumentError,
        "group: must be :auto, false or a function from a layer name to its group, got: " <>
          inspect(other)
      )

  @doc """
  A short text for a list of layer names: groups whose layers are all in the list are
  named once, with their size, and the list stops after `limit` items.
  """
  def describe(names, groups, limit \\ 6) do
    wanted = MapSet.new(names)

    items =
      Enum.flat_map(groups, fn {label, members} ->
        hit = Enum.filter(members, &MapSet.member?(wanted, &1))

        cond do
          hit == [] ->
            []

          length(members) > 1 and length(hit) == length(members) ->
            ["#{label} (#{length(members)} layers)"]

          true ->
            hit
        end
      end)

    # Names that are in no group (they should not be, but never lose them).
    grouped = groups |> Enum.flat_map(&elem(&1, 1)) |> MapSet.new()
    items = items ++ Enum.reject(names, &MapSet.member?(grouped, &1))

    {shown, rest} = Enum.split(items, limit)
    text = Enum.join(shown, ", ")
    if rest == [], do: text, else: "#{text} and #{length(rest)} more"
  end

  # The path up to and including the first segment that is a number.
  defp prefix(name) do
    segments = String.split(name, ".")

    case Enum.find_index(segments, &match?({_, ""}, Integer.parse(&1))) do
      nil -> name
      i -> segments |> Enum.take(i + 1) |> Enum.join(".")
    end
  end

  defp by_label(names, fun) do
    {order, members} =
      Enum.reduce(names, {[], %{}}, fn name, {order, members} ->
        label = to_string(fun.(name))

        if Map.has_key?(members, label),
          do: {order, Map.update!(members, label, &[name | &1])},
          else: {[label | order], Map.put(members, label, [name])}
      end)

    order |> Enum.reverse() |> Enum.map(&{&1, Enum.reverse(members[&1])})
  end

  defp merge(groups, max) when length(groups) <= max, do: groups

  defp merge(groups, max) do
    size = ceil(length(groups) / max)

    groups
    |> Enum.chunk_every(size)
    |> Enum.map(fn
      [one] ->
        one

      chunk ->
        {first, _} = hd(chunk)
        {last, _} = List.last(chunk)
        {"#{first} … #{last}", Enum.flat_map(chunk, &elem(&1, 1))}
    end)
  end
end
