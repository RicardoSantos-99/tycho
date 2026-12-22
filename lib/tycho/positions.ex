defmodule Tycho.Positions do
  @moduledoc false
  # The answers of a model that gives one for each position of a row (the pixels of a mask, the
  # tokens of a text): how often they are right, of all of them, and some of them to be sent.

  import Bitwise

  # What marks a position that has no answer, besides the numbers below 0.
  @void 255
  # A vocabulary is no list of classes: the table of a class for each word would not fit.
  @most_classes 1000
  # Positions sent: enough for the rarest class to have some 100, within so many numbers.
  @rows 2000
  @fewest 200
  @most 20_000
  @numbers 100_000
  @rarest 100
  @golden 2_654_435_769

  @doc """
  The answers flat, `{positions, classes}`, the class of each position (below 0: none) and the
  table of how many of each class (a row) were said to be of each, and of none.
  """
  def read!(outputs, y, who, kind \\ :auto) do
    y = check!(Nx.shape(outputs), y, who)
    read_rows!(Nx.reshape(outputs, {:auto, Nx.axis_size(outputs, -1)}), y, who, kind)
  end

  @doc "The class of each position, flat, when answers of the shape `out` can be of them."
  def check!(out, y, who) do
    k = elem(out, tuple_size(out) - 1)

    if k > @most_classes,
      do: raise(ArgumentError, "#{who}: #{k} classes, and up to #{@most_classes} are looked at")

    y |> flat!(out, who) |> classes!(max(k, 2), who)
  end

  @doc "The same, of answers that are flat already: `y` a class for each."
  def read_rows!(flat, y, who, kind \\ :auto) do
    columns = Nx.axis_size(flat, 1)
    k = max(columns, 2)
    y = classes!(y, k, who)

    said =
      if columns == 1 do
        one = Nx.reshape(flat, {:auto})
        Nx.greater(one, if(probability?(one, kind), do: 0.5, else: 0.0))
      else
        Nx.argmax(flat, axis: 1)
      end

    # An answer with a NaN in it says no class (argmax would give one): the last column.
    said = Nx.select(flat |> Nx.is_nan() |> Nx.any(axes: [1]), k, said)
    pairs = y |> Nx.multiply(k + 1) |> Nx.add(said) |> Nx.as_type(:s32)
    counts = :counters.new(k * (k + 1), [])

    for <<pair::32-signed-native <- Nx.to_binary(Nx.select(Nx.less(y, 0), -1, pairs))>>,
        pair >= 0,
        do: :counters.add(counts, pair + 1, 1)

    table =
      for c <- 0..(k - 1), do: for(s <- 1..(k + 1), do: :counters.get(counts, c * (k + 1) + s))

    n = table |> List.flatten() |> Enum.sum()

    if n == 0,
      do: raise(ArgumentError, "#{who}: no position has a class: all of them are to be ignored")

    %{flat: flat, y: y, table: table, n: n, k: k}
  end

  # A probability, or a score when some are out of 0 and 1.
  defp probability?(_one, kind) when kind in [:probs, :logits], do: kind == :probs

  defp probability?(one, :auto) do
    beyond? = one |> Nx.less(0) |> Nx.logical_or(Nx.greater(one, 1)) |> Nx.any()
    Nx.to_number(beyond?) == 0
  end

  @doc "How often they are right, and the overlap of each class."
  def measure(%{table: table, n: n, k: k}) do
    said = Enum.zip_with(table, &Enum.sum/1)

    classes =
      for {row, c} <- Enum.with_index(table) do
        {right, there, said} = {Enum.at(row, c), Enum.sum(row), Enum.at(said, c)}
        either = there + said - right

        %{
          class: c,
          count: there,
          said: said,
          right: if(there > 0, do: right / there),
          iou: if(either > 0, do: right / either)
        }
      end

    overlaps = for %{iou: iou} when iou != nil <- classes, do: iou

    %{
      accuracy: Enum.sum(for c <- 0..(k - 1), do: table |> Enum.at(c) |> Enum.at(c)) / n,
      iou: Enum.sum(overlaps) / length(overlaps),
      count: n,
      classes: classes
    }
  end

  @doc """
  Some of the positions, spread over all of them and the same at every epoch: `{their places,
  the answers, their classes}`.
  """
  def pick(%{flat: flat, y: y, table: table, n: n, k: k}, samples \\ nil) do
    rarest = table |> Enum.map(&Enum.sum/1) |> Enum.filter(&(&1 > 0)) |> Enum.min()

    most =
      samples ||
        @most
        |> min(max(@fewest, div(@numbers, k)))
        |> min(max(@rows, ceil(@rarest * n / rarest)))

    all = Nx.size(y)
    # How many places to look at for so many with a class.
    look = ceil(most * all / n * 1.3) + 100

    at =
      if 3 * look >= all,
        do: Enum.sort_by(0..(all - 1), &spread/1),
        else: 0..look |> Enum.map(&((spread(&1) * all) >>> 32)) |> Enum.uniq()

    classes = y |> Nx.take(Nx.tensor(at)) |> Nx.to_flat_list()

    at =
      for({at, c} <- Enum.zip(at, classes), c >= 0, do: at) |> Enum.take(most) |> Enum.sort()

    places = Nx.tensor(at)
    {at, Nx.take(flat, places, axis: 0), Nx.take(y, places)}
  end

  # Numbers below 2^32, those of any stretch evenly spread: with every so many places, the
  # picks could all be of one column of the pictures.
  defp spread(at), do: at * @golden &&& 0xFFFFFFFF

  # The class of each position, flat: `y` has them as indices or one-hot.
  defp flat!(y, out, who) do
    of = Nx.shape(y)
    last = elem(out, tuple_size(out) - 1)
    without = Tuple.delete_at(out, tuple_size(out) - 1)

    cond do
      of == without or of == Tuple.insert_at(without, tuple_size(without), 1) ->
        Nx.reshape(y, {:auto})

      of == out and one_hot?(y, last) ->
        rows = Nx.reshape(y, {:auto, last})
        # (A row of zeros is a position without a class.)
        some = rows |> Nx.reduce_max(axes: [1]) |> Nx.greater(0)
        Nx.select(some, Nx.argmax(rows, axis: 1), -1)

      true ->
        raise ArgumentError,
              "#{who}: with an answer for each position (pixels, words), the classes come last " <>
                "in the predictions, {n, h, w, classes} or {n, words, classes}, and y has the " <>
                "class of each, as an index or one-hot, got: #{inspect(out)} and #{inspect(of)}"
    end
  end

  # Rows of 0 and a 1, or of shares that add up to 1.
  defp one_hot?(y, last) do
    sums = y |> Nx.reshape({:auto, last}) |> Nx.sum(axes: [1])
    ok = sums |> Nx.subtract(1) |> Nx.abs() |> Nx.less(0.01)
    within?(y) and ok |> Nx.logical_or(Nx.equal(sums, 0)) |> all?()
  end

  defp classes!(y, k, who) do
    whole = Nx.as_type(y, :s32)

    unless all?(Nx.equal(y, whole)),
      do: raise(ArgumentError, "#{who} needs a class for each position, got numbers not whole")

    whole = if k <= @void, do: Nx.select(Nx.equal(whole, @void), -1, whole), else: whole
    top = whole |> Nx.reduce_max() |> Nx.to_number()

    if top >= k,
      do:
        raise(
          ArgumentError,
          "#{who}: a class is #{top}, and the model gives #{k} (0 to #{k - 1})"
        )

    whole
  end

  defp within?(t),
    do: t |> Nx.greater_equal(0) |> Nx.logical_and(Nx.less_equal(t, 1)) |> all?()

  defp all?(t), do: t |> Nx.all() |> Nx.to_number() == 1
end
