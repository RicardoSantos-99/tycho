defmodule Tycho.DataLabels do
  @moduledoc false
  # Several labels a row (columns of 0 and 1), looked at before the training: what
  # `Tycho.Data.check/3` says of them.

  @who "Tycho.Data.check/3"
  # A label in fewer training rows than this is hardly learned, and two that agree on fewer may
  # do it by chance.
  @few 10
  @together 5
  # As a feature that gives a class away.
  @leak_auc 0.92
  @leaks 10

  @doc """
  What there is of each label, in training and in the test set (nil without one):

      %{each: [%{class, name, train, test, same}], a_row, none, test_a_row, test_none}

  `same` is the first label that is on the same training rows, `a_row` how many a row has on
  average, and `none` how many rows have none.
  """
  def measure(y, y_test, names) do
    k = width(y)

    if names != nil and length(names) != k,
      do:
        raise(
          ArgumentError,
          "#{@who}: classes: has #{length(names)} names, and y has a column for each of #{k} " <>
            "labels"
        )

    if y_test != nil and width(y_test) != k,
      do:
        raise(
          ArgumentError,
          "#{@who}: y has #{k} columns, a label each, and the test y #{width(y_test)}"
        )

    names = if names, do: Enum.map(names, &to_string/1), else: for(i <- 0..(k - 1), do: "#{i}")
    n = Nx.axis_size(y, 0)
    columns = columns(y)
    there = Enum.map(columns, &ones/1)

    # (Those that no row has, or all of them, are told by themselves.)
    first =
      [columns, there, 0..(k - 1)]
      |> Enum.zip()
      |> Enum.filter(fn {_, t, _} -> t >= @together and n - t >= @together end)
      |> Enum.reduce(%{}, fn {column, _, i}, first -> Map.put_new(first, column, i) end)

    tests = if y_test, do: y_test |> columns() |> Enum.map(&ones/1), else: List.duplicate(nil, k)

    each =
      [0..(k - 1), names, columns, there, tests]
      |> Enum.zip_with(fn [i, name, column, train, test] ->
        same = first[column]
        %{class: i, name: name, train: train, test: test, same: if(same != i, do: same)}
      end)

    {a_row, none} = by_row(y)
    {test_a_row, test_none} = if y_test, do: by_row(y_test), else: {nil, nil}
    %{each: each, a_row: a_row, none: none, test_a_row: test_a_row, test_none: test_none}
  end

  @doc "The labels of each row, as something to compare."
  def rows(nil), do: nil

  def rows(y) do
    k = width(y)
    bin = packed(y)
    for i <- 0..(Nx.axis_size(y, 0) - 1), do: binary_part(bin, i * k, k)
  end

  @doc "The names of the labels of one of `rows/1`."
  def said(row, names) do
    case for {1, i} <- row |> :binary.bin_to_list() |> Enum.with_index(), do: names[i] do
      [] -> "(none)"
      there -> Enum.join(there, ", ")
    end
  end

  defp width(y), do: div(Nx.size(y), Nx.axis_size(y, 0))
  defp packed(y), do: y |> Nx.as_type(:u8) |> Nx.to_binary()

  # Each label as a binary, a byte for each row.
  defp columns(y) do
    {n, k} = {Nx.axis_size(y, 0), width(y)}
    bin = y |> Nx.reshape({n, k}) |> Nx.transpose() |> packed()
    for i <- 0..(k - 1), do: binary_part(bin, i * n, n)
  end

  defp ones(column), do: for(<<1 <- column>>, reduce: 0, do: (n -> n + 1))

  defp by_row(y) do
    counts = y |> rows() |> Enum.map(&ones/1)
    {Enum.sum(counts) / length(counts), Enum.count(counts, &(&1 == 0))}
  end

  ## A feature that gives a label away

  @doc """
  The features that say the most about one label by themselves: `[{feature, label}]`, the
  strongest first, a label for each feature. `features` are the values of each one in the rows
  of `y`.
  """
  def strongest(features, y) do
    n = Nx.axis_size(y, 0)

    # The rows that have each label: few of them, most often.
    there =
      for {column, i} <- y |> columns() |> Enum.with_index(),
          at = for({1, at} <- column |> :binary.bin_to_list() |> Enum.with_index(), do: at),
          k = length(at),
          k >= @few and n - k >= @few,
          do: {i, k, at}

    if there == [] do
      []
    else
      features
      |> Enum.with_index(fn values, feature ->
        ranks = ranks(values, n)

        {auc, label} =
          there
          |> Enum.map(fn {label, k, at} ->
            # The sum of their ranks, from 0, says how many are below them.
            sum = at |> Enum.map(&elem(ranks, &1)) |> Enum.sum()
            auc = (sum - k * (k - 1) / 2) / (k * (n - k))
            {max(auc, 1 - auc), label}
          end)
          |> Enum.max()

        {auc, feature, label}
      end)
      |> Enum.sort(:desc)
      |> Enum.take(@leaks)
      |> Enum.map(fn {_, feature, label} -> {feature, label} end)
    end
  end

  # The place of each value from the smallest on, from 0, equal ones with the mean of theirs.
  # What is no number goes in the middle: this only says where to look.
  defp ranks(values, n) do
    {known, odd} =
      values |> Enum.with_index() |> Enum.split_with(fn {v, _} -> is_number(v) end)

    {placed, _} =
      known
      |> Enum.sort()
      |> Enum.chunk_by(&elem(&1, 0))
      |> Enum.flat_map_reduce(0, fn equal, first ->
        k = length(equal)
        {for({_, i} <- equal, do: {i, first + (k - 1) / 2}), first + k}
      end)

    for({_, i} <- odd, reduce: placed, do: (all -> [{i, (n - 1) / 2} | all]))
    |> List.keysort(0)
    |> Enum.map(&elem(&1, 1))
    |> List.to_tuple()
  end

  ## In words

  @doc "What stands out, for `report.findings`. `chance` is the test of `Tycho.Data`."
  def findings(%{labels: %{each: each}, rows: n} = r, chance) do
    [
      only_in_test(each),
      nowhere(each),
      everywhere(each, n),
      leaks(r),
      together(each),
      few(each, n),
      not_in_test(each),
      shift(each, n, r.test_rows, chance)
    ]
    |> Enum.reject(&is_nil/1)
  end

  def findings(_, _chance), do: []

  defp only_in_test(each) do
    listed(
      Enum.filter(each, &(&1.train == 0 and (&1.test || 0) > 0)),
      &%{
        id: "missing_train",
        level: "warning",
        title: "Labels only in the test set",
        detail: "#{&1}: rows of the test set have #{them(&2)}, and no training row does.",
        hint:
          "The model cannot learn #{them(&2)}: it learns to always say no. How were the rows split?"
      }
    )
  end

  defp nowhere(each) do
    listed(
      Enum.filter(each, &(&1.train == 0 and (&1.test || 0) == 0)),
      &%{
        id: "unused_labels",
        level: "warning",
        title: "Labels that no row has",
        detail: "#{&1}: #{if &2 == 1, do: "its column is", else: "their columns are"} all 0.",
        hint:
          "The model learns to always say no to #{them(&2)}. Were only some of the rows read, or " <>
            "is the list of labels of a larger set? Leave out the columns that teach nothing."
      }
    )
  end

  defp everywhere(_each, n) when n < 2, do: nil

  defp everywhere(each, n) do
    listed(
      Enum.filter(each, &(&1.train == n)),
      &%{
        id: "always_labels",
        level: "warning",
        title: "Labels that every training row has",
        detail: "#{&1}: #{if &2 == 1, do: "its column is", else: "their columns are"} all 1.",
        hint: "There is nothing to tell apart: always saying yes is never wrong there."
      }
    )
  end

  defp together(each) do
    case Enum.filter(each, & &1.same) do
      [] ->
        nil

      [one | more] ->
        first = Enum.at(each, one.same)

        %{
          id: "same_labels",
          level: "warning",
          title: "Labels that always come together",
          detail:
            "#{one.name} is on the same #{one.train} training rows as #{first.name}" <>
              if(more == [], do: ".", else: ", and #{length(more)} more on those of another."),
          hint:
            "A model cannot tell one from the other. Is the same column there twice, or two names " <>
              "for one thing? Each of them also counts twice in the loss and in the F1."
        }
    end
  end

  defp few(each, n) do
    rare = Enum.filter(each, &(&1.train in 1..(@few - 1)//1 and &1.train < n))

    listed(
      Enum.sort_by(rare, & &1.train),
      &%{
        id: "rare_labels",
        level: "info",
        title: "Labels in fewer than #{@few} training rows",
        detail: "#{&1}#{if &2 == length(each), do: " (all of them)"}.",
        hint:
          "So few rows teach little, and the share of right answers does not show it: look at the " <>
            "average precision of each label (Tycho.Kino.Labels). More rows of them, or a higher " <>
            "weight in the loss, may help."
      },
      &"#{&1.name} (#{&1.train})"
    )
  end

  defp not_in_test(each) do
    listed(
      Enum.filter(each, &(&1.test == 0 and &1.train > 0)),
      &%{
        id: "missing_test",
        level: "info",
        title: "Labels missing from the test set",
        detail: "#{&1}: no test row has #{them(&2)}.",
        hint: "The test score says nothing about #{them(&2)}."
      }
    )
  end

  # As the shares of the classes: how far they are, and whether chance would do it, of as many
  # labels as there are.
  defp shift(each, n, m, chance) when is_integer(m) and m > 0 do
    moved =
      for %{train: a, test: b} = l when b != nil <- each,
          a > 0 and b > 0,
          gap = abs(a / n - b / m),
          gap > 0.05 and chance.([a, n - a], [b, m - b], n, m) < 0.001 / length(each),
          do: {gap, l}

    if moved != [] do
      {gap, _} = Enum.max_by(moved, &elem(&1, 0))

      %{
        id: "class_shift",
        level: if(gap > 0.1, do: "warning", else: "info"),
        title: "Labels with other shares in the test set",
        detail:
          (moved
           |> Enum.sort_by(&(-elem(&1, 0)))
           |> Enum.take(3)
           |> Enum.map_join(", ", fn {_, l} ->
             "#{l.name} is in #{pct(l.train, n)} of the training rows and #{pct(l.test, m)} of " <>
               "the test's"
           end)) <> more(length(moved) - 3) <> ": more than a random split would do.",
        hint:
          "A model learns how common each label is, so its probabilities and its thresholds are " <>
            "likely to be off there. How were they split, and which one is like the data it will be used on?"
      }
    end
  end

  defp shift(_, _, _, _), do: nil

  defp leaks(%{separations: [_ | _] = all, labels: %{each: each}} = r) do
    # (The error of an AUC of so few rows of the label: Hanley and McNeil, 1982.)
    least = fn %{auc: auc, class: class} ->
      there = Enum.at(each, class).train
      rare = max(min(there, r.rows - there) * r.sampled / r.rows, 1)
      auc - 2 * auc * :math.sqrt((1 - auc) / (1 + auc) / rare)
    end

    removes = &((&1.alone - &1.base) / max(1 - &1.base, 1.0e-9))
    sure = &(removes.(&1) >= 0.95 or (&1.auc >= 0.99 and least.(&1) >= 0.98))

    case for %{auc: auc} = s when auc != nil <- all, auc >= @leak_auc or sure.(s), do: s do
      [] ->
        nil

      leaks ->
        sure? = Enum.any?(leaks, sure)

        %{
          id: "target_leak",
          level: if(sure?, do: "critical", else: "warning"),
          title: "Features that #{if sure?, do: "give", else: "almost give"} a label away",
          detail:
            "One feature alone puts a row with the label and one without it in the right order " <>
              (leaks
               |> Enum.sort_by(&(-&1.auc))
               |> Enum.take(5)
               |> Enum.map_join(", ", fn s ->
                 "#{pct(s.auc, 1)} of the time (#{s.name}, for #{Enum.at(each, s.class).name})"
               end)) <> ". By chance it would be 50% (this is the AUC).",
          hint:
            "Is it known when the model has to predict? What is measured after the fact, or made " <>
              "from the answer, will not be there, and the test score will lie: drop it. If it " <>
              "is known in time, that label is easy: a rule on it is the score to beat."
        }
    end
  end

  defp leaks(_), do: nil

  defp listed(labels, finding, name \\ & &1.name)
  defp listed([], _finding, _name), do: nil

  defp listed(labels, finding, name) do
    names = labels |> Enum.take(8) |> Enum.map_join(", ", name)
    finding.(names <> more(length(labels) - 8), length(labels))
  end

  defp more(n) when n > 0, do: " and #{n} more"
  defp more(_), do: ""

  defp them(1), do: "it"
  defp them(_), do: "them"

  defp pct(k, n) when k > 0 and k / n < 0.0005, do: "less than 0.1%"
  defp pct(k, n), do: "#{Float.round(100 * k / n, 1)}%"
end
