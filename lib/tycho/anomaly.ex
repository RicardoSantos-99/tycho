defmodule Tycho.Anomaly do
  @moduledoc """
  What a model that copies its input (an autoencoder) says of rows that are not like the ones it
  was trained on: a payment that is a fraud, a machine about to break, a picture of something
  else. It learns to copy normal rows, and a row that it copies badly is a suspect.

  > #### Experimental {: .warning}
  >
  > Its functions and options may still change in a 0.x version.

      copies = Axon.predict(model, state, x_val)
      seen = Tycho.Anomaly.measure(copies, x_val, features: names, anomalies: fraud_val)

      seen.auc                                       # how well the anomalies come first
      {seen.threshold, seen.found, seen.alarms}      # from which error on a row is flagged
      for c <- seen.columns, do: {c.name, c.share}   # where the error is

      Tycho.Anomaly.rows(copies, x_val, features: names, count: 5)

  The error of a row is the mean of the squared differences between its values and their
  copies (`errors/2`). `x` has any shape, `{rows, columns}`, a series (`{rows, steps,
  features}`) or images, and the copies the same one.

  `Tycho.Kino.Anomaly` draws it, live. A training can send what it takes at each epoch
  (`Tycho.Predictions`): the functions here also take an epoch that `Tycho.Predictions.read/2`
  gives, in place of the copies and of `x`.

      last = Tycho.Predictions.read("payments.tycho") |> List.last()
      Tycho.Anomaly.measure(last, recall: 0.8).threshold

  ## With no anomalies at hand

  Most of the time nobody knows which rows are anomalies. The error still says which rows to
  look at first and which of their values do not fit, and a threshold follows from how many
  rows can be looked at (`flagged:`, 1% by default).

  Whether the model would notice one can be asked without any: `shuffle/1` gives each column of
  a few rows the values of other rows. Every value is then a normal one, and only what ties the
  columns together is broken. A model that learned those ties copies these rows worse:

      copies = Axon.predict(model, state, x_val)
      shuffled = Axon.predict(model, state, Tycho.Anomaly.shuffle(x_val))
      Tycho.Anomaly.findings(copies, x_val, shuffled: shuffled)

  ## With some

  `anomalies:` says which rows are anomalies, 1 or 0 for each. They measure how well those come
  first, and the threshold can follow a goal: `recall:`, `precision:`, `flagged:` or
  `cost: {miss, alarm}`, as in `Tycho.Threshold`. Choose it on the validation set, and say what
  it does on the test set, with `threshold:`.

  The same is measured for an answer that needs no training: how far each row is from the mean
  of its columns (`by_mean`), which is the error of a model that always answers the mean. When
  the model does no better, what it learned is not what tells the anomalies apart.
  """

  alias Tycho.Threshold

  @z 1.96
  # The rows that are shuffled.
  @some 1000
  # With fewer anomalies, the model is not compared with the distance from the mean.
  @enough 10
  # Rows looked at up close, and values of the pictures sent with them.
  @listed 12
  @pixels 400_000
  @goals ~w(recall precision flagged cost)a
  @options ~w(anomalies features image threshold shuffled)a ++ @goals
  @levels %{critical: 0, warning: 1, info: 2}

  @doc """
  The error of each row: the mean of the squared differences between its values and their
  copies, `{rows}`.

      iex> Tycho.Anomaly.errors(Nx.tensor([[1.0, 2.0], [0.0, 0.0]]), [[1.0, 2.0], [1.0, 3.0]])
      Nx.tensor([0.0, 5.0], type: :f32)
  """
  def errors(copies, x) do
    x = x |> Tycho.Args.tensor!("x") |> rows!("Tycho.Anomaly.errors/2")
    copies |> squares(x, "Tycho.Anomaly.errors/2") |> Nx.mean(axes: [1])
  end

  @doc """
  At most 1000 rows of `x`, evenly spaced, with each column shuffled among them on its own: see
  "With no anomalies at hand" in the moduledoc. The same `x` always gives the same rows.

      iex> x = Nx.iota({50, 2})
      iex> shuffled = Tycho.Anomaly.shuffle(x)
      iex> {shuffled == x, Nx.sum(shuffled, axes: [0]) == Nx.sum(x, axes: [0])}
      {false, true}
  """
  def shuffle(x) do
    who = "Tycho.Anomaly.shuffle/1"
    x = Tycho.Args.tensor!(x, "x")
    flat = flat(x, who)
    k = Nx.axis_size(flat, 1)
    {[some], _} = Tycho.Args.sample([flat], @some)
    n = Nx.axis_size(some, 0)

    {orders, _} =
      Enum.map_reduce(1..k, :rand.seed_s(:exsss, {1, 2, 3}), fn _, seed ->
        {keyed, seed} =
          Enum.map_reduce(0..(n - 1), seed, fn i, seed ->
            {v, seed} = :rand.uniform_s(seed)
            {{v, i}, seed}
          end)

        {keyed |> Enum.sort() |> Enum.map(&elem(&1, 1)), seed}
      end)

    some
    |> Nx.take_along_axis(orders |> Nx.tensor() |> Nx.transpose(), axis: 0)
    |> Nx.reshape(put_elem(Nx.shape(x), 0, n))
  end

  @doc """
  How the rows are copied, and what a threshold on their error does:

      %{n, error, copied, columns, threshold, flagged,
        there, found, missed, alarms, recall, precision, auc, auc_range, average_precision,
        by_mean, shuffled}

    * `error` is the mean of the errors of the normal rows (of all of them, without
      `anomalies:`), and `copied` how much of what varies in them is in the copies: 1 when they
      are perfect, 0 when they are no better than the mean of each column.
    * Each of `columns` is a `%{column, name, error, share, copied, times}`, in their order:
      `share` is the share of all the error that is of that column, and `times` how many times
      higher its error is in the anomalies. A series has one for each feature, and images none.
    * A row is flagged from an error of `threshold` on, and `flagged` counts those rows.
    * With `anomalies:`, `there` counts them, and `found`, `missed`, `alarms`, `recall` and
      `precision` say what the threshold does. `auc` and `average_precision` say how well they
      come first whatever the threshold (by chance, 0.5 and the share of the rows that are
      anomalies). `by_mean` has both for the distance from the mean of each column.
    * `shuffled`, with that option, is how often a shuffled row is copied worse than a real
      one, of all the pairs: 0.5 when the model cannot tell them. `%{auc, by_mean}`, the second
      by the distance from the mean.

  Without `anomalies:`, what needs them is `nil`. When the copies are not all numbers, every
  measure is `nil`.

  Options:

    * `:anomalies`: 1 for each row that is one and 0 for the others;
    * `:features`: the names of the columns, or of the features of a series;
    * `:image`: `true` or a layout for images that do not look like it by their shape, `false`
      for what only looks like images (`Tycho.Image`);
    * `:threshold`: from which error on a row is flagged; or a goal to choose it by, one of
      `recall:`, `precision:`, `flagged:` and `cost: {miss, alarm}`. Without either, as many
      rows are flagged as there are anomalies, or 1% of them when that is not known;
    * `:shuffled`: the copies of `Tycho.Anomaly.shuffle(x)`.

      iex> x = Nx.tensor([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [5.0, 5.0]])
      iex> copies = Nx.tensor([[0.0, 1.0], [1.0, 0.0], [0.5, 1.0], [1.0, 1.0]])
      iex> seen = Tycho.Anomaly.measure(copies, x, anomalies: [0, 0, 0, 1])
      iex> {seen.auc, seen.found, seen.alarms, seen.threshold}
      {1.0, 1, 0, 8.0}
  """
  def measure(copies, x \\ [], opts \\ []) do
    {seen, _setup} = given(copies, x, opts, [], "Tycho.Anomaly.measure/3")
    Map.drop(seen, [:errors, :groups, :against, :usual, :odd, :listed])
  end

  # The copies and `x`, or an epoch of `Tycho.Predictions.read/2` and the options.
  defp given(%{task: :copies} = sent, opts, [], more, who) when is_list(opts) do
    Tycho.Args.options!(opts, more ++ (@options -- [:anomalies, :shuffled]), who)
    setup = setup!(sent, Keyword.drop(opts, more), who)
    {observe(sent, nil, setup, who), setup}
  end

  defp given(copies, x, opts, more, who) do
    Tycho.Args.options!(opts, more ++ @options, who)
    setup = setup!(x, Keyword.drop(opts, more), who)
    {observe(copies, opts[:shuffled], setup, who), setup}
  end

  @doc """
  The rows copied worst, from the worst one, as `%{row, error, flagged, anomaly, cells}`.
  `cells` are the values that make most of the error of the row, each a `%{name, value, copy,
  share, times}`: `share` of the error of the row, and `times` how many times higher than usual
  the error is there.

  Options: `:count` (default 10), and those of `measure/3`. Of an epoch that a training sent, there
  are as many as it sent, 12 at most, and `row` is the row of the data.

      iex> x = Nx.tensor([[0.0, 1.0], [1.0, 0.0], [0.0, 9.0]])
      iex> copies = Nx.tensor([[0.0, 1.0], [0.5, 0.0], [0.0, 1.0]])
      iex> [row] = Tycho.Anomaly.rows(copies, x, features: ["a", "b"], count: 1)
      iex> {row.row, row.error, hd(row.cells).name, hd(row.cells).copy}
      {2, 32.0, "b", 1.0}
  """
  def rows(copies, x \\ [], opts \\ []) do
    who = "Tycho.Anomaly.rows/3"
    {seen, setup} = given(copies, x, opts, [:count], who)
    count = if match?(%{task: :copies}, copies), do: x[:count], else: opts[:count]
    close = seen |> worst(count || 10) |> up_close(flat!(copies, setup.x, who), seen, setup)

    # Of the rows that a training sends, which of the data each one is.
    case copies do
      %{task: :copies, index: index} -> Enum.map(close, &%{&1 | row: Enum.at(index, &1.row)})
      _ -> close
    end
  end

  @doc """
  What stands out, in words, from the most to the least serious: `%{level, id, title, detail,
  hint}`. Options as in `measure/3`.
  """
  def findings(copies, x \\ [], opts \\ []) do
    {seen, setup} = given(copies, x, opts, [], "Tycho.Anomaly.findings/3")
    found(seen, setup)
  end

  @doc false
  # To the diagnosis of the run. In the first epochs every copy is bad: not a finding yet.
  def report(epochs, epoch, findings, run, key) do
    if epochs >= 3,
      do: Tycho.Diagnosis.report(:anomaly, findings.(), run: run, epoch: epoch, key: key)

    :ok
  end

  ## What was given

  @doc false
  # Of an epoch that a training sent, what `pack/4` gave: the rows themselves are not there.
  def setup!(%{task: :copies, copies: sent, y: y} = given, opts, who) do
    opts = if opts[:features], do: opts, else: Keyword.put(opts, :features, given.features)
    {n, k} = {elem(sent.shape, 0), sent.shape |> Tuple.product() |> div(elem(sent.shape, 0))}
    hits = hits!(y, n, who)
    known = Map.take(sent, [:shape, :varies, :distances])
    set_up(Map.merge(known, %{n: n, k: k, x: nil, means: nil}), hits, opts, who)
  end

  def setup!(x, opts, who) do
    given = x |> Tycho.Args.tensor!("x") |> Tycho.Args.finite!("the values of x")
    x = rows!(given, who)
    {n, k} = Nx.shape(x)
    hits = hits!(opts[:anomalies], n, who)
    of = if hits, do: &Nx.take(&1, where(hits, 0)), else: & &1
    means = x |> of.() |> Nx.mean(axes: [0])
    from_mean = x |> Nx.subtract(means) |> Nx.pow(2)
    varies = from_mean |> of.() |> Nx.mean(axes: [0]) |> Nx.to_flat_list()
    distances = from_mean |> Nx.mean(axes: [1]) |> Nx.to_flat_list()

    set_up(
      %{
        n: n,
        k: k,
        x: x,
        shape: Nx.shape(given),
        means: means,
        varies: varies,
        distances: distances
      },
      hits,
      opts,
      who
    )
  end

  defp set_up(%{n: n, k: k} = known, hits, opts, who) do
    there = hits && Enum.sum(hits)
    {kind, groups, image} = kind(Nx.template(known.shape, :f32), k, opts[:image])
    goal = goal!(opts, hits && there / n, who)

    Map.merge(known, %{
      kind: kind,
      image: image,
      # Of the columns of the table, and of each value of a row.
      groups: groups,
      names: names!(opts[:features], kind, groups, who),
      hits: hits,
      there: there,
      goal: goal,
      normal: hits && where(hits, 0),
      odd: hits && where(hits, 1),
      by_mean: hits && in_order(ranked(known.distances, hits), there, n - there)
    })
  end

  # `{rows, values}`.
  defp rows!(x, who), do: x |> flat(who) |> Nx.as_type(:f32)

  defp flat(%{shape: {}}, who), do: raise(ArgumentError, "#{who}: x has no rows, only a number")
  defp flat(x, _who), do: Nx.reshape(x, {Nx.axis_size(x, 0), :auto})

  defp hits!(nil, _n, _who), do: nil

  defp hits!(given, n, who) do
    given = if is_list(given), do: Enum.map(given, &yes_or_no/1), else: given
    hits = given |> Tycho.Args.tensor!("anomalies") |> Nx.to_flat_list()

    if length(hits) != n,
      do:
        raise(
          ArgumentError,
          "#{who}: anomalies: says it of #{length(hits)} rows, and x has #{n}"
        )

    unless Enum.all?(hits, &(&1 == 0 or &1 == 1)),
      do:
        raise(
          ArgumentError,
          "#{who}: anomalies: takes 1 for each row that is one and 0 for the others, got: " <>
            inspect(hits, limit: 8)
        )

    hits = Enum.map(hits, &trunc/1)
    there = Enum.sum(hits)

    if there in [0, n],
      do:
        raise(
          ArgumentError,
          "#{who}: anomalies: #{there} of the #{n} rows are, and it takes some that are and " <>
            "some that are not. Without anomalies:, nothing is asked of them"
        )

    hits
  end

  defp yes_or_no(true), do: 1
  defp yes_or_no(false), do: 0
  defp yes_or_no(v), do: v

  defp where(hits, value) do
    for({^value, i} <- Enum.with_index(hits), do: i) |> Nx.tensor()
  end

  # What a value of a row is: of a picture, of a feature at a step, or of a column.
  defp kind(x, k, image) do
    layout =
      case image do
        nil -> Tycho.Image.guess(x)
        false -> nil
        true -> Tycho.Image.layout(x)
        given -> Tycho.Image.layout(x, given)
      end

    cond do
      layout -> {:image, 0, layout}
      Nx.rank(x) > 2 -> {:steps, Nx.axis_size(x, -1), nil}
      true -> {:columns, k, nil}
    end
  end

  defp names!(nil, _kind, groups, _who), do: for(i <- 0..(groups - 1)//1, do: "column #{i}")
  defp names!(_names, :image, _groups, _who), do: []

  defp names!(names, _kind, groups, who) do
    names = names |> Tycho.Args.names!("features") |> Enum.map(&to_string/1)

    if length(names) != groups,
      do:
        raise(
          ArgumentError,
          "#{who}: features: has #{length(names)} names, and x #{groups} columns"
        )

    Tycho.Args.distinct(names)
  end

  defp goal!(opts, share, who) do
    case {opts[:threshold], Keyword.take(opts, @goals)} do
      {nil, []} ->
        {:flagged, share || 0.01}

      {t, []} when is_number(t) ->
        {:threshold, t}

      {nil, given} ->
        {name, _} = goal = Threshold.goal!(given, who)

        if share == nil and name != :flagged,
          do:
            raise(
              ArgumentError,
              "#{who}: #{name}: needs anomalies:, which rows are anomalies. Without them, " <>
                "flagged: takes the share of the rows to flag"
            )

        goal

      {t, []} ->
        raise ArgumentError, "#{who}: threshold: takes an error, a number, got: #{inspect(t)}"

      _ ->
        raise ArgumentError, "#{who} takes threshold:, or a goal to choose it by, and not both"
    end
  end

  ## Measured

  @doc false
  def flat!(%{task: :copies, copies: sent}, _x, _who), do: sent

  def flat!(copies, x, who) do
    copies = Tycho.Args.tensor!(copies, "the copies")

    if Nx.size(copies) != Nx.size(x) or Nx.axis_size(copies, 0) != Nx.axis_size(x, 0),
      do:
        raise(
          ArgumentError,
          "#{who}: a copy has every value of its row: x has #{Nx.axis_size(x, 0)} rows of " <>
            "#{Nx.axis_size(x, 1)} values, and the copies have shape #{inspect(Nx.shape(copies))}. " <>
            "For a model that gives one score a row, see Tycho.Threshold"
        )

    copies |> Nx.reshape(Nx.shape(x)) |> Nx.as_type(:f32)
  end

  defp squares(copies, x, who),
    do: copies |> flat!(x, who) |> Nx.subtract(x) |> Nx.pow(2)

  @doc false
  # What `measure/3` gives, with the error of each row and what the findings need.
  def observe(%{task: :copies, copies: sent} = given, _shuffled, setup, who) do
    seen =
      given.outputs
      |> Nx.to_flat_list()
      |> seen({sent.usual, sent.odd}, sent.shuffled, setup, who)

    # Of the copies, those of these rows are here.
    listed = fn rows ->
      for i <- rows,
          do: {i, elem(sent.errors, i), if(setup.hits, do: elem(sent.hits, i), else: 0)}
    end

    Map.put(seen, :listed, {listed.(sent.worst), listed.(sent.best)})
  end

  def observe(copies, shuffled, setup, who) do
    squares = squares(copies, setup.x, who)
    of = &(squares |> Nx.take(&1) |> Nx.mean(axes: [0]) |> Nx.to_flat_list())

    usual =
      if setup.normal,
        do: of.(setup.normal),
        else: squares |> Nx.mean(axes: [0]) |> Nx.to_flat_list()

    squares
    |> Nx.mean(axes: [1])
    |> Nx.to_flat_list()
    |> seen({usual, setup.odd && of.(setup.odd)}, shuffled, setup, who)
  end

  # From the error of each row, and that of each value of a row, in the normal ones (or in all,
  # when they are not told apart) and in the anomalies.
  defp seen(errors, by_value, shuffled, setup, who) do
    # (NaN and the infinite come as atoms.)
    if Enum.all?(errors, &is_number/1) do
      groups = ranked(errors, setup.hits)
      threshold = threshold(groups, setup)

      %{n: setup.n, errors: errors, groups: groups}
      |> Map.merge(columns(by_value, setup))
      |> Map.merge(threshold)
      |> Map.merge(anomalies(groups, threshold, setup))
      |> Map.put(:shuffled, ties(shuffled, errors, setup, who))
    else
      nothing(setup)
    end
  end

  defp nothing(setup) do
    ~w(error copied threshold flagged found missed alarms recall precision auc auc_range
       average_precision by_mean against shuffled)a
    |> Map.new(&{&1, nil})
    |> Map.merge(%{n: setup.n, there: setup.there, columns: [], errors: nil, groups: []})
  end

  defp columns({usual, odd}, setup) do
    all = Enum.sum(usual)

    columns =
      if setup.groups > 0 do
        [errors, varies, off] =
          for values <- [usual, setup.varies, odd], do: values && by_group(values, setup.groups)

        for {name, c} <- Enum.with_index(setup.names) do
          error = elem(errors, c)

          %{
            column: c,
            name: name,
            error: error,
            share: over(error * div(setup.k, setup.groups), all),
            copied: copied(error, elem(varies, c)),
            times: off && over(elem(off, c), error)
          }
        end
      end

    %{
      error: all / setup.k,
      copied: copied(all, Enum.sum(setup.varies)),
      columns: columns || [],
      usual: List.to_tuple(usual),
      odd: odd
    }
  end

  # The mean over the steps of each feature.
  defp by_group(values, groups) do
    rows = Enum.chunk_every(values, groups)
    rows |> Enum.zip_with(&(Enum.sum(&1) / length(&1))) |> List.to_tuple()
  end

  # What never varies cannot be told by how much of it is copied.
  defp copied(error, varies), do: if(varies > 0, do: 1 - error / varies)
  defp over(a, b), do: if(b > 0, do: a / b)

  # `{error, anomalies, others, their rows}` of each error, from the highest one.
  defp ranked(errors, hits) do
    hits = hits || List.duplicate(0, length(errors))

    [errors, hits, 0..(length(errors) - 1)]
    |> Enum.zip()
    |> Enum.sort(:desc)
    |> Enum.chunk_by(&elem(&1, 0))
    |> Enum.map(fn [{v, _, _} | _] = same ->
      yes = same |> Enum.map(&elem(&1, 1)) |> Enum.sum()
      {v, yes, length(same) - yes, Enum.map(same, &{elem(&1, 2), elem(&1, 1)})}
    end)
  end

  @doc false
  # `{threshold, found, alarms}` with each error the last one flagged, from none flagged on.
  def steps([{highest, _, _, _} | _] = groups) do
    lower = Enum.map(tl(groups), &elem(&1, 0)) ++ [nil]

    {steps, _} =
      groups
      |> Enum.zip(lower)
      |> Enum.map_reduce({0, 0}, fn {{v, yes, no, _}, next}, {found, alarms} ->
        {found, alarms} = {found + yes, alarms + no}
        {{{next, v}, found, alarms}, {found, alarms}}
      end)

    [{{highest, nil}, 0, 0} | steps]
  end

  @doc false
  # The number with the fewest digits between the two errors.
  def between({highest, nil}), do: if(highest > 0, do: highest * 1.01, else: 1.0e-6)
  def between({_, v}) when v == 0, do: 0.0
  def between({low, high}), do: Threshold.between(low, high)

  defp threshold(groups, %{goal: goal} = setup) do
    {at, found, alarms} = choose(goal, groups, setup)
    t = if is_tuple(at), do: between(at), else: at
    %{threshold: t, flagged: found + alarms, found: found, alarms: alarms}
  end

  defp choose({:threshold, t}, groups, _setup) do
    flagged = Enum.take_while(groups, &(elem(&1, 0) >= t))

    {t, flagged |> Enum.map(&elem(&1, 1)) |> Enum.sum(),
     flagged |> Enum.map(&elem(&1, 2)) |> Enum.sum()}
  end

  # (At least one row, when there is one that comes first alone.)
  defp choose({:flagged, share}, groups, setup) do
    most = max(1, floor(share * setup.n + 1.0e-9))
    groups |> steps() |> Enum.take_while(fn {_, f, a} -> f + a <= most end) |> List.last()
  end

  defp choose({:recall, share}, groups, setup),
    do: groups |> steps() |> Enum.find(fn {_, f, _} -> f >= share * setup.there - 1.0e-9 end)

  defp choose({:precision, share}, groups, _setup) do
    [none | steps] = steps(groups)

    steps
    |> Enum.filter(fn {_, f, a} -> f > 0 and f / (f + a) >= share - 1.0e-9 end)
    |> List.last(none)
  end

  # By a curve of how often each error is an anomaly, which is of numbers between 0 and 1.
  defp choose({:cost, _} = goal, groups, _setup) do
    rows = for {v, _, _, same} <- groups, {i, hit} <- same, do: {i, v / (v + 1), hit}
    {values, hits} = rows |> Enum.sort() |> Enum.map(fn {_, v, h} -> {v, h} end) |> Enum.unzip()
    rows = Threshold.sized(%{values: values, order: nil, hits: hits, answers: nil, class: nil})
    best = Threshold.choose_from(rows, Threshold.curve_of(rows), goal)

    groups
    |> steps()
    |> Enum.find(fn {_, f, a} -> f + a >= best.found + best.alarms end)
  end

  defp anomalies(_groups, _threshold, %{hits: nil}) do
    ~w(there found missed recall precision auc auc_range average_precision by_mean against)a
    |> Map.new(&{&1, nil})
    |> Map.put(:alarms, nil)
  end

  defp anomalies(groups, %{found: found, alarms: alarms}, setup) do
    there = setup.there
    order = in_order(groups, there, setup.n - there)
    error = spread(order.places, setup.hits, there)

    %{
      there: there,
      missed: there - found,
      recall: found / there,
      precision: over(found, found + alarms),
      auc: order.auc,
      auc_range: range(order.auc, error, there, setup.n - there),
      average_precision: order.average_precision,
      by_mean: Map.take(setup.by_mean, [:auc, :average_precision]),
      against: against(order, setup)
    }
  end

  # How well the anomalies come first. The place of each row is the share of the rows of the
  # other kind that are on the right side of it, and half of the ties.
  defp in_order(groups, there, others) do
    {places, {_, _, area, precision}} =
      Enum.flat_map_reduce(groups, {0, 0, 0.0, 0.0}, fn {_, yes, no, same}, {f, a, area, sum} ->
        above = (others - a - no / 2) / others

        places =
          for {i, hit} <- same, do: {i, if(hit == 1, do: above, else: (f + yes / 2) / there)}

        {f, a} = {f + yes, a + no}
        {places, {f, a, area + yes * above, sum + yes * f / (f + a)}}
      end)

    %{
      places: places |> Enum.sort() |> Enum.map(&elem(&1, 1)),
      auc: area / there,
      average_precision: precision / there
    }
  end

  # The standard error of a mean of places over both kinds (DeLong's).
  defp spread(places, hits, there) do
    {odd, normal} = places |> Enum.zip(hits) |> Enum.split_with(&(elem(&1, 1) == 1))
    part = fn rows, n -> rows |> Enum.map(&elem(&1, 0)) |> variance() |> Kernel./(n) end
    :math.sqrt(part.(odd, there) + part.(normal, length(hits) - there))
  end

  # Where the AUC of other rows may be, 95 times in 100. The standard error alone is too narrow
  # near 1 with few anomalies: in simulations with 5 to 100 of them, the true AUC, 0.995, was in
  # it 19 to 85 times in 100. Wilson's way, with the variance that Hanley and McNeil give for
  # each AUC, had it 94 to 100 times, but only 81 to 85 at 0.5 when the errors of the anomalies
  # vary more than those of the others, where the first had it 87 to 95. So it is both, joined.
  defp range(auc, error, there, others) do
    inside = fn t -> abs(t - auc) <= @z * hanley(t, there, others) end

    edge = fn out ->
      if inside.(out),
        do: out,
        else:
          Enum.reduce(1..30, {auc, out}, fn _, {inner, outer} ->
            middle = (inner + outer) / 2
            if inside.(middle), do: {middle, outer}, else: {inner, middle}
          end)
          |> elem(0)
    end

    {max(min(auc - @z * error, edge.(0.0)), 0.0), min(max(auc + @z * error, edge.(1.0)), 1.0)}
  end

  defp hanley(t, m, n) do
    two = t / (2 - t) - t * t
    others = 2 * t * t / (1 + t) - t * t
    :math.sqrt(max((t * (1 - t) + (m - 1) * two + (n - 1) * others) / (m * n), 0.0))
  end

  defp variance([_]), do: 0.0

  defp variance(values) do
    n = length(values)
    mean = Enum.sum(values) / n
    (values |> Enum.map(&((&1 - mean) * (&1 - mean))) |> Enum.sum()) / (n - 1)
  end

  # Against the distance from the mean, on the same rows.
  defp against(order, setup) do
    differences = Enum.zip_with(order.places, setup.by_mean.places, &(&1 - &2))
    error = spread(differences, setup.hits, setup.there)
    better = order.auc - setup.by_mean.auc
    %{better: better, range: {better - @z * error, better + @z * error}}
  end

  # How often a shuffled row is copied worse than a real one, and is further from the mean.
  defp ties(nil, _errors, _setup, _who), do: nil
  # Measured where the model is.
  defp ties(%{auc: _, by_mean: _} = said, _errors, _setup, _who), do: said

  defp ties(copies, errors, setup, who) do
    x = shuffle(setup.x)
    errors = List.to_tuple(errors)
    rows = Tycho.Args.evenly(setup.n, @some)
    shuffled = copies |> squares(x, who) |> mean_of_rows()
    far = &(&1 |> Nx.subtract(setup.means) |> Nx.pow(2) |> mean_of_rows())

    if Enum.all?(shuffled, &is_number/1),
      do: %{
        auc: above(shuffled, Enum.map(rows, &elem(errors, &1))),
        by_mean: above(far.(x), far.(Nx.take(setup.x, Nx.tensor(rows))))
      }
  end

  defp mean_of_rows(squares), do: squares |> Nx.mean(axes: [1]) |> Nx.to_flat_list()

  defp above(some, others) do
    {a, b} = {length(some), length(others)}
    hits = List.duplicate(1, a) ++ List.duplicate(0, b)
    in_order(ranked(some ++ others, hits), a, b).auc
  end

  ## Rows

  @doc false
  # As many rows as are looked at up close, of `k` values each.
  def listed(k), do: max(2, min(@listed, div(@pixels, 6 * k)))

  @doc false
  # `{row, error, whether it is an anomaly}` of the rows copied worst.
  def worst(%{listed: {worst, _}}, count), do: Enum.take(worst, count)

  def worst(%{groups: groups}, count) do
    groups
    |> Stream.flat_map(fn {v, _, _, same} -> for {i, hit} <- same, do: {i, v, hit} end)
    |> Enum.take(count)
  end

  @doc false
  # The anomalies copied best: the first that a threshold misses.
  def best_copied(_seen, %{hits: nil}, _count), do: []
  def best_copied(%{listed: {_, best}}, _setup, count), do: Enum.take(best, count)

  def best_copied(%{groups: groups}, _setup, count) do
    groups
    |> Enum.reverse()
    |> Stream.flat_map(fn {v, _, _, same} -> for {i, 1} <- same, do: {i, v, 1} end)
    |> Enum.take(count)
  end

  @cells 8

  @doc false
  # These rows and their copies, from `flat!/3`.
  def pick(rows, %{at: at} = sent, _setup) do
    places = rows |> Enum.map(&Map.fetch!(at, &1)) |> Nx.tensor()
    {Nx.take(sent.x, places), Nx.take(sent.copied, places)}
  end

  def pick(rows, copies, setup) do
    rows = Nx.tensor(rows)
    {Nx.take(setup.x, rows), Nx.take(copies, rows)}
  end

  @doc false
  def up_close([], _copies, _seen, _setup), do: []

  def up_close(rows, copies, seen, setup) do
    {values, copied} = rows |> Enum.map(&elem(&1, 0)) |> pick(copies, setup)
    [values, copied] = for t <- [values, copied], do: Nx.to_list(t)

    for {{i, error, hit}, values, copied} <- Enum.zip([rows, values, copied]) do
      cells =
        [values, copied, 0..(setup.k - 1)]
        |> Enum.zip_with(fn [v, copy, c] -> {(v - copy) * (v - copy), v, copy, c} end)
        |> Enum.sort(:desc)
        |> Enum.take(@cells)

      %{
        row: i,
        error: error,
        flagged: error >= seen.threshold,
        anomaly: if(setup.hits, do: hit == 1),
        cells:
          for {square, v, copy, c} <- cells do
            %{
              name: cell(c, setup),
              value: v,
              copy: copy,
              share: over(square, error * setup.k),
              times: over(square, elem(seen.usual, c))
            }
          end
      }
    end
  end

  defp cell(c, %{kind: :columns, names: names}), do: Enum.at(names, c)

  defp cell(c, %{kind: :steps, names: names, groups: groups}),
    do: "#{Enum.at(names, rem(c, groups))} (step #{div(c, groups) + 1})"

  defp cell(c, _setup), do: "value #{c}"

  ## Sent by a training

  @doc false
  # What an epoch needs to be measured where neither the model nor the rows are: the error of
  # each row and its distance from the mean, the error of each value of a row, and the copies of
  # the rows that are looked at. It is some 8 bytes a row, where the copies are 4 a value.
  def pack(copies, shuffled, setup, who) do
    seen = observe(copies, shuffled, setup, who)
    count = listed(setup.k)

    [worst, best] =
      for rows <- [worst(seen, count), best_copied(seen, setup, count)], do: at(rows)

    rows = Enum.uniq(worst ++ best)

    {x, copied} =
      if rows == [],
        do: {<<>>, <<>>},
        else:
          rows
          |> pick(flat!(copies, setup.x, who), setup)
          |> then(&{f32(elem(&1, 0)), f32(elem(&1, 1))})

    # (Those that are no numbers as they are.)
    errors = seen.errors || copies |> squares(setup.x, who) |> Nx.mean(axes: [1])

    {f32(errors), seen,
     %{
       shape: Tuple.to_list(setup.shape),
       varies: f32(setup.varies),
       distances: f32(setup.distances),
       usual: seen[:usual] && seen.usual |> Tuple.to_list() |> f32(),
       odd: seen[:odd] && f32(seen.odd),
       shuffled: seen.shuffled && [seen.shuffled.auc, seen.shuffled.by_mean],
       worst: s32(worst),
       best: s32(best),
       x: x,
       copied: copied
     }}
  end

  defp at(rows), do: Enum.map(rows, &elem(&1, 0))
  defp f32(%Nx.Tensor{} = t), do: t |> Nx.as_type(:f32) |> Nx.to_binary()
  defp f32(values), do: for(v <- values, into: <<>>, do: <<v::float-32-little>>)
  defp s32(values), do: for(v <- values, into: <<>>, do: <<v::32-little>>)

  @doc false
  # The same, read from the event; nil when it is not well formed.
  def unpack(%{shape: [n | rest] = shape} = sent, errors, hits)
      when is_integer(n) and n > 0 and is_list(rest) do
    k = Enum.product(rest)
    [worst, best] = for key <- [:worst, :best], do: places(sent[key], n)
    listed = worst && best && Enum.uniq(worst ++ best)
    [varies, usual, odd] = for key <- [:varies, :usual, :odd], do: floats(sent[key], k)
    distances = floats(sent[:distances], n)
    size = 4 * k * length(listed || [])

    whole? =
      k > 0 and listed != nil and varies != nil and distances != nil and
        Enum.all?([:x, :copied], &(is_binary(sent[&1]) and byte_size(sent[&1]) == size)) and
        (usual != nil or listed == [])

    if whole? do
      table = fn data ->
        if listed != [], do: data |> Nx.from_binary(:f32) |> Nx.reshape({:auto, k})
      end

      %{
        shape: List.to_tuple(shape),
        varies: varies,
        distances: distances,
        usual: usual,
        odd: odd,
        shuffled:
          with(
            [auc, by_mean] when is_number(auc) and is_number(by_mean) <- sent[:shuffled],
            do: %{auc: auc, by_mean: by_mean},
            else: (_ -> nil)
          ),
        worst: worst,
        best: best,
        at: listed |> Enum.with_index() |> Map.new(),
        x: table.(sent.x),
        copied: table.(sent.copied),
        errors: List.to_tuple(errors),
        hits: hits && List.to_tuple(hits)
      }
    end
  end

  def unpack(_sent, _errors, _hits), do: nil

  defp places(data, n) when is_binary(data) and rem(byte_size(data), 4) == 0 do
    rows = for <<i::32-little <- data>>, do: i
    if Enum.all?(rows, &(&1 < n)), do: rows
  end

  defp places(_data, _n), do: nil

  defp floats(data, count) when is_binary(data) and byte_size(data) == 4 * count and count > 0,
    do: data |> Nx.from_binary(:f32) |> Nx.to_flat_list()

  defp floats(_data, _count), do: nil

  @doc false
  # How well the anomalies come first by these errors, of all the rows there are: nil with one
  # that is no number.
  def order(errors, hits) do
    there = Enum.sum(hits)

    if Enum.all?(errors, &is_number/1),
      do: errors |> ranked(hits) |> in_order(there, length(hits) - there)
  end

  ## In words

  @doc false
  def found(%{error: nil}, _setup) do
    [
      %{
        level: :critical,
        id: :not_numbers,
        title: "The copies are not all numbers",
        detail: "Some are NaN or infinite, so there is no error to put the rows in order.",
        hint: "Did the training diverge? Tycho.Kino.Health says from which step on."
      }
    ]
  end

  def found(seen, setup) do
    column = one_column(seen, setup)

    # (Ranked by one column, nothing is said of what ties it to the others.)
    [
      in_order_of(seen),
      copies_nothing(seen),
      if(column == nil, do: copies_anything(seen)),
      column
    ]
    |> Enum.reject(&is_nil/1)
    |> Enum.sort_by(&@levels[&1.level])
  end

  defp in_order_of(%{auc: nil}), do: nil

  defp in_order_of(%{auc_range: {low, high}} = seen) do
    {less, more} = seen.against.range
    auc = "AUC #{short(seen.auc)}, #{short(low)} to #{short(high)}"
    mean = "#{short(seen.by_mean.auc)} against #{short(seen.auc)}"

    cond do
      high < 0.5 ->
        %{
          level: :warning,
          id: :upside_down,
          title: "The anomalies are copied better than the normal rows",
          detail: "A high error says that a row is normal here (#{auc}).",
          hint:
            "Were there anomalies in the training set? Are they the simpler rows, such as an " <>
              "empty picture or a machine that stopped? How they are told apart is then another."
        }

      low <= 0.5 and high < 0.7 ->
        %{
          level: :warning,
          id: :by_chance,
          title: "The anomalies do not come first",
          detail: "Their error is no higher than that of the normal rows (#{auc}).",
          hint:
            "No threshold helps here. Look at which columns are copied worse in the anomalies: " <>
              "do the inputs say anything about them?"
        }

      seen.there >= @enough and more < 0 and seen.against.better < -0.01 ->
        %{
          level: :warning,
          id: :worse_than_the_mean,
          title: "The distance from the mean tells the anomalies better",
          detail:
            "How far a row is from the mean of each column needs no model, and puts the " <>
              "anomalies before the others more often (AUC #{mean}).",
          hint:
            "The anomalies are far from the rest, and the model copies part of that distance. " <>
              "A narrower layer in the middle copies less of it."
        }

      seen.there >= @enough and less <= 0 and more < 0.03 and
          seen.average_precision < 1.2 * seen.by_mean.average_precision ->
        %{
          level: :info,
          id: :no_better_than_the_mean,
          title: "The distance from the mean tells the anomalies as well",
          detail:
            "How far a row is from the mean of each column needs no model, and puts the " <>
              "anomalies before the others as often (AUC #{mean}).",
          hint:
            "These anomalies are values far from the usual, more than usual values that do not " <>
              "go together, which is what a model would add."
        }

      true ->
        nil
    end
  end

  defp copies_nothing(%{copied: copied}) when copied == nil or copied >= 0.05, do: nil

  defp copies_nothing(seen) do
    %{
      level: :warning,
      id: :copies_nothing,
      title: "The copies are no better than the mean",
      detail:
        "Of what varies in the normal rows, #{percent(max(seen.copied, 0.0))} is in the copies: " <>
          "the error is only how far each row is from the mean.",
      hint: "Has it trained enough? Is the layer in the middle too narrow, or the rate too low?"
    }
  end

  defp copies_anything(%{shuffled: %{auc: auc, by_mean: by_mean}, copied: copied})
       when copied != nil and copied >= 0.05 do
    if auc < max(by_mean, 0.5) + 0.05 do
      %{
        level: :warning,
        id: :copies_anything,
        title: "Rows that make no sense are copied as well as the real ones",
        detail:
          "With the values of each column shuffled among the rows, the copies are worse in " <>
            "#{percent(auc)} of the pairs of a shuffled row and a real one. The distance from " <>
            "the mean, which needs no model, gives #{percent(by_mean)}.",
        hint:
          "It can find values far from the usual, and not usual values that do not go together. " <>
            "A narrower layer in the middle has to learn what ties the columns, if anything does."
      }
    end
  end

  defp copies_anything(_seen), do: nil

  defp one_column(%{columns: columns}, %{kind: kind} = setup)
       when kind != :image and length(columns) >= 4 do
    top = Enum.max_by(columns, &(&1.share || 0))

    if (top.share || 0) > 0.5 do
      spreads = spreads(setup)
      times = over(elem(spreads, top.column), median(Tuple.to_list(spreads)))

      hint =
        if times != nil and times > 3,
          do:
            "Its values vary #{short(times)} times as much as those of the others: standardize " <>
              "the columns, with the mean and the deviation of the training set.",
          else:
            "Is it a column that the others say nothing about? Without it, the error is of the " <>
              "others."

      %{
        level: :warning,
        id: :one_column,
        title: "Most of the error is of one column",
        detail:
          "#{percent(top.share)} of the error is of #{top.name}, one of #{length(columns)}: it " <>
            "is almost the only one that says which rows come first.",
        hint: hint
      }
    end
  end

  defp one_column(_seen, _setup), do: nil

  # The deviation of each column.
  defp spreads(setup) do
    setup.varies
    |> by_group(setup.groups)
    |> Tuple.to_list()
    |> Enum.map(&:math.sqrt/1)
    |> List.to_tuple()
  end

  defp median(values), do: values |> Enum.sort() |> Enum.at(div(length(values), 2))

  defp percent(v), do: "#{:erlang.float_to_binary(v * 100.0, decimals: 1)}%"

  defp short(v) when v == 0, do: "0"

  defp short(v) do
    decimals = max(2, 1 - floor(:math.log10(abs(v))))
    v |> Kernel.*(1.0) |> Float.round(min(decimals, 15)) |> to_string()
  end
end
