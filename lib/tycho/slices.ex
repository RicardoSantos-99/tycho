defmodule Tycho.Slices do
  @moduledoc """
  For whom does the model fail? The error measured on groups of examples (a slice of
  the data) instead of on all of them: by class, by range of a feature, by any group
  you give, and on the slices it finds by itself where the errors concentrate.

      tracker = Tycho.Slices.track(model, x_val, y_val,
        by: [:class, {:feature, "income"}, {"region", regions}],
        features: feature_names
      )
      # ... train, with Tycho.Axon.attach/2 ...
      Tycho.Slices.result(tracker).findings

      # after training, on predictions you have
      state = Tycho.Axon.model_state(trained)   # trained: what Axon.Loop.run/4 returned
      Tycho.Slices.find(Axon.predict(model, state, x_test), y_test, x_test)

  An average hides who pays for it: a model 95% right can be 70% right on the class
  with the fewest examples, on the oldest houses, on one hospital's scans, and an
  improvement of the average can be bought by getting worse on one of them.
  `Tycho.Kino.Slices` draws the same, live.

  ## The error

  For a classifier, the share of examples it gets wrong (the error rate); for a
  regression, the mean absolute error. The task is guessed from `y` (class indices or
  one-hot rows: classification; other numbers: regression); `task:` says it. Of a target with
  several numbers a row, the first is measured (`output:` for another). Several labels a row
  (columns of 0 and 1) are given one at a time: `y[[.., 2]]`, with that column of the
  predictions, or of the model, `Axon.nx(model, & &1[[.., 2..2]])`.

  Another error can be measured, the larger the worse: `error:` takes a function of a
  prediction and its truth, followed during training too, and `metric:` its name. It may be
  negative, and nothing is done to it: `fn p, t -> p - t end` finds where a regression says
  too much, and `fn p, t -> t - p end` where it says too little. For a classifier the
  prediction is the list of its probabilities, one per class (two for a sigmoid's output):
  `fn p, t -> 1 - Enum.at(p, t) end`. `error: :log_loss` is the one it is usually trained
  with, `-log` of the probability given to the true class: it also counts how sure a wrong
  answer was. With an error per row at hand there is `from_errors/3`.

  ## Groups given (`:by`)

    * `:class`: by the true class (classification; the default there);
    * `:target`: by quartile of the target (regression; the default there);
    * `{:feature, f}`: by quartile of a feature (`f` its index, or its name in
      `:features`), or by value when it has 8 values or fewer;
    * `{:feature, f, cuts}`: by the ranges between the given cut points;
    * `{name, labels}`: a group label per row of `x` (a list or a tensor); a measure of each row
      (more than 50 different numbers, not all whole: the brightness of a photo) is cut at its
      quartiles;
    * `{name, fun}`: `fun.(row)` gives the group of a row (its values, as a list);
    * `:length` and `{:word, "not"}`: with `:text`, by how many words it has, and by whether
      it has that one (or any of a list, `{:word, ["not", "never", "n't"]}`).

  ## Slices found

  Without being told the groups, it searches where the errors concentrate: every
  feature cut at its quartiles (or taken by value, when it has few; a column of 0 and
  1, such as a one-hot one, as its name or "not" its name), every group given (but the
  target's ranges), and every pair of them on different features ("income < 2.5 and
  INLAND = 1"). A slice is kept when it holds at least `:min_size` examples and at
  most half of them, its error is at least 1.25 times the average (when some errors are
  negative, above it by a quarter of their mean size), it stands above
  the average by more than chance would put the worst of all the slices tried (a
  Bonferroni bound at 5%: about 4.3 standard errors for 7000 slices, never under 3, in the
  tail of the errors as they are: a few rows far worse than the rest, or the only ones wrong,
  fall together by chance more often than standard errors tell), and, for a pair, when it is
  clearly worse than each of its two conditions alone. They are
  ranked by the errors they account for beyond the average (size × excess), and each is
  judged again without the examples of the slices listed before it: one that is bad only
  through their examples is left out. It is a pointer to where to look, not a proof: on a
  small set some of what it finds is chance.

  Only for tabular data (a 2-D `x`): on images the given groups are measured, and nothing is
  searched. Past 200 columns the conditions are tried one at a time and not in pairs (there
  would be millions), and only when the columns have names (`:features`) or with
  `discover: true`: the pixels of an image laid flat say nothing one by one. When `x` holds ids of words or items (see
  `Tycho.Data`), only the groups given with `:by` are combined: "word 7 ≤ 412" is not
  something to act on. `discover: true` searches its columns all the same.

  ## Texts (`:text`)

  Say what each row of `x` says, a string or the list of its tokens, and the search goes
  over the sentences instead of the ids: how many words they have, every word found in at
  least `:min_size` of them and at most half, and the pairs of those.

      Tycho.Slices.find(predictions, y, x, text: sentences)
      # The errors concentrate where the text has “but”: ...

  Words are compared in lower case; `?` and `!` count as words, the rest of the punctuation
  does not. Each slice found has then `examples`, up to 5 of its rows with the largest errors,
  and `by:` measures the lengths too unless you give it.

  ## Rows that go together (`:group`)

  The positions of one game, the visits of one patient, the frames of one video are
  alike: 40 of them are not 40 independent examples, and a few hard games are enough to
  make a feature those games share look like the cause. Say which rows go together, and
  each group counts as one:

      Tycho.Slices.find(predictions, y, x, group: {"game", game_ids})

  `:group` takes a label per row of `x` (a list or a tensor), or a function of the row, or
  `{name, either}` to name it in the text, or `{:feature, f}` for a column of `x`; a row
  labeled `nil` is on its own. What is measured is the same (the error of each slice and
  each group of `:by`); what changes is what is told from chance: the bound of the slices found, the
  groups served worst and the uncertainty drawn. Each slice gets a permutation test over the
  groups: if they were dealt to the slice at random, how often would it be this bad? One
  game that went wrong proves nothing alone, however many positions it has. It holds with
  few groups and with groups of very different sizes, where the usual cluster-robust error
  does not. Below some 15 groups hardly anything can stand out of a search over many
  slices, and the findings say so.

  Without `:group`, when errors next to each other in the data are alike, the finding of a
  slice says that it may be that.

  ## Confirming on other rows (`:confirm`)

  What is picked for being the worst of thousands looks worse than it is. `confirm: 0.5`
  keeps half of the rows aside: the search runs on the others, and each slice found is then
  measured on those it has not seen. The finding says both errors and whether it held, and
  each slice found has a `confirm` with the error there, not flattered by the choice.

      Tycho.Slices.find(predictions, y, x, group: {"game", game_ids}, confirm: 0.5)

  The rows of a group (`:group`) stay on the same side. **Say the groups if there are
  any**: with the rows split one by one, the positions of a game fall on both sides and
  confirm whatever chance found (in simulations, 96 false slices of 100, against 2 when split
  by game). Searching on fewer rows also finds less: on a small set, `:group` alone is the
  better use of them. The split is always the same one.

  ## Findings

    * a group that got worse while the average held or improved (`got_worse`);
    * groups served much worse than the average at the last epoch, and than chance puts the
      worst of as many groups (`served_worst`). By the values of a target, the ends of it are
      the worst for any model, so these two are told and are no warning;
    * the slices found (`concentrated`), or that none held on the rows kept to check
      (`not_confirmed`);
    * nothing that stands out (`even`).

  Each is a map with its `id` (above), its `level` (`"info"` or `"warning"`), a `title`, a
  `detail` with the numbers and, in most, a `hint` of what to do:

      for f <- Tycho.Slices.find(predictions, y, x, features: names).findings,
          do: IO.puts([f.level, ": ", f.title, ". ", f.detail])

      # warning: The errors concentrate where age < 0.275. 100 examples (25.0%): error rate
      # 73.0% against 18.3% overall (4.0×).

  Next to them, `found` has every slice found, the worst first: its `text`, the `rows` in it
  (their places in `x`), their `count` and `share`, their `error`, the `overall` one and the
  `lift`, how many times the one is the other.

  ## Options

  Of `track/4`, `find/4` and `Tycho.Kino.Slices.new/4`: `:by`, `:features` (the
  names of `x`'s columns), `:categories` (what the numbers of a column stand for, by its name:
  `%{"color" => ["red", "blue"]}` for a column of 0 and 1), `:text` (what each row says: a list with a string or a list of
  tokens per row, or a function of a row), `:classes` (class names), `:task`, `:discover` (`false` to
  search nothing), `:group` (the rows that go together), `:confirm` (the share of the rows
  kept to check what is found), `:error` and `:metric` (another error, and its name),
  `:min_size` (default 2% of the examples searched, at least 20), `:top` (how many slices found, default 5); for a regression, `:output` and `:inverse` as in
  `Tycho.Regression`; and of `track/4` and the widget, `:samples` (rows followed,
  default 4000, evenly spaced), `:run` and `:id`.
  """

  defmodule Tracker do
    @moduledoc false
    defstruct [:agent, :id, :setup]
  end

  alias Tycho.{Args, Permutation, Text}

  @setup_options ~w(by features categories text classes task discover group confirm error metric min_size top output
                    inverse)a
  @max_columns 200
  # The most categories in a group given.
  @categories 12
  @distinct 8

  ## Setup

  @doc false
  # x, y and the options, checked: the task, the truth per row, the groups, the
  # conditions searched. `indices` are the rows of the original data (for labels given
  # per row). `y` is {:errors, list} when the errors are given, with no truth.
  def setup!(x, y, opts, who, indices \\ nil) do
    x = Tycho.Args.tensor!(x, "x")
    n = if Nx.rank(x) == 0, do: 0, else: Nx.axis_size(x, 0)
    if n == 0, do: raise(ArgumentError, "x has no rows: there is nothing to measure")
    {task, truth} = truth!(y, x, opts, who)
    error = error!(opts[:error], task)
    # A count of examples that are wrong, shown as a percentage, or an amount?
    rate? = rate?(task, y, error)

    # The columns are read one by one: on a device each would compile a slice of its own.
    flat = if Nx.rank(x) == 2, do: Nx.backend_copy(x, Nx.BinaryBackend), else: x
    flat = Nx.reshape(flat, {n, :auto})
    columns = Nx.axis_size(flat, 1)

    names =
      opts[:features]
      |> Tycho.Args.names!("features")
      |> Tycho.Args.features(x)
      |> feature_names(columns)

    classes =
      opts[:classes] && Enum.map(Tycho.Args.names!(opts[:classes], "classes"), &to_string/1)

    text = text!(opts[:text], flat, indices, n, who)

    ctx = %{
      x: flat,
      truth: truth,
      task: task,
      names: names,
      categories: Tycho.Args.categories!(opts[:categories], opts[:features] && names),
      words: text && Enum.map(text, &Text.words/1),
      classes: classes,
      indices: indices,
      n: n
    }

    by = Keyword.get(opts, :by, default_by(task) ++ if(text, do: [:length], else: []))
    units = units!(opts[:group], ctx)
    {search, confirm} = parts!(opts[:confirm], units, n)
    groupings = Enum.map(List.wrap(by), &(&1 |> grouping!(ctx) |> count_units(units)))

    min_size = min_size!(opts[:min_size], length(search.rows))
    top = Keyword.get(opts, :top, 5)

    unless is_integer(top) and top >= 0,
      do: raise(ArgumentError, "top: must be a count, got: #{inspect(top)}")

    discover = Keyword.get(opts, :discover, :auto)

    unless discover in [:auto, true, false],
      do: raise(ArgumentError, "discover: must be true or false, got: #{inspect(discover)}")

    # A wide table is searched by one condition at a time (its pairs are millions), and
    # only when its columns have names: a pixel says nothing.
    wide? = columns > @max_columns
    named? = opts[:features] != nil or discover == true
    table? = Nx.rank(x) == 2 and (not wide? or named?)
    # A range of ids says nothing ("word 7 ≤ 412"), unless asked; the groups given do, and
    # so does the text they stand for.
    ids? = table? and discover == :auto and Tycho.Data.tokens?(x, opts)
    columns? = table? and not ids?

    searchable =
      discover != false and (columns? or text != nil or (table? and length(groupings) > 1))

    candidates =
      if searchable,
        do:
          candidates(
            groupings,
            if(columns?, do: ctx, else: %{ctx | names: []}),
            min_size,
            search.rows
          ),
        else: []

    %{
      task: task,
      metric: metric!(opts[:metric], task, rate?, error) <> output_text(y, task, opts),
      output: output_text(y, task, opts),
      error: error,
      rate?: rate?,
      n: n,
      truth: truth,
      groupings: groupings,
      units: units,
      search: search,
      confirm: confirm,
      candidates: candidates,
      searched: searchable,
      # Why the widget has none to show.
      why_not:
        cond do
          searchable -> nil
          discover == false -> "asked"
          ids? -> "ids"
          Nx.rank(x) != 2 -> "shape"
          true -> "wide"
        end,
      pairs: not (columns? and wide?),
      unsearched: if(Nx.rank(x) == 2 and wide? and not named? and discover != false, do: columns),
      text: text && text |> Text.for_client() |> List.to_tuple(),
      min_size: min_size,
      top: top,
      indices: indices || Enum.to_list(0..(n - 1))
    }
  end

  defp truth!({:errors, _}, _x, _opts, _who), do: {nil, nil}

  defp truth!(y, x, opts, who) do
    y = Tycho.Args.tensor!(y, "y")
    Tycho.Args.same_rows!(x, y)

    if opts[:output] == nil and Tycho.Args.targets(y) == :columns,
      do: Tycho.Args.one_answer!(Nx.shape(y), who, "y has shape")

    # Several labels are not numbers: the error of one of them, as one, would say little.
    if Keyword.get(opts, :task, :auto) == :auto and Tycho.Args.labels?(y) do
      if opts[:output] == nil, do: Tycho.Examples.labels!(y, who)

      raise ArgumentError,
            "#{who}: output: is one of several numbers to predict, and y has several labels a row. " <>
              "Give the label itself, y[[.., #{opts[:output]}]], with its column of the model's " <>
              "output. To measure how far its probability is from 0 or 1, add task: :regression"
    end

    case task!(y, Keyword.get(opts, :task, :auto), opts[:classes] != nil) do
      :classification -> {:classification, Tycho.Examples.labels!(y, who)}
      :regression -> {:regression, Tycho.Regression.targets!(y, opts)}
    end
  end

  # The sample's rows are evenly spaced and include the last one.
  defp text!(text, xs, indices, n, who) do
    rows = indices || Enum.to_list(0..(n - 1)//1)
    Text.rows!(text, xs, rows, Enum.max(rows, fn -> -1 end) + 1, who)
  end

  defp error!(nil, _task), do: nil
  defp error!(:log_loss, :classification), do: :log_loss
  defp error!(fun, _task) when is_function(fun, 2), do: fun

  defp error!(:log_loss, _task),
    do:
      raise(
        ArgumentError,
        "error: :log_loss is of the probability given to the true class, and this target is a number"
      )

  defp error!(other, _task),
    do:
      raise(
        ArgumentError,
        "error: expects a function of a prediction and its truth, the larger the worse " <>
          "(fn p, t -> p - t end), or :log_loss for a classifier, got: #{inspect(other)}. For " <>
          "errors you already have, one per row: Tycho.Slices.from_errors/3"
      )

  defp rate?(_task, {:errors, errors}, _), do: Enum.all?(errors, &(&1 in [0.0, 1.0]))
  defp rate?(task, _y, error), do: task == :classification and error == nil

  defp metric!(nil, _task, true, _error), do: "error rate"
  defp metric!(nil, :regression, _, nil), do: "mean absolute error"
  defp metric!(nil, _, _, :log_loss), do: "log loss"
  defp metric!(nil, _, _, _), do: "mean error"
  defp metric!(name, _, _, _) when is_binary(name) or is_atom(name), do: to_string(name)

  defp metric!(other, _, _, _),
    do: raise(ArgumentError, "metric: expects the name of the error, got: #{inspect(other)}")

  # Of a target with several columns, one is measured: which.
  defp output_text(%Nx.Tensor{} = y, :regression, opts) do
    if opts[:metric] == nil and Nx.size(y) > Nx.axis_size(y, 0),
      do: " (output #{Keyword.get(opts, :output, 0)} of #{div(Nx.size(y), Nx.axis_size(y, 0))})",
      else: ""
  end

  defp output_text(_y, _task, _opts), do: ""

  defp default_by(:classification), do: [:class]
  defp default_by(:regression), do: [:target]
  defp default_by(nil), do: []

  # With confirm:, the rows searched and the rows kept to check what is found, each a
  # %{rows, units} (units: how many groups of rows they come from). The rows that go
  # together stay on one side, or what is checked would already have been seen. Always
  # the same split for the same rows, so that every epoch is searched on the same ones.
  defp parts!(nil, units, n),
    do: {%{rows: Enum.to_list(0..(n - 1)//1), units: units && units.count}, nil}

  defp parts!(share, units, n) when is_number(share) and share > 0 and share < 1 do
    rows = Enum.to_list(0..(n - 1)//1)
    of = if units, do: &elem(units.of, &1), else: & &1
    together = rows |> Enum.group_by(of) |> Enum.sort() |> Enum.map(&elem(&1, 1))

    {shuffled, _} =
      Enum.map_reduce(together, :rand.seed_s(:exsss, {1, 2, 3}), fn rows, seed ->
        {u, seed} = :rand.uniform_s(seed)
        {{u, rows}, seed}
      end)

    {kept, searched, _} =
      shuffled
      |> Enum.sort()
      |> Enum.reduce({[], [], 0}, fn {_, rows}, {kept, searched, count} ->
        if count < share * n,
          do: {[rows | kept], searched, count + length(rows)},
          else: {kept, [rows | searched], count}
      end)

    if kept == [] or searched == [],
      do:
        raise(
          ArgumentError,
          "confirm: #{share} of #{n} rows leaves nothing to " <>
            "#{if kept == [], do: "check", else: "search"}" <>
            if(units, do: ": the rows of each #{units.name} stay together", else: "")
        )

    part = fn groups ->
      %{rows: groups |> Enum.concat() |> Enum.sort(), units: units && length(groups)}
    end

    {part.(searched), part.(kept)}
  end

  defp parts!(other, _, _),
    do:
      raise(
        ArgumentError,
        "confirm: expects the share of the rows to keep aside (0.5 for half), got: " <>
          inspect(other)
      )

  defp task!(y, :auto, named?) do
    case Tycho.Args.targets(y) do
      :classes ->
        :classification

      :columns ->
        :regression

      :column ->
        values = y |> Nx.flatten() |> Nx.to_list()

        if Enum.all?(values, &(is_number(&1) and &1 >= 0 and &1 == round(&1))) and
             (named? or length(Enum.uniq(values)) <= 50),
           do: :classification,
           else: :regression
    end
  end

  defp task!(_y, task, _named?) when task in [:classification, :regression], do: task

  defp task!(_y, task, _named?),
    do:
      raise(
        ArgumentError,
        "task must be :auto, :classification or :regression, got: #{inspect(task)}"
      )

  defp min_size!(nil, n), do: max(20, round(n * 0.02))
  defp min_size!(m, _n) when is_integer(m) and m >= 1, do: m

  defp min_size!(m, _n),
    do: raise(ArgumentError, "min_size: must be a count of examples, got: #{inspect(m)}")

  defp feature_names(nil, columns), do: for(c <- 0..(columns - 1)//1, do: "feature #{c}")

  defp feature_names(names, columns) do
    names = Enum.map(names, &to_string/1)

    unless length(names) == columns,
      do:
        raise(
          ArgumentError,
          "features: has #{length(names)} names, but x has #{columns} columns"
        )

    Tycho.Args.distinct(names)
  end

  ## Groupings

  # %{name, labels, of: a tuple with each row's group (an index) or nil, counts}
  defp grouping!(by, %{task: nil}) when by in [:class, :target],
    do:
      raise(
        ArgumentError,
        "by: #{inspect(by)} needs the truth, and errors were given: give the labels, " <>
          "{\"#{by}\", labels}"
      )

  defp grouping!(:class, %{task: :regression}),
    do: raise(ArgumentError, "by: :class needs a classification; this target is a number")

  defp grouping!(:class, ctx) do
    k = max(Enum.max(ctx.truth, fn -> 0 end) + 1, length(ctx.classes || []))
    labels = for c <- 0..(k - 1), do: class_name(ctx, c)
    finish("class", "class", labels, ctx.truth)
  end

  defp grouping!(:target, %{task: :classification}),
    do: raise(ArgumentError, "by: :target needs a regression; use :class for classes")

  defp grouping!(:target, ctx), do: by_values("target", "target", ctx.truth, nil)

  defp grouping!(by, %{words: nil}) when by == :length or elem(by, 0) == :word,
    do: raise(ArgumentError, "by: #{inspect(by)} needs to know what each row says: give text:")

  defp grouping!(:length, ctx) do
    lengths = Enum.map(ctx.words, &Text.count/1)
    cuts = lengths |> quartiles() |> Enum.map(&trunc/1)
    labels = for l <- length_labels(cuts), do: "texts of #{l}"
    finish("length", :length, labels, Enum.map(lengths, &bin(&1, cuts)))
  end

  defp grouping!({:word, words}, ctx) do
    words = List.wrap(words)

    unless words != [] and Enum.all?(words, &is_binary/1),
      do:
        raise(
          ArgumentError,
          "by: {:word, word} takes a word or a list of them, got: #{inspect(words)}"
        )

    set = MapSet.new(words, &String.downcase/1)
    quoted = words |> Enum.map(&"“#{&1}”") |> either()
    has = for row <- ctx.words, do: if(Enum.any?(row, &(&1 in set)), do: 0, else: 1)
    var = {:word, if(length(words) == 1, do: hd(MapSet.to_list(set)), else: words)}
    finish(quoted, var, ["texts with #{quoted}", "texts without #{quoted}"], has)
  end

  defp grouping!({:feature, f}, ctx), do: grouping!({:feature, f, nil}, ctx)

  defp grouping!({:feature, f, cuts}, ctx) do
    c = column!(f, ctx)
    name = Enum.at(ctx.names, c)
    values = ctx.x[[.., c]] |> Nx.to_flat_list()

    if cuts != nil and not (is_list(cuts) and cuts != [] and Enum.all?(cuts, &is_number/1)),
      do:
        raise(
          ArgumentError,
          "the cuts of #{name} must be a list of numbers, got: #{inspect(cuts)}"
        )

    case ctx.categories do
      %{^c => of} when cuts == nil -> by_category(name, {:feature, c}, values, of)
      _ -> by_values(name, {:feature, c}, values, cuts && Enum.sort(cuts))
    end
  end

  defp grouping!({name, spec}, ctx)
       when is_function(spec, 1) or is_list(spec) or is_struct(spec, Nx.Tensor),
       do: from_labels(to_string(name), row_labels!(name, spec, ctx))

  defp grouping!(spec, _ctx),
    do:
      raise(
        ArgumentError,
        "by: expects :class, :target, {:feature, f}, {:feature, f, cuts}, " <>
          "{name, labels}, {name, fun} or, with text:, :length and {:word, word}, got: " <>
          inspect(spec)
      )

  defp check_length!(name, labels, n) do
    unless length(labels) == n,
      do:
        raise(
          ArgumentError,
          "the labels of #{inspect(name)} have #{length(labels)} entries, one per row is #{n}"
        )

    labels
  end

  defp column!(f, ctx) when is_integer(f) do
    unless f >= 0 and f < length(ctx.names),
      do: raise(ArgumentError, "x has #{length(ctx.names)} columns, there is no feature #{f}")

    f
  end

  defp column!(f, ctx) do
    Enum.find_index(ctx.names, &(&1 == to_string(f))) ||
      raise ArgumentError,
            "no feature named #{inspect(f)}" <>
              if(ctx.names |> hd() |> String.starts_with?("feature "),
                do: " (give the names with features:)",
                else: "; the features are #{Enum.join(ctx.names, ", ")}"
              )
  end

  defp class_name(%{classes: classes}, c) when is_list(classes) and c < length(classes),
    do: Enum.at(classes, c)

  defp class_name(_, c), do: "class #{c}"

  defp from_labels(name, labels) do
    distinct = labels |> Enum.reject(&is_nil/1) |> Enum.uniq() |> Enum.sort()

    if measure?(distinct) do
      by_values(name, name, labels, nil)
    else
      index = distinct |> Enum.with_index() |> Map.new()
      finish(name, name, Enum.map(distinct, &label_text/1), Enum.map(labels, &index[&1]))
    end
  end

  # A number of each row, and not the name of a group: nearly every row has its own.
  defp measure?(distinct) do
    length(distinct) > 50 and Enum.all?(distinct, &is_number/1) and
      Enum.any?(distinct, &(is_float(&1) and &1 != trunc(&1)))
  end

  defp label_text(v) when is_float(v) and v == trunc(v), do: Integer.to_string(trunc(v))
  defp label_text(v) when is_binary(v), do: v
  defp label_text(v) when is_atom(v), do: Atom.to_string(v)
  defp label_text(v), do: inspect(v)

  defp by_values(name, var, values, cuts) do
    distinct = values |> Enum.uniq() |> Enum.sort()

    if cuts == nil and length(distinct) <= @distinct do
      index = distinct |> Enum.with_index() |> Map.new()
      labels = Enum.map(apart(distinct), &"#{name} = #{&1}")
      finish(name, var, labels, Enum.map(values, &index[&1]))
    else
      cuts = cuts || quartiles(values)
      labels = range_labels(name, edges(cuts, values))
      finish(name, var, labels, Enum.map(values, &bin(&1, cuts)))
    end
  end

  # The most common categories, the rest of them together.
  defp by_category(name, var, values, of) do
    values = categories(values, of)

    common =
      values |> Enum.reject(&is_nil/1) |> Enum.frequencies() |> Enum.sort_by(&{-elem(&1, 1), &1})

    shown = if length(common) > @categories, do: @categories - 1, else: @categories
    {shown, rest} = Enum.split(common, shown)
    index = shown |> Enum.map(&elem(&1, 0)) |> Enum.sort() |> Enum.with_index() |> Map.new()
    labels = index |> Enum.sort_by(&elem(&1, 1)) |> Enum.map(&"#{name} = #{elem(&1, 0)}")
    others = if rest == [], do: [], else: ["another #{name} (#{length(rest)} of them)"]
    at = Enum.map(values, &(&1 && Map.get(index, &1, map_size(index))))
    finish(name, var, labels ++ others, at)
  end

  # The name of each row's category; nil without one.
  defp categories(values, of) do
    for v <- values do
      name = if is_number(v), do: Tycho.Args.category(%{0 => of}, 0, v)
      if is_binary(name), do: name
    end
  end

  defp quartiles(values) do
    sorted = values |> Enum.filter(&is_number/1) |> Enum.sort() |> List.to_tuple()
    n = tuple_size(sorted)
    low = elem(sorted, 0)

    for q <- [0.25, 0.5, 0.75], uniq: true do
      elem(sorted, min(n - 1, round(q * (n - 1))))
    end
    |> Enum.reject(&(&1 <= low))
  end

  # Of the cuts as they are written, see edge/2.
  defp range_labels(name, []), do: ["all #{name}"]

  defp range_labels(name, edges) do
    pairs = Enum.zip(edges, tl(edges))

    ["#{name} < #{hd(edges)}"] ++
      Enum.map(pairs, fn {a, b} -> "#{a} ≤ #{name} < #{b}" end) ++
      ["#{name} ≥ #{List.last(edges)}"]
  end

  defp edges(cuts, values) do
    values = Enum.filter(values, &is_number/1)

    for cut <- cuts,
        do: edge(cut, values |> Enum.filter(&(&1 < cut)) |> Enum.max(fn -> nil end))
  end

  @doc false
  # A cut as it is written: rounded, but above the largest value `below` it and no higher than
  # it, so that whoever takes the rows by what is written takes the same ones. (The cut is one
  # of the values, and of a column with few of them many rows have it.)
  def edge(cut, below) do
    fits? = fn text ->
      {v, ""} = Float.parse(text)
      v <= cut and (below == nil or v > below)
    end

    Enum.find_value(3..17, "#{cut}", fn digits ->
      Enum.find([num(cut, digits), num(cut - unit(cut, digits), digits)], fits?)
    end)
  end

  defp unit(v, _) when v == 0, do: 0.0
  defp unit(v, digits), do: 10 ** (floor(:math.log10(abs(v))) - digits + 1) * 1.0

  # Different values, written with the digits that it takes to tell them from each other.
  defp apart(values) do
    Enum.find_value(3..17, Enum.map(values, &"#{&1}"), fn digits ->
      texts = Enum.map(values, &num(&1, digits))
      if Enum.uniq(texts) == texts, do: texts
    end)
  end

  defp length_labels([]), do: ["any length"]

  defp length_labels(cuts) do
    between = fn a, b -> if b - a == 1, do: words(a), else: "#{a} to #{b - 1} words" end

    ["fewer than #{words(hd(cuts))}"] ++
      Enum.zip_with(cuts, tl(cuts), between) ++ ["#{words(List.last(cuts))} or more"]
  end

  # "“not”, “never” or “no”"
  defp either([word]), do: word

  defp either(words) do
    {last, rest} = List.pop_at(words, -1)
    Enum.join(rest, ", ") <> " or " <> last
  end

  defp words(1), do: "1 word"
  defp words(n), do: "#{n} words"

  defp bin(v, cuts) when is_number(v), do: Enum.count(cuts, &(v >= &1))
  defp bin(_, _), do: nil

  defp finish(name, var, labels, of) do
    counts = Enum.frequencies(of)

    %{
      name: name,
      var: var,
      labels: labels,
      of: List.to_tuple(of),
      counts: for(j <- 0..(length(labels) - 1)//1, do: Map.get(counts, j, 0))
    }
  end

  ## The rows that go together

  # `group:` as %{name, of: a tuple with each row's unit (an index), count}, or nil.
  defp units!(nil, _ctx), do: nil

  defp units!(spec, ctx) do
    {name, labels} = unit_labels!(spec, ctx)

    # A row without a label is a unit of its own.
    {of, index} =
      Enum.map_reduce(labels, %{}, fn label, index ->
        key = if label == nil, do: {:alone, map_size(index)}, else: {:label, label}
        index = Map.put_new(index, key, map_size(index))
        {index[key], index}
      end)

    if map_size(index) < 2,
      do: raise(ArgumentError, "group: every row has the same label: there is nothing to compare")

    %{name: name, of: List.to_tuple(of), count: map_size(index)}
  end

  defp unit_labels!({:feature, f}, ctx) do
    c = column!(f, ctx)
    {Enum.at(ctx.names, c), ctx.x[[.., c]] |> Nx.to_flat_list()}
  end

  defp unit_labels!({name, spec}, ctx) when is_binary(name) or is_atom(name),
    do: {to_string(name), row_labels!(name, spec, ctx)}

  defp unit_labels!(spec, ctx), do: {"group", row_labels!("group", spec, ctx)}

  defp row_labels!(_name, fun, ctx) when is_function(fun, 1),
    do: ctx.x |> Nx.to_list() |> Enum.map(fun)

  defp row_labels!(name, %Nx.Tensor{} = t, ctx),
    do: row_labels!(name, Nx.to_flat_list(t), ctx)

  defp row_labels!(name, labels, ctx) when is_list(labels) do
    case ctx.indices do
      nil ->
        check_length!(name, labels, ctx.n)

      idx ->
        # The sample's rows are evenly spaced and include the last one.
        check_length!(name, labels, Enum.max(idx) + 1)
        tuple = List.to_tuple(labels)
        Enum.map(idx, &elem(tuple, &1))
    end
  end

  defp row_labels!(_name, other, _ctx),
    do:
      raise(
        ArgumentError,
        "group: expects a label per row (a list or a tensor), a function of a row, " <>
          "{name, either} or {:feature, f}, got: #{inspect(other)}"
      )

  # How many units each group of a grouping has rows from.
  defp count_units(grouping, nil), do: Map.put(grouping, :units, nil)

  defp count_units(grouping, units) do
    by_group =
      grouping.of
      |> Tuple.to_list()
      |> Enum.zip(Tuple.to_list(units.of))
      |> Enum.uniq()
      |> Enum.frequencies_by(&elem(&1, 0))

    Map.put(
      grouping,
      :units,
      for(j <- 0..(length(grouping.labels) - 1)//1, do: Map.get(by_group, j, 0))
    )
  end

  ## Conditions searched

  # Each condition: %{var, text, rows (row indices, of those searched), member (a tuple of
  # booleans, over all rows)}.
  defp candidates(groupings, ctx, min_size, searched) do
    all? = length(searched) == ctx.n
    searched? = if all?, do: nil, else: member(searched, ctx.n)
    given_columns = for %{var: {:feature, c}} <- groupings, do: c

    # The target's own ranges are left out: the errors of a regression grow with the
    # target, so they would always come first and say nothing new.
    from_groupings =
      for g <- groupings, g.var != "target", {label, j} <- Enum.with_index(g.labels) do
        {g.var, condition_text(g, label), rows_where(g.of, &(&1 == j))}
      end

    from_features =
      for c <- 0..(length(ctx.names) - 1)//1,
          c not in given_columns,
          cond <- feature_conditions(ctx, c),
          do: cond

    (from_groupings ++ from_features ++ text_conditions(ctx, groupings, min_size))
    |> Enum.map(fn {var, text, rows} ->
      seen = if all?, do: rows, else: Enum.filter(rows, &elem(searched?, &1))
      {var, text, rows, seen}
    end)
    |> Enum.filter(fn {_, _, _, seen} ->
      length(seen) >= min_size and length(seen) < length(searched)
    end)
    |> Enum.uniq_by(fn {_, _, rows, _} -> rows end)
    |> Enum.map(fn {var, text, rows, seen} ->
      %{var: var, text: text, rows: seen, member: member(rows, ctx.n)}
    end)
  end

  @doc false
  # A group as a condition. Classes without names are labeled "class 0", "class 1"...
  def condition_text(%{var: "class"}, "class " <> c), do: "class = #{c}"
  def condition_text(%{var: {:feature, _}}, label), do: label
  def condition_text(%{var: "target"}, label), do: label
  def condition_text(%{var: :length}, "texts of " <> l), do: "the text has #{l}"
  def condition_text(%{var: {:word, _}}, "texts with " <> w), do: "the text has #{w}"
  def condition_text(%{var: {:word, _}}, "texts without " <> w), do: "the text has no #{w}"
  def condition_text(%{name: name}, label), do: "#{name} = #{label}"

  # What can be said of the texts: short or long ones, and those that have a word. Not those
  # without it, which are nearly all of them.
  defp text_conditions(%{words: nil}, _groupings, _min_size), do: []

  defp text_conditions(ctx, groupings, min_size) do
    given = for g <- groupings, do: g.var
    length = grouping!(:length, ctx)
    bins = length(length.labels)

    halves =
      if bins == 4 do
        median = ctx.words |> Enum.map(&Text.count/1) |> quartiles() |> Enum.at(1) |> trunc()
        [short, long] = length_labels([median])

        [
          {:length, "the text has #{short}", rows_where(length.of, &(&1 < 2))},
          {:length, "the text has #{long}", rows_where(length.of, &(&1 >= 2))}
        ]
      else
        []
      end

    lengths =
      if :length in given,
        do: [],
        else:
          for(
            {label, j} <- Enum.with_index(length.labels),
            do: {:length, condition_text(length, label), rows_where(length.of, &(&1 == j))}
          )

    by_word =
      for {words, i} <- Enum.with_index(ctx.words), w <- Enum.uniq(words), reduce: %{} do
        acc -> Map.update(acc, w, [i], &[i | &1])
      end

    common =
      for {w, rows} <- Enum.sort(by_word),
          count = length(rows),
          count >= min_size and count * 2 <= ctx.n,
          {:word, w} not in given,
          do: {{:word, w}, "the text has “#{w}”", Enum.reverse(rows)}

    lengths ++ halves ++ common
  end

  defp feature_conditions(%{categories: categories} = ctx, c) when is_map_key(categories, c) do
    values = ctx.x[[.., c]] |> Nx.to_flat_list() |> categories(categories[c])

    # A category of a few rows is no slice, and one of nearly all of them is not one either.
    for v <- values |> Enum.reject(&is_nil/1) |> Enum.uniq() |> Enum.sort() do
      {{:feature, c}, "#{Enum.at(ctx.names, c)} = #{v}", rows_where(values, &(&1 == v))}
    end
  end

  defp feature_conditions(ctx, c) do
    name = Enum.at(ctx.names, c)
    values = ctx.x[[.., c]] |> Nx.to_flat_list() |> Enum.map(&if(is_number(&1), do: &1))
    distinct = values |> Enum.reject(&is_nil/1) |> Enum.uniq() |> Enum.sort()

    cond do
      length(distinct) < 2 ->
        []

      # A yes/no column (a one-hot one): its name, or "not" its name.
      distinct == [0.0, 1.0] or distinct == [0, 1] ->
        [
          {{:feature, c}, name, rows_where(values, &(&1 == 1))},
          {{:feature, c}, "not #{name}", rows_where(values, &(&1 == 0))}
        ]

      length(distinct) <= @distinct ->
        for {v, text} <- Enum.zip(distinct, apart(distinct)),
            do: {{:feature, c}, "#{name} = #{text}", rows_where(values, &(&1 == v))}

      true ->
        cuts = quartiles(values)
        edges = edges(cuts, distinct)
        labels = range_labels(name, edges)
        bins = Enum.map(values, &bin(&1, cuts))

        ranges =
          for {label, j} <- Enum.with_index(labels),
              do: {{:feature, c}, label, rows_where(bins, &(&1 == j))}

        halves =
          case cuts do
            [_, median, _] ->
              edge = Enum.at(edges, 1)

              [
                {{:feature, c}, "#{name} < #{edge}", rows_where(values, &(&1 < median))},
                {{:feature, c}, "#{name} ≥ #{edge}", rows_where(values, &(&1 >= median))}
              ]

            _ ->
              []
          end

        ranges ++ halves
    end
  end

  defp rows_where(values, fun) when is_tuple(values), do: rows_where(Tuple.to_list(values), fun)

  defp rows_where(values, fun) do
    for {v, i} <- Enum.with_index(values), v != nil and fun.(v), do: i
  end

  defp member(rows, n) do
    set = MapSet.new(rows)
    List.to_tuple(for i <- 0..(n - 1), do: MapSet.member?(set, i))
  end

  ## Errors

  @doc """
  The error of each example: for a classification, `predictions` are the model's
  probabilities (`{n, classes}`, or one column with that of class 1) or the predicted
  classes (a list or integers), `truth` the class of each example, and the error is 0 or
  1; for a regression, two lists of numbers, and the error is the absolute difference.
  `nil` where the prediction is not a finite number (NaN, for a classification).
  """
  def errors(:classification, predictions, truth),
    do:
      predictions
      |> predicted(truth)
      |> Enum.zip_with(truth, fn
        nil, _ -> nil
        p, t -> if p == t, do: 0.0, else: 1.0
      end)

  def errors(:regression, predictions, truth) do
    Enum.zip_with(predictions, truth, fn
      p, t when is_number(p) -> abs(p - t)
      _, _ -> nil
    end)
  end

  defp predicted(predictions, truth) do
    case classes_or_scores(predictions, truth) do
      %Nx.Tensor{} = scores -> scores |> labels_fit!(truth) |> answers()
      classes -> classes
    end
  end

  # A label that no column stands for would be counted wrong every time, in silence.
  defp labels_fit!(scores, truth) do
    k = Nx.axis_size(scores, 1)
    top = Enum.max(truth, fn -> 0 end)

    if top >= k,
      do:
        raise(
          ArgumentError,
          "a label is #{top}, but the predictions have #{k} columns, one per class " <>
            "(labels 0 to #{k - 1})"
        )

    scores
  end

  # A row with a NaN has no answer.
  defp answers(scores) do
    answers = scores |> Nx.argmax(axis: 1) |> Nx.to_list()
    bad = scores |> Nx.is_nan() |> Nx.any(axes: [1]) |> Nx.to_list()
    Enum.zip_with(answers, bad, fn answer, bad -> if bad == 0, do: answer end)
  end

  # A row of numbers per example, one per class, or the list of the predicted classes. One
  # number per example is a class when it is whole; if not, the probability of class 1.
  defp classes_or_scores(%Nx.Tensor{} = p, truth) do
    cond do
      Nx.rank(p) > 1 and Nx.axis_size(p, 1) > 1 -> p
      Nx.Type.integer?(Nx.type(p)) -> Nx.to_flat_list(p)
      Enum.max(truth, fn -> 0 end) > 1 -> p |> Nx.to_flat_list() |> classes_or_scores(truth)
      true -> Tycho.Predict.columns(p)
    end
  end

  defp classes_or_scores([p | _] = list, truth) when is_list(p),
    do: list |> Nx.tensor() |> classes_or_scores(truth)

  defp classes_or_scores(list, truth) do
    cond do
      Enum.all?(list, &(is_number(&1) and &1 == trunc(&1))) ->
        list

      Enum.max(truth, fn -> 0 end) <= 1 ->
        list |> Nx.tensor(type: :f32) |> Tycho.Predict.columns()

      true ->
        raise ArgumentError,
              "the predictions have one number per row, and it is not a class: with more than " <>
                "two classes, give one score per class. If the target is a number to predict " <>
                "(a rating, a count), say it: task: :regression"
    end
  end

  @doc false
  # The error of each example as the setup measures it: errors/3, or the function given.
  def measure(predictions, %{error: nil} = setup),
    do: errors(setup.task, predictions, setup.truth)

  def measure(predictions, %{error: :log_loss} = setup) do
    unless is_struct(predictions, Nx.Tensor),
      do: raise(ArgumentError, "error: :log_loss needs probabilities, not the predicted classes")

    predictions
    |> Tycho.Predict.probabilities()
    |> labels_fit!(setup.truth)
    |> Nx.to_list()
    |> Enum.zip_with(setup.truth, fn p, t ->
      case Enum.at(p, t) do
        p when is_number(p) -> -:math.log(max(p, 1.0e-7))
        _ -> nil
      end
    end)
  end

  def measure(%Nx.Tensor{} = probs, setup), do: probs |> Nx.to_list() |> measure(setup)

  def measure(predictions, %{error: fun} = setup) do
    Enum.zip_with(predictions, setup.truth, fn p, t ->
      if p |> List.wrap() |> Enum.all?(&is_number/1), do: number!(fun.(p, t))
    end)
  end

  defp number!(e) when is_number(e), do: e * 1.0
  defp number!(e) when e in [:nan, :infinity, :neg_infinity], do: nil

  defp number!(other),
    do: raise(ArgumentError, "error: must return a number, got: #{inspect(other)}")

  @doc false
  def predictor(model, %{task: :classification, indices: rows, truth: truth}, _opts) do
    predict = Tycho.Predict.build(model, rows)

    fn params, x ->
      probs = predict.(params, x)
      Tycho.Predict.check_classes!(truth, Nx.axis_size(probs, 1), "Tycho.Slices")
      probs
    end
  end

  def predictor(model, %{task: :regression, indices: rows}, opts),
    do: Tycho.Regression.predictor(model, opts, rows)

  ## Measuring

  @doc """
  The error overall and in each group of each grouping, from the error of each example
  (see `errors/3`) and the setup's groupings: `%{n, error, typical, groups}`, `typical` the
  mean of the errors' sizes (the same as `error`, unless some are negative), `groups` one list
  per grouping of `[count, mean error, standard deviation]` per group (`nil` for an
  empty group). `error` is `nil` when an error is.

  Also `uncertainty`, one list per grouping of `[standard error, z]` per group: the
  standard error of its mean, and how far it stands above the average in standard
  deviations; with `group:`, both over the rows that go together (see the moduledoc), the
  standard error `nil` for a group of `:by` with rows from one only. And `alike`,
  without `group:`: when neighboring rows look as if they went together,
  `%{size: rows, ratio: r}`, the mean error varying `r` times as much from one block of `size`
  rows to the next as it would if they were independent; else `nil`.
  """
  def observe(errors, %{groupings: groupings} = setup) do
    if Enum.any?(errors, &is_nil/1) do
      none = Enum.map(groupings, fn _ -> nil end)

      %{
        n: length(errors),
        missing: Enum.count(errors, &is_nil/1),
        error: nil,
        typical: nil,
        groups: none,
        uncertainty: none,
        alike: nil
      }
    else
      errs = List.to_tuple(errors)
      scale = scale(errs, setup, 0..(tuple_size(errs) - 1)//1)
      stats = Enum.map(groupings, &group_stats(&1, errs))

      %{
        n: tuple_size(errs),
        error: scale.mu,
        typical: scale.typical,
        groups: stats,
        uncertainty:
          for({g, s} <- Enum.zip(groupings, stats), do: group_uncertainty(g, s, errs, scale)),
        outside: outside(errs, setup),
        alike: if(setup[:units] == nil, do: Tycho.Alike.blocks(errors, groupings))
      }
    end
  end

  # A slice is at most half of the examples. When it is more than half that is served badly, what
  # shows is one condition that is served well: the one with the most of the error outside of it,
  # when what is outside is as bad as a slice has to be.
  defp outside(errs, %{candidates: [_ | _]} = setup) do
    scale = scale(errs, setup, setup.search.rows)
    %{n: n, mu: mu, typical: typical} = scale
    bound = bound(%{setup | confirm: nil})

    with true <- scale.sigma > 0,
         [_ | _] = wide <-
           for(
             c <- setup.candidates,
             k = length(c.rows),
             left = n - k,
             left * 2 > n,
             inside = c.rows |> Enum.map(&elem(errs, &1)) |> Enum.sum(),
             error = (mu * n - inside) / left,
             error - mu >= 0.25 * typical and (not setup.rate? or error - mu >= 0.02),
             do: %{text: c.text, member: c.member, inside: [k, inside / k], rest: [left, error]}
           ),
         best = Enum.max_by(wide, fn %{rest: [left, error]} -> left * (error - mu) end),
         [left, error] = best.rest,
         rows = fn ->
           for i <- setup.search.rows, not elem(best.member, i), do: {i, elem(errs, i)}
         end,
         true <- z(left, error, rows, scale) >= bound do
      Map.delete(best, :member)
    else
      _ -> nil
    end
  end

  defp outside(_, _), do: nil

  defp group_uncertainty(_g, stats, _errs, %{units: nil} = scale) do
    for s <- stats do
      with [c, mean, sd] <- s, do: [sd / :math.sqrt(c), z(c, mean, nil, scale)]
    end
  end

  defp group_uncertainty(g, stats, errs, scale) do
    rows =
      g.of |> Tuple.to_list() |> Enum.with_index() |> Enum.group_by(&elem(&1, 0), &elem(&1, 1))

    for {s, j} <- Enum.with_index(stats) do
      with [c, mean, _sd] <- s do
        rows = fn -> rows[j] |> Enum.map(&{&1, elem(errs, &1)}) end
        [unit_error(rows.(), mean, scale.units), z(c, mean, rows, scale)]
      end
    end
  end

  # The standard error of a mean when the rows of a unit vary together.
  defp unit_error(rows, mean, units) do
    sums = unit_sums(rows, mean, units)
    k = map_size(sums)

    if k > 1 do
      squares = for {_, {d, _}} <- sums, reduce: 0.0, do: (acc -> acc + d * d)
      :math.sqrt(squares * k / (k - 1)) / length(rows)
    end
  end

  # Per unit, the sum of its errors less the mean, and its rows.
  defp unit_sums(rows, mean, units) do
    Enum.reduce(rows, %{}, fn {i, e}, acc ->
      Map.update(acc, elem(units.of, i), {e - mean, 1}, fn {d, c} -> {d + e - mean, c + 1} end)
    end)
  end

  ## Telling a slice from chance

  # What the mean of any slice is measured against, over some rows: the mean and
  # deviation of their errors, the mean of their sizes and, with units, what each one adds
  # to the total.
  defp scale(errs, setup, rows) do
    units = setup[:units]
    list = for i <- rows, do: elem(errs, i)
    n = length(list)
    mu = Enum.sum(list) / max(1, n)
    typical = Enum.sum(Enum.map(list, &abs/1)) / max(1, n)
    sigma = :math.sqrt(max(0.0, Enum.sum(for e <- list, do: (e - mu) ** 2) / max(1, n)))
    # Sums of whole numbers (right and wrong, most of all) go one by one.
    step = if Enum.all?(list, &(&1 == trunc(&1))), do: 1.0, else: 0.0
    scale = %{n: n, mu: mu, typical: typical, sigma: sigma, units: units, step: step}

    if units,
      do: Map.put(scale, :totals, rows |> Enum.zip(list) |> unit_sums(mu, units)),
      else: Map.put(scale, :values, Permutation.values(Enum.map(list, &(&1 - mu))))
  end

  # How far the mean of `c` errors stands above the average of all, in standard
  # deviations. `rows` gives them, as {row, error}, when there are units.
  defp z(c, mean, _rows, %{units: nil} = scale) do
    %{n: n, mu: mu, sigma: sigma} = scale
    se = sigma / :math.sqrt(c) * :math.sqrt(max(0.0, (n - c) / max(1, n - 1)))
    z = if se > 0, do: (mean - mu) / se, else: 0.0

    # A normal is a poor judge of the far tail when few rows make up most of the error (few
    # are wrong, or wrong by much more than the rest): what may stand out gets the exact test.
    if z > 2, do: Permutation.rows_z(c * (mean - mu), c, scale.values, scale.step), else: z
  end

  # With units, what each one has in the slice is tested (Tycho.Permutation).
  defp z(_c, _mean, rows, scale) do
    inside = unit_sums(rows.(), scale.mu, scale.units)

    for {unit, {total, size}} <- scale.totals do
      {sum, count} = Map.get(inside, unit, {0.0, 0})
      {sum, total, count / size}
    end
    |> Permutation.z(scale.step, 2.0)
  end

  # The bound a slice must pass: the z that chance reaches in one search out of twenty
  # when it tries this many slices (Bonferroni), and never under 3. With confirm: the rows
  # kept to check tell chance apart, and asking for more here only loses real slices.
  defp bound(%{confirm: nil} = setup),
    do: max(3.0, Permutation.normal_quantile(-:math.log(0.05 / tried(setup))))

  defp bound(_setup), do: 3.0

  @doc false
  # How many slices the search can try: each condition, and each pair on different
  # features; twice, when what is below the average is searched too (`sides: 2`, as
  # Tycho.Versus does).
  def tried(setup) do
    vars = setup.candidates |> Enum.frequencies_by(& &1.var) |> Map.values()
    m = length(setup.candidates)
    pairs = if setup.pairs, do: div(m * m - Enum.sum(for(f <- vars, do: f * f)), 2), else: 0
    sides(setup) * max(1, m + pairs)
  end

  defp sides(setup), do: Map.get(setup, :sides, 1)

  # With this few units, not even a slice of the worst half of them passes the bound.
  @doc false
  def too_few_units?(%{units: nil}), do: false

  def too_few_units?(setup),
    do:
      setup.candidates != [] and
        (Permutation.one_deal(setup.search.units) < bound(setup) or
           (setup.confirm != nil and
              Permutation.one_deal(setup.confirm.units) < confirm_bound(1)))

  defp group_stats(g, errs) do
    k = length(g.labels)
    zero = List.to_tuple(List.duplicate({0, 0.0, 0.0}, k))

    acc =
      Enum.reduce(0..(tuple_size(errs) - 1)//1, zero, fn i, acc ->
        case elem(g.of, i) do
          nil ->
            acc

          j ->
            e = elem(errs, i)
            {c, s, q} = elem(acc, j)
            put_elem(acc, j, {c + 1, s + e, q + e * e})
        end
      end)

    for {c, s, q} <- Tuple.to_list(acc) do
      if c == 0, do: nil, else: [c, s / c, :math.sqrt(max(0.0, q / c - (s / c) ** 2))]
    end
  end

  ## Searching

  @doc """
  Searches where the errors concentrate (see "Slices found" in the moduledoc), from the
  error of each example and the setup: a list of `%{text, conditions, count, share,
  error, overall, lift, z, units, rows, confirm}`, `rows` being the rows of the original
  data, and `units`, with `group:`, how many of its groups those come from. `lift` is the
  error over the average (`nil` when some errors are negative).

  With `confirm:` those are of the rows searched, and `confirm` has the same of the rows
  kept to check: `%{count, units, error, overall, lift, z, rows, held}`, `held` telling
  whether the slice stands above the average there too.
  """
  def discover(errors, setup) do
    if setup.candidates == [] or Enum.any?(errors, &is_nil/1) or errors == [],
      do: [],
      else: search(List.to_tuple(errors), setup)
  end

  defp search(errs, setup) do
    scale = scale(errs, setup, setup.search.rows)
    %{n: n, mu: mu} = scale

    if scale.sigma == 0.0 do
      []
    else
      stats = fn rows ->
        {c, s} = Enum.reduce(rows, {0, 0.0}, fn i, {c, s} -> {c + 1, s + elem(errs, i)} end)
        %{count: c, error: s / c, rows: rows}
      end

      original = List.to_tuple(setup.indices)
      singles = Enum.map(setup.candidates, &Map.merge(&1, stats.(&1.rows)))
      bound = bound(setup)

      z_of = fn s ->
        z(s.count, s.error, fn -> Enum.map(s.rows, &{&1, elem(errs, &1)}) end, scale)
      end

      # The slice with its z, or nil when it is not one to keep: it must stand out, and still
      # do it in `rest`, without the rows of those picked before it. The z comes last, as it
      # costs far more than the rest: 81 columns make 100,000 slices, and once enough of the
      # largest are picked the others need none.
      judge = fn s, rest ->
        with true <- rest != [],
             left = if(length(rest) == s.count, do: s, else: stats.(rest)),
             true <- worth_telling?(left, scale, setup),
             z = z_of.(left),
             true <- z >= bound,
             z = if(left == s, do: z, else: z_of.(s)),
             true <- z >= bound do
          Map.put(s, :z, z)
        else
          _ -> nil
        end
      end

      pairs =
        for {a, i} <- if(setup.pairs, do: Enum.with_index(singles), else: []),
            b <- Enum.drop(singles, i + 1),
            a.var != b.var,
            max(a.error, b.error) > mu,
            {small, big} = if(a.count <= b.count, do: {a, b}, else: {b, a}),
            rows = Enum.filter(small.rows, &elem(big.member, &1)),
            length(rows) >= setup.min_size,
            s = stats.(rows),
            s.error - mu >= 1.25 * (max(a.error, b.error) - mu),
            do: Map.merge(s, %{conditions: [a.text, b.text], members: [a.member, b.member]})

      singles = Enum.map(singles, &Map.merge(&1, %{conditions: [&1.text], members: [&1.member]}))

      (singles ++ pairs)
      |> Enum.filter(&worth_telling?(&1, scale, setup))
      |> Enum.sort_by(&(-&1.count * (&1.error - mu)))
      |> pick(setup.top, [], Tuple.duplicate(false, tuple_size(errs)), judge)
      |> confirm(errs, stats, setup)
      |> Enum.map(fn s ->
        s
        |> told(scale, setup, original)
        |> with_few(s.rows, errs, scale, setup, original)
        |> Map.merge(%{
          text: joined(s.conditions),
          conditions: s.conditions,
          share: s.count / n,
          confirm: s.confirm
        })
        |> with_examples(s.rows, errs, setup)
      end)
    end
  end

  # "the text has “but” and 20 words or more"
  defp joined(["the text has " <> a, "the text has " <> b]), do: "the text has #{a} and #{b}"
  defp joined(conditions), do: Enum.join(conditions, " and ")

  # What the rows a slice gets most wrong say.
  defp with_examples(slice, _rows, _errs, %{text: nil}), do: slice

  defp with_examples(slice, rows, errs, setup) do
    mu = slice.overall

    worst =
      rows
      |> Enum.filter(&(elem(errs, &1) > mu))
      |> Enum.sort_by(&{-elem(errs, &1), &1})
      |> Enum.take(5)

    original = List.to_tuple(setup.indices)

    examples =
      for i <- worst,
          do: %{row: elem(original, i), text: elem(setup.text, i), error: elem(errs, i)}

    Map.put(slice, :examples, examples)
  end

  defp told(s, scale, setup, original) do
    %{
      count: s.count,
      units: setup.units && s.rows |> Enum.uniq_by(&elem(setup.units.of, &1)) |> length(),
      error: s.error,
      overall: scale.mu,
      lift:
        if(s.error && scale.mu > 0 && not signed?(scale.mu, scale.typical),
          do: s.error / scale.mu
        ),
      z: s.z,
      rows: Enum.map(s.rows, &elem(original, &1))
    }
  end

  # When a row or two hold most of the error of a slice, how much worse it is comes from them:
  # `few` has what it is without them.
  defp with_few(%{lift: lift} = slice, rows, errs, scale, %{rate?: false}, original)
       when lift != nil do
    most = max(1, div(slice.count, 100))
    worst = rows |> Enum.sort_by(&{-elem(errs, &1), &1}) |> Enum.take(most)
    total = slice.error * slice.count

    # The fewest that do.
    {k, held} =
      worst
      |> Enum.with_index(1)
      |> Enum.reduce_while({0, 0.0}, fn {i, k}, {_, sum} ->
        sum = sum + elem(errs, i)
        if sum >= 0.5 * total, do: {:halt, {k, sum}}, else: {:cont, {k, sum}}
      end)

    if held >= 0.5 * total do
      top = Enum.take(worst, k)
      error = (total - held) / (slice.count - k)
      overall = (scale.mu * scale.n - held) / (scale.n - k)

      Map.put(slice, :few, %{
        rows: Enum.map(top, &elem(original, &1)),
        share: held / total,
        error: error,
        overall: overall,
        lift: if(overall > 0, do: error / overall)
      })
    else
      slice
    end
  end

  defp with_few(slice, _rows, _errs, _scale, _setup, _original), do: slice

  @doc false
  # Some errors are negative: their mean is smaller than the mean of their sizes.
  def signed?(mean, typical), do: typical - mean > 1.0e-9 * typical

  # Clearly worse than the average: by a quarter of the size the errors have (a quarter of
  # the average, when none is negative).
  defp worth_telling?(s, %{mu: mu, n: n, typical: typical}, setup) do
    s.count >= setup.min_size and s.count * 2 <= n and s.error - mu >= 0.25 * typical and
      (not setup.rate? or s.error - mu >= 0.02)
  end

  # Each slice found, measured on the rows the search did not see: one question per
  # slice, instead of the thousands the search asked.
  defp confirm(found, _errs, _stats, %{confirm: nil}),
    do: Enum.map(found, &Map.put(&1, :confirm, nil))

  defp confirm(found, errs, stats, setup) do
    scale = scale(errs, setup, setup.confirm.rows)
    original = List.to_tuple(setup.indices)

    for s <- found do
      there =
        case Enum.filter(setup.confirm.rows, fn i -> Enum.all?(s.members, &elem(&1, i)) end) do
          [] ->
            %{count: 0, error: nil, rows: [], z: 0.0}

          rows ->
            here = stats.(rows)
            z = z(here.count, here.error, fn -> Enum.map(rows, &{&1, elem(errs, &1)}) end, scale)
            Map.put(here, :z, z)
        end

      told = told(there, scale, setup, original)
      bound = confirm_bound(length(found) * sides(setup))
      Map.put(s, :confirm, Map.put(told, :held, there.z >= bound))
    end
  end

  # Chance makes one of the slices found pass this in one search out of twenty.
  defp confirm_bound(found), do: Permutation.normal_quantile(-:math.log(0.05 / found))

  # The best slices, each judged without the rows of those picked before it: a slice
  # that is bad only through the rows of a better one says nothing more.
  defp pick(_, 0, picked, _, _), do: Enum.reverse(picked)
  defp pick([], _, picked, _, _), do: Enum.reverse(picked)

  defp pick([s | rest], left, picked, covered, judge) do
    case judge.(s, Enum.reject(s.rows, &elem(covered, &1))) do
      nil ->
        pick(rest, left, picked, covered, judge)

      s ->
        here = MapSet.new(s.rows)

        covered =
          covered
          |> Tuple.to_list()
          |> Enum.with_index(&(&1 or MapSet.member?(here, &2)))
          |> List.to_tuple()

        pick(rest, left - 1, [s | picked], covered, judge)
    end
  end

  @doc false
  # The errors of an epoch kept small (4 bytes each), or nil when one is missing.
  def pack(errors) do
    if Enum.any?(errors, &is_nil/1),
      do: nil,
      else: for(e <- errors, into: <<>>, do: <<e::float-32-native>>)
  end

  @doc false
  # The error of a slice found (its rows in the original data) at each epoch, from the
  # packed errors by epoch: [[epoch, mean], ...].
  def history(slice, setup, by_epoch) do
    position = setup.indices |> Enum.with_index() |> Map.new()
    rows = Enum.map(slice.rows, &position[&1])

    for {epoch, packed} <- by_epoch, packed != nil do
      sum =
        Enum.reduce(rows, 0.0, fn i, acc ->
          <<_::binary-size(i * 4), e::float-32-native, _::binary>> = packed
          acc + e
        end)

      [epoch, sum / max(1, length(rows))]
    end
  end

  ## Analysis

  @doc """
  The analysis of the observations so far (each one `observe/2`'s with its `:epoch`),
  with the slices found at the last one: `%{epochs, last, found, findings}`.
  """
  def analyze(observations, setup, found \\ []) do
    now = List.last(observations)
    observations = Enum.filter(observations, &is_number(&1.error))
    last = List.last(observations)

    %{
      epochs: Enum.map(observations, & &1.epoch),
      last: last,
      found: found,
      findings:
        if(now != nil and now.error == nil and now.n > 0,
          do: [not_finite(now)],
          else: findings(observations, setup, found)
        )
    }
  end

  @doc false
  def findings([], _setup, _found), do: []

  def findings(observations, setup, found) do
    last = List.last(observations)

    worse = worse_findings(observations, setup)
    worst = worst_findings(last, setup)
    concentrated = found_findings(found, setup, last)

    case worse ++ worst ++ concentrated do
      [] -> [even_finding(last, setup)]
      list -> list
    end
  end

  defp not_finite(%{n: n, missing: k}) do
    %{
      id: "not_finite",
      level: "critical",
      title: "Predictions that are not numbers",
      detail: "#{k} of #{n} are NaN or infinite, so there is no error to measure.",
      hint: "NaN in the weights or in the rows of x?"
    }
  end

  # A group that ends worse than it has been, while the average has not. From one epoch to the
  # next the groups trade errors (two classes, when the threshold between them moves), so a
  # quarter of the epochs at the end are compared with the best quarter before: not with the
  # best epoch, which is lucky for some group every time. All the groups told of are compared
  # with the same moment, or two that only trade errors would both have got worse.
  defp worse_findings(observations, setup) when length(observations) >= 5 do
    window = max(3, div(length(observations), 4))
    last = List.last(observations)
    overall = Enum.map(observations, & &1.error)

    for {g, gi} <- Enum.with_index(setup.groupings),
        groups =
          for(
            j <- 0..(length(g.labels) - 1)//1,
            series = Enum.map(observations, &stat(&1, gi, j)),
            Enum.all?(series, & &1),
            [count, _, _] = List.last(series),
            count >= 10,
            se = standard_error(last, gi, j, g),
            se != nil,
            do: %{
              label: Enum.at(g.labels, j),
              se: se,
              count: if(setup.rate?, do: count),
              errors: Enum.map(series, &Enum.at(&1, 1)),
              default: default(series, observations, g, setup)
            }
          ),
        hits =
          for(
            x <- groups,
            {_, at} <- List.wrap(best(x, window)),
            change = change(x, at, window, overall),
            worse?(change, setup, last),
            do: Map.put(change, :at, at)
          ),
        hits != [] do
      top = Enum.max_by(hits, & &1.rise)
      changes = for x <- groups, x.label != top.label, do: change(x, top.at, window, overall)
      also = changes |> Enum.filter(&worse?(&1, setup, last)) |> Enum.sort_by(&(-&1.rise))

      gained =
        changes |> Enum.filter(&(-&1.rise > 2 * &1.se)) |> Enum.min_by(& &1.rise, fn -> nil end)

      from_to = &"#{Args.shown(&1.label)} (#{value(setup, &1.before)} → #{value(setup, &1.now)})"
      # Counted from 1, as everywhere they are read.
      epochs = Enum.map(observations, &(&1.epoch + 1))

      %{
        id: "got_worse",
        level: if(g.var == "target", do: "info", else: "warning"),
        title: "#{Args.shown(top.label)} got worse#{while_the_average(top, setup, last)}",
        detail:
          "Its #{setup.metric} went from #{value(setup, top.before)} (epochs " <>
            "#{Enum.at(epochs, top.at - window + 1)} to #{Enum.at(epochs, top.at)}) to " <>
            "#{value(setup, top.now)} (the last #{window}); overall from " <>
            "#{value(setup, top.overall_before)} to #{value(setup, top.overall_now)}." <>
            if(also != [],
              do: " Also: #{also |> Enum.take(2) |> Enum.map_join(", ", from_to)}.",
              else: ""
            ) <> if(gained, do: " Meanwhile #{from_to.(gained)} improved.", else: ""),
        hint: worse_hint(g, gained != nil or top.overall_now <= top.overall_before)
      }
    end
  end

  defp worse_findings(_, _), do: []

  # A network starts by saying about the average, which is right for the values near it: to
  # tell the others apart is paid by those.
  defp worse_hint(%{var: "target"}, true),
    do:
      "Perhaps what it learned of the other values cost this one, as happens when a model leaves the " <>
        "average, where a network starts. It matters if this value matters more: give it a " <>
        "weight in the loss."

  # That one lost to the others is not measured here, only that both happened.
  defp worse_hint(g, others?) do
    cond do
      others? and g.var == "class" ->
        "The others may have improved at its expense: Tycho.Kino.Confusion shows which ones it " <>
          "is taken for. If it lasts, and this class matters more: "

      others? ->
        "The others improved in the same epochs, perhaps at its expense. If it lasts, and " <>
          "these examples matter more: "

      true ->
        "The last epochs did not help, and it least of all. What may help: "
    end <>
      "more examples of it, a weight in the loss" <>
      if(g.var == "class", do: ", another threshold for the decision", else: "") <>
      ", or stopping earlier."
  end

  defp while_the_average(%{overall_before: before, overall_now: now}, setup, last) do
    luck = if setup.rate?, do: 2 * rate_error(before, %{count: last.n}), else: 0.0

    cond do
      value(setup, now) == value(setup, before) ->
        " while the average held"

      # In a rate, less than this is a handful of answers. In 2000 examples, from 37.6% to
      # 34.0% is not.
      now <= before and (not setup.rate? or before - now > min(0.1 * before, luck)) ->
        " while the average improved"

      now <= before ->
        " while the average held"

      # (From 1% to 2.7% is 1.7 points, and nearly three times as much.)
      now - before <= min(threshold(setup, before, last), 0.25 * abs(before)) and
          (not setup.rate? or now - before <= luck) ->
        " while the average held"

      true ->
        ", more than the average"
    end
  end

  # From the window that ends at `at` to the last one, for a group and for all the examples.
  defp change(x, at, window, overall) do
    before = fn values -> values |> Enum.slice(at - window + 1, window) |> mean() end
    now = fn values -> values |> Enum.take(-window) |> mean() end

    %{
      label: x.label,
      se: max(x.se, rate_error(before.(x.errors), x)),
      before: before.(x.errors),
      now: now.(x.errors),
      rise: now.(x.errors) - before.(x.errors),
      overall_before: before.(overall),
      overall_now: now.(overall)
    }
  end

  # Of a rate. With all the examples right, or all wrong, the spread of the errors is 0, as
  # if there were no luck in it: one more of each gives it back (Agresti and Coull).
  defp rate_error(_error, %{count: nil}), do: 0.0

  defp rate_error(error, %{count: n}) do
    p = (error * n + 1) / (n + 2)
    :math.sqrt(p * (1 - p) / (n + 2))
  end

  defp worse?(c, setup, last) do
    # An error below 0 that comes closer to the average is no loss to tell.
    c.rise > 2 * c.se and
      c.rise > threshold(setup, c.before, last) and
      c.rise > 2 * max(c.overall_now - c.overall_before, 0.0) and
      (c.now > c.overall_now or not signed?(last.error, last.typical))
  end

  defp best(%{errors: values, default: default}, window) do
    values
    |> Enum.zip(default)
    |> Enum.chunk_every(min(window, length(values)), 1, :discard)
    |> Enum.with_index()
    |> Enum.reject(fn {chunk, _} -> Enum.any?(chunk, &elem(&1, 1)) end)
    |> Enum.map(fn {chunk, i} ->
      {chunk |> Enum.map(&elem(&1, 0)) |> mean(), i + length(chunk) - 1}
    end)
    |> Enum.min_by(&elem(&1, 0), fn -> nil end)
  end

  # At which epochs a class was the answer to nearly everything: hardly wrong itself, and
  # the rest nearly all wrong. A network starts there when one class is the commonest, and
  # leaving it behind is learning, not getting worse at that class.
  defp default(series, observations, %{var: "class"}, %{rate?: true, n: n}) do
    for {[count, error, _], obs} <- Enum.zip(series, observations) do
      others = n - count
      others > 0 and error <= 0.1 and (obs.error * n - error * count) / others >= 0.9
    end
  end

  defp default(series, _observations, _g, _setup), do: Enum.map(series, fn _ -> false end)

  defp threshold(%{rate?: true}, _best, _last), do: 0.02

  defp threshold(_setup, best, last),
    do: 0.1 * if(signed?(last.error, last.typical), do: last.typical, else: best)

  defp stat(obs, gi, j), do: obs.groups |> Enum.at(gi) |> then(&(&1 && Enum.at(&1, j)))

  # The standard error of a group's mean at an epoch. With units, only from 5 of them:
  # with fewer it says too little.
  defp standard_error(obs, gi, j, g) do
    if g.units == nil or Enum.at(g.units, j) >= 5,
      do: obs.uncertainty |> Enum.at(gi) |> Enum.at(j) |> hd()
  end

  # Above the average by more than chance puts the worst of all these groups, one time in
  # twenty: of 60 regions, some is always two standard errors above. With units, not from
  # one of them alone.
  defp stands_out?(last, gi, j, g, setup) do
    groups = setup.groupings |> Enum.map(&length(&1.labels)) |> Enum.sum()
    bound = max(2.0, Permutation.normal_quantile(-:math.log(0.05 / groups)))

    (g.units == nil or Enum.at(g.units, j) > 1) and
      last.uncertainty |> Enum.at(gi) |> Enum.at(j) |> List.last() >= bound
  end

  # Of a group too small for the normal curve (a rare class with 9 examples), wrong more often
  # than the binomial gives by chance, with the same bar. Not with units: they go together.
  defp small_stands_out?(count, e, last, g, %{rate?: true} = setup) do
    groups = setup.groupings |> Enum.map(&length(&1.labels)) |> Enum.sum()

    count in 3..9 and g.units == nil and
      binomial_tail(count, round(e * count), last.error) < 0.05 / groups
  end

  defp small_stands_out?(_count, _e, _last, _g, _setup), do: false

  # The chance of `k` or more in `n`, each with probability `p`.
  defp binomial_tail(n, k, p) do
    Enum.sum_by(k..n//1, fn i ->
      choose = Enum.reduce(1..i//1, 1.0, fn j, acc -> acc * (n - j + 1) / j end)
      choose * :math.pow(p, i) * :math.pow(1 - p, n - i)
    end)
  end

  defp worst_findings(last, setup) do
    %{error: overall} = last

    for {g, gi} <- Enum.with_index(setup.groupings),
        hits =
          for(
            {label, j} <- Enum.with_index(g.labels),
            [count, e, sd] <- [stat(last, gi, j)],
            count >= 3,
            far_worse?(e, last, setup),
            (count >= 10 and stands_out?(last, gi, j, g, setup)) or
              small_stands_out?(count, e, last, g, setup),
            do: %{
              label: label,
              at: j,
              count: count,
              error: e,
              # The largest is at least the sum of the squares over the sum.
              one?: e > 0 and not setup.rate? and sd ** 2 + e ** 2 >= 0.25 * count * e ** 2,
              units: g.units && Enum.at(g.units, j)
            }
          ),
        hits != [] do
      top = Enum.sort_by(hits, &(-&1.error))
      h = hd(top)

      %{
        id: "served_worst",
        level:
          if(g.var != "target" and h.error - overall >= room(last, setup) and not h.one?,
            do: "warning",
            else: "info"
          ),
        title:
          "Served worst by #{g.name}: " <>
            (top |> Enum.take(3) |> Enum.map_join(", ", &Args.shown(&1.label))),
        detail:
          Enum.map_join(Enum.take(top, 3), "; ", fn h ->
            "#{Args.shown(h.label)}: #{value(setup, h.error)} (#{h.count} examples#{units_text(h, setup, setup.units)}#{if h.one?, do: ", a quarter of it or more in one"})"
          end) <>
            " against #{value(setup, overall)} overall#{setup[:output]}" <>
            if(length(top) > 3, do: ", and #{length(top) - 3} more.", else: ".")
      }
      |> look_first(last, setup)
      |> ends(g, Enum.take(top, 3))
    end
  end

  defp look_first(finding, %{error: error}, %{rate?: true, task: :classification} = setup)
       when error >= 0.5 do
    if setup.error == nil and setup.truth != nil,
      do:
        Map.put(
          finding,
          :hint,
          "It is wrong in half of all the examples or more: look at the model before these."
        ),
      else: finding
  end

  defp look_first(finding, _last, _setup), do: finding

  # Of a model that says all that can be known, the ends of the target are the worst too: what
  # it says of a 1 is the average of the rows like it, and few of those are a 1.
  defp ends(%{detail: detail} = finding, %{var: "target", labels: labels}, shown) do
    n = length(labels)
    near = max(1, round(n / 4))

    expected =
      if Enum.all?(shown, &(&1.at < near or &1.at >= n - near)),
        do:
          " Expected at the ends of a target: a model that knows part of it says something " <>
            "nearer the average.",
        else: ""

    Map.merge(finding, %{
      detail: detail <> expected,
      hint: "Tycho.Kino.Regression shows whether it could say better, by what it says."
    })
  end

  defp ends(finding, _g, _shown), do: finding

  defp found_findings([], _setup, _last), do: []

  defp found_findings(found, %{confirm: nil} = setup, last) do
    [s | rest] = found
    more = if rest == [], do: "", else: " #{slices(length(rest), "more ")} below."

    [
      concentrated(
        s,
        "#{where(s, setup)}." <> few_text(s, setup) <> more <> alike_text(last, setup)
      )
    ]
  end

  defp found_findings(found, setup, last) do
    aside = "the #{length(setup.confirm.rows)} rows kept to check"

    case Enum.split_with(found, & &1.confirm.held) do
      {[], [s | _]} ->
        [
          %{
            id: "not_confirmed",
            level: "info",
            title: "The slices found did not hold on the rows kept to check",
            detail:
              "The errors seemed to concentrate where #{s.text}: #{where(s, setup)}. But on " <>
                "#{aside}: #{there(s, setup)}, no more than chance would do.",
            hint: "Not a finding. If it still seems likely, look again with more examples."
          }
        ]

      {[s | rest], failed} ->
        more = if rest == [], do: "", else: " #{slices(length(rest), "more ")} confirmed below."

        not_held =
          if failed == [], do: "", else: " #{slices(length(failed), "")} found did not hold."

        [
          concentrated(
            s,
            "#{where(s, setup)}. Confirmed on #{aside}: #{there(s, setup)}." <>
              more <> not_held <> alike_text(last, setup)
          )
        ]
    end
  end

  # How much worse is judged where the slice was not chosen for it.
  defp concentrated(s, detail) do
    at = s.confirm || s[:few] || s

    detail =
      case s[:examples] do
        [e | _] -> detail <> " Row #{e.row}, for one: “#{Text.clip(e.text, 90)}”."
        _ -> detail
      end

    %{
      id: "concentrated",
      level: if(at.lift && at.lift >= 2, do: "warning", else: "info"),
      title: "The errors concentrate where #{s.text}",
      detail: detail,
      hint:
        "Look at these examples: too few of them in training, a feature the model cannot " <>
          "use there, or labels noisier there."
    }
  end

  defp few_text(%{few: few}, setup) do
    who =
      case few.rows do
        [row] -> "Row #{row} alone has"
        [row | _] = rows -> "#{length(rows)} of them (row #{row} the most) have"
      end

    " #{who} #{pct(few.share)} of its error: without #{if match?([_], few.rows), do: "it", else: "them"}, " <>
      "#{value(setup, few.error)} against #{value(setup, few.overall)}#{above_text(few)}."
  end

  defp few_text(_, _), do: ""

  defp slices(1, more), do: "1 #{more}slice"
  defp slices(n, more), do: "#{n} #{more}slices"

  defp where(s, setup),
    do:
      "#{s.count} examples (#{pct(s.share)}#{units_text(s, setup, setup.search)}): " <>
        against(s, setup)

  defp there(%{confirm: %{count: 0}}, _setup), do: "no example of it"

  defp there(%{confirm: c}, setup) do
    lift = if c.lift, do: "#{:erlang.float_to_binary(c.lift, decimals: 1)}×; ", else: ""

    "#{value(setup, c.error)} against #{value(setup, c.overall)} " <>
      "(#{lift}#{c.count} examples#{units_text(c, setup, setup.confirm)})"
  end

  defp against(s, setup),
    do:
      "#{setup.metric} #{value(setup, s.error)} against #{value(setup, s.overall)} " <>
        "overall#{above_text(s)}"

  # `part`: the rows `s` is of, with how many units they come from.
  defp units_text(%{units: units}, %{units: %{name: name}}, part),
    do: "; #{name}: #{units} of #{part[:count] || part[:units]}"

  defp units_text(_, _, _), do: ""

  # Nobody said which rows go together, and the errors look as if some did.
  defp alike_text(%{alike: %{size: size, ratio: ratio}}, setup) do
    " Errors next to each other in the data are alike (their mean varies " <>
      "#{:erlang.float_to_binary(ratio, decimals: 1)} times as much from one block of #{size} " <>
      "rows to the next as it would if the rows were independent): if those rows go together " <>
      "(a game, a patient), say it with group:, or this may be chance" <>
      if(setup.confirm, do: ", on the rows kept to check too.", else: ".")
  end

  defp alike_text(_, _), do: ""

  defp even_finding(%{outside: %{inside: [k, good], rest: [left, bad]} = o}, setup) do
    %{
      id: "outside",
      level: if(good == 0 or bad / good >= 2, do: "warning", else: "info"),
      title: "Most of the examples are served worse than those where #{o.text}",
      detail:
        "#{setup.metric} #{value(setup, bad)} in the #{left} examples outside of it, against " <>
          "#{value(setup, good)} in the #{k} where #{o.text}.",
      hint:
        "Look at what the others have that these do not: a source, a kind of example, a feature " <>
          "the model cannot use there."
    }
  end

  defp even_finding(last, setup) do
    # A slice holds at least min_size of the examples, and at most half of them.
    none? = setup.searched and setup.candidates == []
    short? = setup.searched and length(setup.search.rows) < 4 * setup.min_size

    searched =
      if setup.searched and not none?,
        do: " nor among the #{length(setup.candidates)} conditions searched#{alone(setup)}",
        else: ""

    few? = setup.searched and too_few_units?(setup)
    unsure = unsure(last, setup)
    poor = poor(last, setup)

    %{
      id: "even",
      level:
        if(few? or none? or short? or unsure != nil or poor != nil, do: "info", else: "good"),
      title: "No group stands out",
      detail:
        "No group given is served much worse than the average#{much(last, setup)}#{searched} " <>
          "(#{setup.metric} #{value(setup, last.error)} overall), beyond what chance does." <>
          (poor || "") <>
          if(unsure,
            do:
              " The worst is #{unsure.label}: #{value(setup, unsure.error)} in " <>
                "#{unsure.count} examples, too few to tell.",
            else: ""
          ) <>
          if(few?,
            do:
              " But with rows from #{setup.units.count} groups only (#{setup.units.name}), no " <>
                "slice searched could be told from chance.",
            else: ""
          ) <>
          cond do
            none? ->
              " No condition on x could be searched: a slice has at least #{setup.min_size} " <>
                "examples (min_size:) and at most half of them."

            short? ->
              " With #{length(setup.search.rows)} examples that is no proof: a condition was " <>
                "searched only where it holds for #{setup.min_size} of them or more (min_size:), " <>
                "and a part of x with fewer may be served badly."

            setup.searched ->
              " Conditions of fewer than #{setup.min_size} examples were not searched (min_size:), " <>
                "and those of more than half of them only one by one."

            true ->
              ""
          end <> unsearched(setup)
    }
  end

  # Served alike, and all of them badly.
  defp poor(%{error: error}, %{rate?: true, task: :classification, error: nil, truth: truth})
       when error >= 0.5 and truth != nil,
       do: " That is half of the answers or more: look at the model before the parts of x."

  defp poor(%{error: error}, %{task: :regression, error: nil, truth: [y, _ | _] = truth})
       when is_number(y) do
    middle = truth |> Enum.sort() |> Enum.at(div(length(truth), 2))
    always = truth |> Enum.map(&abs(&1 - middle)) |> mean()

    if error > always and always > 0,
      do:
        " It is far off everywhere: always saying #{num(middle)} would have #{num(always)}. Look " <>
          "at the model before the parts of x (Tycho.Kino.Regression)."
  end

  defp poor(_, _), do: nil

  # The worst of the groups that would be told of if they had more examples.
  defp unsure(last, setup) do
    for {g, gi} <- Enum.with_index(setup.groupings),
        {label, j} <- Enum.with_index(g.labels),
        [count, e, _] <- [stat(last, gi, j)],
        count >= 5 and far_worse?(e, last, setup) do
      %{label: "#{g.name} #{Args.shown(label)}", count: count, error: e}
    end
    |> Enum.max_by(& &1.error, fn -> nil end)
  end

  defp far_worse?(e, %{error: overall, typical: typical} = last, setup),
    do: typical > 0 and e - overall >= far(last, setup)

  # Clearly worse than the average, for a group given: by half of the size the errors have.
  defp far(last, %{rate?: true} = setup), do: max(0.5 * room(last, setup), 0.02)
  defp far(last, setup), do: 0.5 * room(last, setup)

  # A rate ends at 100%: of a model wrong in 78% of all, no group could be worse by half of
  # that, not even one with every answer wrong. There it is by half of what is left.
  defp room(%{error: overall, typical: typical}, %{rate?: true}), do: min(typical, 1 - overall)
  defp room(%{typical: typical}, _setup), do: typical

  defp much(%{error: overall, typical: typical} = last, setup) when typical > 0 do
    bar = overall + far(last, setup)

    if setup.rate? and bar > 1, do: "", else: " (#{value(setup, bar)} or more)"
  end

  defp much(_, _), do: ""

  @doc false
  def alone(%{pairs: true}), do: ""
  def alone(_setup), do: " (one at a time: with over #{@max_columns} columns, not in pairs)"

  @doc false
  def unsearched(%{unsearched: nil}), do: ""

  def unsearched(%{unsearched: columns}),
    do:
      " The #{columns} columns of x were not searched: over #{@max_columns}, they need names " <>
        "(features:) or discover: true."

  defp above_text(%{lift: nil}), do: ""
  defp above_text(%{lift: l}), do: " (#{:erlang.float_to_binary(l, decimals: 1)}×)"

  defp value(%{rate?: true}, v), do: pct(v)
  defp value(_setup, v), do: num(v)

  # With a rare class, 0.04% of errors is not none.
  defp pct(v) when v > 0 and v < 0.001,
    do: "#{:erlang.float_to_binary(max(v * 100.0, 0.01), decimals: 2)}%"

  defp pct(v), do: "#{:erlang.float_to_binary(v * 100.0, decimals: 1)}%"

  defp mean([]), do: 0.0
  defp mean(list), do: Enum.sum(list) / length(list)

  @doc false
  def num(v, digits \\ 3)
  def num(v, _digits) when is_integer(v), do: Integer.to_string(v)

  def num(v, digits) when is_float(v) do
    cond do
      v == trunc(v) and abs(v) < 1.0e6 ->
        Integer.to_string(trunc(v))

      v == 0.0 ->
        "0"

      abs(v) >= 1.0e6 or abs(v) < 1.0e-3 ->
        :erlang.float_to_binary(v, [{:scientific, digits - 1}])

      true ->
        places = min(max(0, digits - 1 - floor(:math.log10(abs(v)))), 15)
        v |> Float.round(places) |> :erlang.float_to_binary(decimals: places) |> trim()
    end
  end

  def num(v, _digits), do: inspect(v)

  defp trim(s) do
    if String.contains?(s, "."),
      do: s |> String.trim_trailing("0") |> String.trim_trailing("."),
      else: s
  end

  ## After training

  @doc """
  Measures predictions you already have: `predictions` as in `errors/3` (for a
  classification, the probabilities; for a regression, the model's output, a tensor or
  a list), against `y`, with `x` for the groups and the search. Returns
  `%{task, metric, n, error, group, groupings, found, findings}`, `groupings` each with its
  `name`, `labels`, `counts` and `errors` (the mean error per group), and `group` the
  `%{name, count}` of the rows that go together (`nil` without `group:`).
  """
  def find(predictions, y, x, opts \\ []) do
    Tycho.Args.options!(opts, @setup_options, "Tycho.Slices.find/4")
    setup = setup!(x, y, opts, "Tycho.Slices")

    predictions
    |> predictions!(setup, opts)
    |> prediction_values(setup, opts)
    |> measure(setup)
    |> summary(setup)
  end

  # As many as the rows, and a classifier's when they look like one: y with a -1 or a 1.5
  # among class labels would otherwise be measured as a regression, on the first column.
  defp predictions!(p, setup, opts) do
    t = if is_list(p) and match?([[_ | _] | _], p), do: Nx.tensor(p), else: p

    rows =
      if is_list(t), do: length(t), else: if(Nx.rank(t) == 0, do: 1, else: Nx.axis_size(t, 0))

    if rows != setup.n,
      do: raise(ArgumentError, "the predictions have #{rows} rows, and x and y have #{setup.n}")

    if is_struct(t, Nx.Tensor) and opts[:output] == nil,
      do: Tycho.Args.one_answer!(Nx.shape(t), "Tycho.Slices", "the predictions have shape")

    if setup.task == :regression and Keyword.get(opts, :task, :auto) == :auto and
         probabilities?(t) do
      bad = Enum.find(setup.truth, &(not (&1 >= 0 and &1 == round(&1))))

      raise ArgumentError,
            "the predictions are probabilities, one column per class, and y " <>
              if(bad,
                do: "has #{num(bad)}, which is not a class (they are counted from 0)",
                else: "has more than 50 different values: name the classes (classes:)"
              ) <> ". If y is a number to predict, say it: task: :regression"
    end

    p
  end

  defp probabilities?(%Nx.Tensor{} = t) do
    Nx.rank(t) == 2 and Nx.axis_size(t, 1) > 1 and
      (
        ok = Nx.logical_and(Nx.greater_equal(t, 0), Nx.less_equal(t, 1))
        sums = t |> Nx.sum(axes: [1]) |> Nx.subtract(1) |> Nx.abs()
        Nx.to_number(Nx.all(ok)) == 1 and Nx.to_number(Nx.all(Nx.less(sums, 0.01))) == 1
      )
  end

  defp probabilities?(_), do: false

  @doc """
  Like `find/4`, from errors you already have: a list or a tensor with one per row of `x`,
  the larger the worse. They can be negative (what was lost against a reference that is
  sometimes beaten), and nothing is done to them: `find/4` on their absolute values would
  inflate every mean.

      Tycho.Slices.from_errors(regrets, x, metric: "regret", features: names)

  `:metric` names them in the text ("mean error" by default). When all are 0 or 1 they are
  shown as a rate. The options are those of `find/4`, less those about the predictions;
  there is no true value, so `:by` takes features and labels, not `:class` or `:target`.
  """
  def from_errors(errors, x, opts \\ []) do
    Tycho.Args.options!(
      opts,
      @setup_options -- ~w(classes task error output inverse)a,
      "Tycho.Slices.from_errors/3"
    )

    errors = given_errors!(errors, Nx.axis_size(Tycho.Args.tensor!(x, "x"), 0))
    summary(errors, setup!(x, {:errors, errors}, opts, "Tycho.Slices"))
  end

  @doc false
  def given_errors!(errors, n) do
    errors = if is_struct(errors, Nx.Tensor), do: Nx.to_flat_list(errors), else: errors

    unless is_list(errors) and length(errors) == n,
      do:
        raise(
          ArgumentError,
          "the errors must be one number per row of x (#{n}), got: " <>
            if(is_list(errors), do: "#{length(errors)}", else: inspect(errors))
        )

    Enum.map(errors, fn
      e when is_number(e) -> e * 1.0
      e -> raise ArgumentError, "the errors must be finite numbers, got: #{inspect(e)}"
    end)
  end

  defp summary(errors, setup) do
    obs = errors |> observe(setup) |> Map.put(:epoch, nil)
    found = discover(errors, setup)
    analysis = analyze([obs], setup, found)

    %{
      task: setup.task,
      metric: setup.metric,
      n: setup.n,
      error: obs.error,
      group: group(setup),
      groupings:
        for {g, stats} <- Enum.zip(setup.groupings, obs.groups) do
          %{
            name: g.name,
            labels: g.labels,
            counts: g.counts,
            errors: Enum.map(stats || [], &(&1 && Enum.at(&1, 1)))
          }
        end,
      found: found,
      findings: analysis.findings
    }
  end

  @doc false
  def group(%{units: nil}), do: nil
  def group(%{units: units}), do: Map.take(units, [:name, :count])

  defp prediction_values(p, %{task: :classification, truth: truth}, _opts),
    do: classes_or_scores(p, truth)

  defp prediction_values(p, %{task: :regression}, opts) do
    t = if is_list(p), do: Nx.tensor(p), else: p
    n = Nx.axis_size(t, 0)
    t = t |> Nx.as_type(:f32) |> Nx.reshape({n, :auto})
    t = t[[.., Keyword.get(opts, :output, 0)]]
    t = if f = opts[:inverse], do: Nx.as_type(f.(t), :f32), else: t
    Nx.to_flat_list(t)
  end

  ## Following a training without Kino

  @doc """
  Starts following the errors on `x` against `y` during training: every epoch event
  with weights (see `Tycho.Axon.attach/2`) adds an observation, and its findings
  are reported to `Tycho.Diagnosis`; a `:start` event starts over. The search for
  slices runs in `result/1`, on the last epoch. Options: see the moduledoc.
  """
  def track(model, x, y, opts \\ []) do
    Tycho.Args.options!(
      opts,
      @setup_options ++ ~w(samples id run)a,
      "Tycho.Slices.track/4"
    )

    {setup, xs} = prepare!(model, x, y, opts, "Tycho.Slices")
    predict = predictor(model, setup, opts)
    id = Keyword.get(opts, :id, {__MODULE__, make_ref()})
    {:ok, agent} = Agent.start(fn -> [] end)

    Tycho.listen(
      id,
      fn _measurements, meta ->
        case meta do
          %{type: :start} ->
            Tycho.Follow.start(id)
            Agent.update(agent, fn _ -> [] end)

          %{type: :epoch, params: params} when params != nil ->
            Tycho.Follow.epoch(id, "Tycho.Slices", meta, fn ->
              errors = params |> predict.(xs) |> measure(setup)
              obs = errors |> observe(setup) |> Map.put(:epoch, meta[:epoch])
              entry = {obs, errors, pack(errors)}
              # Only the last epoch keeps its errors as a list, for the search.
              all =
                Agent.get_and_update(agent, fn entries ->
                  entries = [entry | Enum.map(entries, &put_elem(&1, 1, nil))]
                  {Enum.reverse(entries), entries}
                end)

              Tycho.Diagnosis.report(
                :slices,
                all |> Enum.map(&elem(&1, 0)) |> analyze(setup) |> Map.get(:findings),
                run: meta[:run],
                epoch: meta[:epoch],
                key: id
              )
            end)

          _ ->
            :ok
        end
      end,
      Keyword.take(opts, [:run])
    )

    %Tracker{agent: agent, id: id, setup: setup}
  end

  @doc false
  # Ratings from 1 to 5 look like classes, but not to a model that gives one number. And the
  # whole numbers of a thousand classes look like amounts, but not to one that gives a thousand.
  def task_of(opts, model, x, y) do
    cond do
      Keyword.get(opts, :task, :auto) != :auto or opts[:classes] != nil -> opts
      Tycho.Predict.number?(model, x, y) -> Keyword.put(opts, :task, :regression)
      opts[:output] == nil and one_of?(model, x, y) -> Keyword.put(opts, :task, :classification)
      true -> opts
    end
  end

  defp one_of?(model, x, y) do
    k = Tycho.Predict.outputs(model, x)
    is_integer(k) and Tycho.Regression.index?(y, k)
  end

  @doc false
  def prepare!(model, x, y, opts, who) do
    x = Tycho.Args.tensor!(x, "x")
    y = Tycho.Args.tensor!(y, "y")
    Tycho.Args.same_rows!(x, y)
    Tycho.Predict.check_input!(model, x)
    if opts[:output] == nil, do: Tycho.Predict.one_answer!(model, x, who)
    opts = task_of(opts, model, x, y)
    {[xs, ys], indices} = Tycho.Args.sample([x, y], Keyword.get(opts, :samples, 4000))
    setup = setup!(xs, ys, opts, who, indices)

    if setup.task == :regression,
      do: Tycho.Regression.one_number!(Tycho.Predict.outputs(model, x), y, opts, who)

    {setup, xs}
  end

  @doc """
  The analysis so far (see `analyze/3`), with the slices found at the last epoch, each
  with its `history` (`[[epoch, error], ...]`).
  """
  def result(%Tracker{} = tracker) do
    entries = tracker.agent |> Tycho.Follow.get(& &1, "Tycho.Slices") |> Enum.reverse()
    setup = tracker.setup
    observations = Enum.map(entries, &elem(&1, 0))

    found =
      case List.last(entries) do
        nil ->
          []

        {_, errors, _} ->
          by_epoch = for {obs, _, packed} <- entries, do: {obs.epoch, packed}

          errors
          |> discover(setup)
          |> Enum.map(&Map.put(&1, :history, history(&1, setup, by_epoch)))
      end

    observations
    |> analyze(setup, found)
    |> Map.merge(%{
      task: setup.task,
      metric: setup.metric,
      group: group(setup),
      groupings: Enum.map(setup.groupings, &Map.take(&1, [:name, :labels, :counts]))
    })
  end

  @doc "Stops following."
  def stop(%Tracker{} = tracker), do: Tycho.Follow.stop(tracker.id, tracker.agent)
end
