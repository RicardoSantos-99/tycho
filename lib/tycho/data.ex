defmodule Tycho.Data do
  @moduledoc """
  A look at the data before training: what is in it, and what would make a training go
  wrong or a test score lie.

      report = Tycho.Data.check(x, y, test: {x_test, y_test})
      report.findings   # what deserves attention, most serious first

  `Tycho.Kino.Data` shows the same in a notebook.

  ## What is checked

    * **classes** (when `y` holds one-hot rows or class indices): rows per class, in
      train and test; a class far rarer than another, missing from one side, or with
      another share in the test set than chance explains (a chi-squared test); labels that
      `:classes` gives no name to, as when they are counted from 1;
    * **several labels a row** (when `y` has a column of 0 and 1 for each): the rows that have
      each one, in train and test; labels that no training row has, or that all of them have,
      that are in fewer than 10, on exactly the same rows as another, missing from the test
      set, or with another share there than chance explains; and the features that give one
      away;
    * **features that give the class away**: how much each feature says about the class by
      itself: the AUC, and the share of the rows a rule on it alone gets right;
    * **features** (each value of a row; for images, the pixels as a whole): minimum,
      maximum, mean, standard deviation, a 20-bin histogram, NaN and infinite values,
      constant features (in the numbers given, or once in f32), values more than 6 standard
      deviations from the mean (in a feature that is mostly one number, those far from its
      other values too), and features whose scales differ by more than 1000 times.
      Among fewer than 38 rows no value can be that far: look at the histograms;
    * **codes for a missing value** (tables): the same number in 3 rows or more, at one end of a
      feature and apart from the rest: -999, 9999 and the like, -1 where all the others count
      from 0, or any number much further from the others than they are from each other. And 0
      where nothing is near it and the others are far, over 3.5 of their standard deviations on
      average: a blood pressure of 0. That one is a note, as it may be a real 0, and one that
      the others come closer to (no garage, no income) is not told;
    * **duplicates**: identical rows in the training set, and those whose labels
      disagree (in a table whose values repeat, and go together, so much that chance alone may
      make them, that is said, and they are not called copies), and labels on which equal rows
      agree no more often than any two rows, as when `x` and `y` are out of step; with `:text`,
      different texts that became the same ids are told apart from copies;
    * **leakage**: test rows identical to a training row (more than chance makes, in a table
      whose training rows repeat by chance: `expected`), and, with `:group`, test rows of
      someone (a patient, a game, a document) who has rows in the training set too;
    * **near copies** (images, with a backend such as EXLA): test images almost the same as a
      training one, such as a photo resized, cropped or mirrored, or, without a test set,
      images almost the same as another; and images that come in groups alike, such as the
      frames of a video;
    * **values never seen** (columns of whole numbers that repeat, with a test set): test rows
      with a user, a product, a word that no training row has, when they are more than the
      values that only one training row has explain. Looked up in an embedding, its weights
      are still the random ones they started with;
    * **drift**: features whose mean moves by more than half a standard deviation
      between train and test, and by more than chance does with so many rows, and those that
      spread 2.5 times as much on one side as on the other. Of images, their pixels as a
      whole, and test images on another scale (one side divided by 255);
    * **outliers**: the rows furthest from the others (for tables, the largest |z| of
      their values; for images, the distance to the mean image of their class). A series of one
      channel, `{rows, steps, 1}`, is judged as a whole, and few of its rows must go far;
    * **images**: the mean image per class, pixels outside 0 to 1, and images in color whose
      channels were read in the wrong order (a reshape where it takes a transpose), which
      scrambles them and makes nothing fail;
    * **a numeric target** (regression: `y` holds numbers that are not a few class
      indices, or `task: :regression`): its distribution in train and test (statistics,
      histogram, the largest gap between the two: Kolmogorov-Smirnov), values far from
      the others (robust z, from the median and the median absolute deviation, above 3.5, or
      above what normal values reach with so many rows: 4.9 with 10,000), many rows at exactly the largest (or smallest) value (a capped
      target), a long tail, and, from 15 rows on, each feature's correlation with it (Pearson
      and Spearman): one near ±1 gives the target away.

  A `y` with several numbers a row is not checked, and the report says so: give one column at a
  time. When it is `x` itself, as for an autoencoder, there is nothing more to check.

  Rows are compared byte for byte: a duplicate is an exact copy. Near copies are found by
  comparing each image with its own neighbors: it is one when its nearest is much closer than
  the next ones allow, for images as varied as these. It takes at least 500 images, and it
  misses large crops and turns, and an image with a dozen copies or more when most of the
  others have none.

  Ids (the tokens of a text, the codes of items) are names and not measures: 9000 is not
  far from 12. A table of integers from 0 to beyond 255, all its columns on about the same
  scale and with no names given to them, is read as ids, and then nothing is said about
  scales, extreme values, constant features, drift or a feature that gives the class away.
  With `text:`, integers from 0 to beyond 20 are enough: letters, or a small vocabulary.
  `tokens:` says it when the guess is wrong.

  ## Options

    * `:test`: `{x_test, y_test}` or `x_test`, for the leakage, drift and test balance;
    * `:features`: names for the features of tabular data;
    * `:classes`: names for the classes, or for the labels (with them, `y` is read as classes however many
      there are);
    * `:task`: `:classification` or `:regression`, when the guess from `y` is wrong (a
      target with few integer values, such as a rating from 1 to 5, looks like
      classes; more than 20 classes without names look like numbers);
    * `:image`: the layout of images (see `Tycho.Image`), `false` for tables;
      guessed from the shape by default;
    * `:text` and `:test_text`: what each row of `x` and of the test set says (a list with a
      string or a list of tokens per row), shown by `Tycho.Kino.Data` in place of the ids, and compared: two
      texts with the same ids are only copies when they say the same;
    * `:group` and `:test_group`: which rows go together (the same patient, game, document):
      a label per row of `x` and of the test set, as a list or a tensor, or
      `{"person", labels}` to name them. `{:feature, f}` (a column, by its name or index) or
      a function of a row need no `:test_group`;
    * `:tokens`: `true` when `x` holds ids (see above), `false` when it holds measures;
      guessed by default;
    * `:near`: `true` looks for near copies of every image, also without a backend such as
      EXLA, where it takes minutes; `false` does not look. By default, as many images as it
      takes to compare 50 million pairs, with such a backend (a few seconds);
    * `:samples`: how many rows the statistics, histograms, outliers and mean images
      are computed on (evenly spaced through `x`), or `:all`. By default, as many as
      hold a million values (1275 MNIST digits), at least 500. Class counts, NaN,
      duplicates and leakage always cover every row.
  """

  alias Tycho.{DataLabels, Embeddings, Near, Text}

  @bins 20
  @far 6.0
  @values 1_000_000

  @doc false
  # The arguments of check/3, checked and normalized: tensors, `y` optional (the
  # options can come second), `:test` as `{x_test, y_test}`, synonyms resolved.
  def args!(x, y, opts) do
    {y, opts} = if is_list(y) and Keyword.keyword?(y) and y != [], do: {nil, y}, else: {y, opts}

    Tycho.Args.options!(
      opts,
      ~w(test features classes image samples task tokens text test_text group test_group near)a,
      "Tycho.Data.check/3"
    )

    x = Tycho.Args.tensor!(x, "x")
    y = y && Tycho.Args.tensor!(y, "y")

    if Nx.rank(x) == 0 or Nx.axis_size(x, 0) < 2,
      do: raise(ArgumentError, "x needs at least 2 rows")

    if Nx.Type.complex?(Nx.type(x)),
      do:
        raise(
          ArgumentError,
          "x holds complex numbers: give their size, or their two parts as columns"
        )

    Tycho.Args.same_rows!(x, y)

    test =
      case opts[:test] do
        nil ->
          nil

        {xt, nil} ->
          {Tycho.Args.tensor!(xt, "the test x"), nil}

        {xt, yt} ->
          {Tycho.Args.tensor!(xt, "the test x"), Tycho.Args.tensor!(yt, "the test y")}

        xt ->
          {Tycho.Args.tensor!(xt, "the test x"), nil}
      end

    if test,
      do: Tycho.Args.same_rows!(elem(test, 0), elem(test, 1), {"the test x", "the test y"})

    task = Keyword.get(opts, :task, :auto)

    unless task in [:auto, :classification, :regression],
      do:
        raise(
          ArgumentError,
          "task must be :auto, :classification or :regression, got: #{inspect(task)}"
        )

    unless opts[:tokens] in [nil, true, false],
      do: raise(ArgumentError, "tokens: is true or false, got: #{inspect(opts[:tokens])}")

    unless opts[:near] in [nil, true, false],
      do: raise(ArgumentError, "near: is true or false, got: #{inspect(opts[:near])}")

    unless opts[:samples] in [nil, :all] or (is_integer(opts[:samples]) and opts[:samples] > 0),
      do:
        raise(
          ArgumentError,
          "samples: is a number of rows or :all, got: #{inspect(opts[:samples])}"
        )

    unless opts[:classes] == nil or is_list(opts[:classes]),
      do:
        raise(
          ArgumentError,
          "classes: expects a list with the name of each class, from class 0 on, " <>
            "got: #{inspect(opts[:classes], limit: 5)}"
        )

    opts = Enum.reduce([text: x, test_text: test && elem(test, 0)], opts, &text!/2)

    opts =
      opts
      |> Keyword.put(:group, group!(opts[:group], opts, x, test && elem(test, 0)))
      |> Keyword.delete(:test_group)
      |> Keyword.put(:test, test)
      |> Keyword.put(:task, task)
      |> Keyword.put(:features, opts[:features])
      |> Keyword.put(:samples, opts[:samples])
      |> Keyword.put(:checked, true)

    {x, y, opts}
  end

  # `text:` as a tuple with the sentence of each row.
  defp text!({key, x}, opts) do
    case opts[key] do
      nil ->
        opts

      _ when x == nil ->
        raise ArgumentError, "#{key}: there is no test set (test:)"

      text ->
        n = Nx.axis_size(x, 0)

        rows =
          Text.rows!(text, x, Enum.to_list(0..(n - 1)), n, "Tycho.Data.check/3, #{key}")

        Keyword.put(opts, key, rows |> Enum.map(&Text.sentence/1) |> List.to_tuple())
    end
  end

  # `group:` as `%{name, train, test}`, a label per row of each side.
  defp group!(nil, opts, _x, _test) do
    if opts[:test_group] != nil,
      do: raise(ArgumentError, "test_group: says it of the test rows; group: of those of x")
  end

  defp group!({name, spec}, opts, x, test) when name != :feature,
    do: %{group!(spec, opts, x, test) | name: to_string(name)}

  defp group!(spec, opts, x, test) do
    by_row? = is_function(spec, 1) or match?({:feature, _}, spec)

    test_spec =
      case opts[:test_group] do
        nil when by_row? -> spec
        {name, given} when name != :feature -> given
        given -> given
      end

    cond do
      test == nil and opts[:test_group] != nil ->
        raise ArgumentError, "test_group: there is no test set (test:)"

      test != nil and test_spec == nil ->
        raise ArgumentError,
              "group: the test rows need their labels too (test_group:), " <>
                "to see who is on both sides"

      true ->
        name = if match?({:feature, _}, spec), do: feature_name(elem(spec, 1), opts)

        %{
          name: name || "group",
          train: spec |> group_labels!(x, opts, "group") |> Enum.map(&who/1),
          test: test && test_spec |> group_labels!(test, opts, "test_group") |> Enum.map(&who/1)
        }
    end
  end

  defp feature_name(f, opts) when is_integer(f),
    do: to_string((opts[:features] && Enum.at(opts[:features], f)) || "feature #{f}")

  defp feature_name(f, _opts), do: to_string(f)

  defp group_labels!({:feature, f}, x, opts, key) do
    flat = Nx.reshape(x, {Nx.axis_size(x, 0), :auto})
    names = Enum.map(opts[:features] || [], &to_string/1)
    c = if is_integer(f), do: f, else: Enum.find_index(names, &(&1 == to_string(f)))

    unless c != nil and c >= 0 and c < Nx.axis_size(flat, 1),
      do: raise(ArgumentError, "#{key}: x has no feature #{inspect(f)}")

    flat[[.., c]] |> Nx.to_flat_list() |> exact!(x, key)
  end

  defp group_labels!(fun, x, _opts, _key) when is_function(fun, 1),
    do: x |> Nx.to_list() |> Enum.map(fun)

  defp group_labels!(%Nx.Tensor{} = t, x, opts, key),
    do: t |> Nx.to_flat_list() |> exact!(t, key) |> group_labels!(x, opts, key)

  defp group_labels!(labels, x, _opts, key) when is_list(labels) do
    n = Nx.axis_size(x, 0)

    if length(labels) != n,
      do:
        raise(
          ArgumentError,
          "#{key}: has #{length(labels)} labels, but there are #{n} rows"
        )

    labels
  end

  defp group_labels!(other, _x, _opts, key),
    do:
      raise(
        ArgumentError,
        "#{key}: expects a label per row (a list or a tensor), a function of a row, " <>
          "{name, either} or {:feature, f}, got: #{inspect(other)}"
      )

  # The labels of the two sides often come from different places: 5 in a list, 5.0 in a tensor
  # and "5" in a file are the same patient, and NaN is none.
  defp who(l) when l in [nil, :nan, :infinity, :neg_infinity], do: nil
  defp who(l) when is_float(l) and l == trunc(l), do: to_string(trunc(l))
  defp who(l) when is_number(l) or is_atom(l), do: to_string(l)
  # A blank cell of a file is nobody, and not one more of them.
  defp who(l) when is_binary(l), do: if(String.trim(l) == "", do: nil, else: l)
  defp who(l), do: l

  # From here on a float no longer holds every integer, and the ids of two people are one.
  defp rounded?(type, labels) do
    limit = %{{:f, 16} => 2 ** 11, {:bf, 16} => 2 ** 8, {:f, 32} => 2 ** 24}[type]
    limit != nil and Enum.any?(labels, &(is_number(&1) and abs(&1) > limit))
  end

  defp exact!(labels, %{type: type}, key) do
    if rounded?(type, labels) do
      raise ArgumentError,
            "#{key}: numbers this large are rounded in #{Nx.Type.to_string(type)}, and two " <>
              "different ones may be the same there. Give them as a list, or as a tensor of integers"
    end

    labels
  end

  # Who has rows on both sides. A row without a label is on its own.
  defp sides(nil), do: nil

  defp sides(%{name: name, train: train, test: test}) do
    count = fn labels ->
      labels |> Enum.reject(&is_nil/1) |> Enum.uniq() |> length() |> Kernel.+(alone(labels))
    end

    here = train |> Enum.reject(&is_nil/1) |> MapSet.new()
    shared = if test, do: Enum.filter(test, &MapSet.member?(here, &1)), else: []
    distinct = Enum.uniq(shared)

    %{
      name: name,
      train: count.(train),
      test: test && count.(test),
      shared: test && length(distinct),
      shared_rows: test && length(shared),
      examples: distinct |> Enum.take(5) |> Enum.map(&label_text/1)
    }
  end

  defp alone(labels), do: Enum.count(labels, &is_nil/1)

  defp label_text(l) when is_binary(l), do: l
  defp label_text(l) when is_atom(l) or is_number(l), do: to_string(l)
  defp label_text(l), do: inspect(l)

  @doc "The report for `x` (and `y`); see the moduledoc."
  def check(x, y \\ nil, opts \\ []) do
    # The widget has checked them already.
    checked? = Keyword.keyword?(opts) and opts[:checked] == true
    {x, y, opts} = if checked?, do: {x, y, opts}, else: args!(x, y, opts)
    n = Nx.axis_size(x, 0)

    {x_test, y_test} =
      case opts[:test] do
        nil -> {nil, nil}
        {xt, yt} -> {xt, yt}
        %Nx.Tensor{} = xt -> {xt, nil}
      end

    # What has names for its features is no picture.
    image = image_layout(x, if(opts[:features], do: opts[:image] || false, else: opts[:image]))
    tokens = image == nil and tokens?(x, opts)
    both = if x_test, do: common_type(Nx.type(x), Nx.type(x_test)), else: Nx.type(x)
    raw = x |> Nx.as_type(both) |> Nx.reshape({n, :auto})
    width = Nx.axis_size(raw, 1)

    raw_test =
      x_test && x_test |> Nx.as_type(both) |> Nx.reshape({Nx.axis_size(x_test, 0), :auto})

    if raw_test && Nx.axis_size(raw_test, 1) != width,
      do: raise(ArgumentError, "x and the test set have rows of different sizes")

    named? = opts[:classes] != nil
    {labels, targets} = labels_or_targets(y, opts[:task], named?)
    {test_labels, test_targets} = as_in_training(y_test, labels, targets)
    names = opts[:features] |> series_names(x, image) |> feature_names(width, image)

    # Several labels a row: a column of 0 and 1 for each.
    several? = y != nil and labels == nil and targets == nil and Tycho.Args.labels?(y)
    several = if several?, do: DataLabels.measure(y, y_test, opts[:classes])

    # Statistics come from a sample of the rows; counts of NaN, duplicates and leakage
    # from all of them.
    picked = sample(n, width, opts[:samples])
    flat = flatten(raw, picked)
    stats = flat |> feature_stats(image == nil) |> Map.put(:bad, bad_counts(raw))

    flat_test =
      raw_test && flatten(raw_test, sample(Nx.axis_size(raw_test, 0), width, opts[:samples]))

    test_stats =
      flat_test && flat_test |> feature_stats(false) |> Map.put(:bad, bad_counts(raw_test))

    rows = rows(raw)
    test_rows = raw_test && rows(raw_test)
    answers = if several?, do: DataLabels.rows(y), else: labels
    test_answers = if several?, do: DataLabels.rows(y_test), else: test_labels
    sample_labels = labels && picked && at(labels, picked)
    copies = duplicates(rows, answers, targets, opts[:text])
    leaked = raw_test && leakage(rows, test_rows, opts[:text], opts[:test_text])

    # Two people of the same age and sex are equal rows, and nobody copied anything.
    {copies, leaked} =
      if image == nil and not tokens do
        # Equal to one before it, and equal to any of them.
        before = &if(&1 > 1.0e-6, do: 1 - (1 - :math.exp(-&1)) / &1, else: &1 / 2)
        any = &(1 - :math.exp(-&1))
        copies = Map.put(copies, :by_chance, by_chance?(rows, rows, width, copies.rows, before))

        {copies,
         leaked &&
           (as_within(leaked, copies, n, length(test_rows)) ||
              Map.put(leaked, :by_chance, by_chance?(rows, test_rows, width, leaked.rows, any)))}
      else
        {copies, leaked}
      end

    report = %{
      rows: n,
      sampled: if(picked, do: length(picked), else: n),
      test_rows: x_test && Nx.axis_size(x_test, 0),
      shape: x |> Nx.shape() |> Tuple.delete_at(0),
      type: Nx.type(x),
      image: image,
      tokens: tokens,
      names: names,
      classes: classes(labels, test_labels, opts[:classes]),
      labels: several,
      # Several numbers in each row: not checked.
      outputs:
        if(y != nil and labels == nil and targets == nil and not several?, do: several(x, y)),
      # 0.0, 1.0, 2.0 rooms, or grades from 3 to 9: read as classes, and perhaps they are
      # amounts.
      amounts:
        if(
          labels != nil and not named? and opts[:task] != :classification and
            Nx.size(y) == Nx.axis_size(y, 0),
          do: perhaps_amounts(labels, Nx.type(y))
        ),
      # And 0, 1, 2... up to 999, read as amounts: perhaps they are the numbers of classes.
      numbered:
        if(
          targets != nil and opts[:task] != :regression and Nx.size(y) == Nx.axis_size(y, 0) and
            not Nx.Type.float?(Nx.type(y)),
          do: perhaps_classes(targets)
        ),
      # Names given to the classes, and labels that are NaN.
      named: if(named?, do: length(opts[:classes])),
      unlabeled:
        cond do
          labels != nil ->
            %{train: alone(labels), test: if(test_labels, do: alone(test_labels), else: 0)}

          y != nil and targets == nil and not several? ->
            %{train: broken(y), test: if(y_test, do: broken(y_test), else: 0)}

          true ->
            nil
        end,
      features:
        stats
        |> features(test_stats, names, image)
        |> constants(raw, picked)
        |> codes(raw, if(tokens, do: nil, else: flat)),
      pixels: image && pixels(flat, stats, flat_test, test_stats),
      duplicates: copies,
      leakage: leaked,
      near:
        if(image && Enum.all?(stats.bad, &(&1 == 0)),
          do: near({raw, rows, answers}, {raw_test, test_rows, test_answers}, image, opts[:near])
        ),
      groups: sides(opts[:group]),
      order: ordered(labels || targets, labels != nil),
      unseen:
        if(raw_test && image == nil, do: unseen(raw, raw_test, names, tokens, opts[:features])),
      drift:
        if(test_stats,
          do:
            if(tokens,
              do: [],
              else:
                stats |> drift(test_stats, names, image) |> by_units(stats, flat, opts, picked)
            )
        ),
      spread:
        if(test_stats && image == nil && not tokens,
          do: spread_apart({flat, stats}, {flat_test, test_stats}, names, opts[:group])
        ),
      # How many times more a share of the rows varies when they come from few people.
      units_vary: labels && test_labels && classes_vary(labels, test_labels, opts[:group]),
      outliers:
        if(tokens, do: [], else: outliers(flat, stats, sample_labels || labels, image, picked)),
      # A series of one channel (a sound, a sensor) is one measure, and not one for each step.
      series:
        if(image == nil and not tokens and match?({_, _, 1}, Nx.shape(x)),
          do: series(flat, picked)
        ),
      separations:
        cond do
          image != nil or tokens -> []
          labels != nil -> separations(flat, sample_labels || labels, names)
          several? -> label_separations(flat, y, picked, names)
          true -> []
        end,
      same_columns:
        if(image == nil and not tokens, do: same_columns(flat, raw, stats, names), else: []),
      means: image && class_means(flat, sample_labels || labels),
      misread: image && Tycho.Image.misread(x, image),
      target:
        targets &&
          targets
          |> target(test_targets, flat, picked, names, image)
          |> Map.put(:lost, lost?(targets, y))
          |> Map.put(:units_vary, targets_vary(targets, opts[:group]))
    }

    Map.put(report, :findings, findings(report))
  end

  # Are the rows in the order of their classes (or in blocks of one), or of their target? In a
  # random order the class changes from one row to the next as often as two rows drawn at
  # random differ.
  defp ordered(nil, _), do: nil

  defp ordered(labels, true) do
    labels = Enum.reject(labels, &is_nil/1)
    n = length(labels)
    same = labels |> Enum.frequencies() |> Enum.map(fn {_, c} -> (c / n) ** 2 end) |> Enum.sum()
    blocks = labels |> Enum.dedup() |> length()
    expected = 1 + (n - 1) * (1 - same)

    if expected >= 20 and blocks <= expected / 5,
      do: %{blocks: blocks, expected: expected, rows: n}
  end

  defp ordered(targets, false) do
    pairs = Enum.zip(targets, Enum.drop(targets, 1))

    if length(pairs) >= 20 and hd(targets) != List.last(targets) and
         Enum.all?(targets, &is_number/1) and
         (Enum.all?(pairs, fn {a, b} -> a <= b end) or Enum.all?(pairs, fn {a, b} -> a >= b end)),
       do: %{target: true}
  end

  @doc false
  # Does x hold ids (of words, of items) rather than measures? Integers from 0 to beyond a
  # byte, in columns on the same scale, that nobody gave a name to. When each row says a text,
  # they are those of its words or of its letters, and there may be few of them.
  def tokens?(x, opts \\ []) do
    case opts[:tokens] do
      nil ->
        opts[:features] == nil and Nx.rank(x) == 2 and Nx.axis_size(x, 1) >= 4 and
          Nx.Type.integer?(Nx.type(x)) and Nx.axis_size(x, 0) > 0 and
          same_scale?(x, if(opts[:text], do: 20, else: 255))

      given ->
        given
    end
  end

  defp same_scale?(x, beyond) do
    tops = x |> Nx.reduce_max(axes: [0]) |> Nx.to_flat_list() |> Enum.sort()
    top = List.last(tops)

    Nx.to_number(Nx.reduce_min(x)) >= 0 and top > beyond and
      Enum.at(tops, div(length(tops), 2)) >= top / 3
  end

  ## Values never seen

  @unseen 0.05
  @id_columns 50

  # What the test set holds and no training row does: by column, or of all of them together
  # when they are the words of a text. Only of whole numbers, and of a column whose values come
  # back (5 rows each at least), or any amount would be new.
  #
  # Also then the ages of 80 people hold some that 300 others do not. How many, the training set
  # says itself: as large a share as its rows with a value that no other row has (Good, 1953).
  # What goes beyond that is not chance.
  defp unseen(raw, test, names, tokens, named) do
    width = Nx.axis_size(raw, 1)
    tests = Nx.axis_size(test, 0)

    cond do
      tests == 0 ->
        []

      tokens and width > 3 and named == nil ->
        seen = raw |> Nx.to_flat_list() |> MapSet.new()

        rows =
          test
          |> Nx.to_flat_list()
          |> Enum.chunk_every(width)
          |> Enum.map(&Enum.reject(&1, fn v -> v in seen end))

        unseen_in(nil, rows, tests * width)

      width <= @id_columns ->
        for {name, c} <- whole_columns(raw, names),
            train = raw[[.., c]] |> Nx.to_flat_list() |> Enum.filter(&is_number/1),
            Enum.all?(train, &(&1 == trunc(&1))),
            seen = Enum.frequencies_by(train, &trunc/1),
            map_size(seen) > 1 and length(train) >= 5 * map_size(seen),
            single = Enum.count(seen, fn {_, k} -> k == 1 end) / length(train),
            # With decimals there it is an amount, and no id.
            new = test[[.., c]] |> Nx.to_flat_list() |> Enum.filter(&is_number/1),
            Enum.all?(new, &(&1 == trunc(&1))),
            rows = Enum.map(new, &if(is_map_key(seen, trunc(&1)), do: [], else: [&1])),
            %{share: share} = found <- unseen_in(name, rows, tests),
            share - single >= max(@unseen, 3 * :math.sqrt(share / tests)),
            do: found

      true ->
        []
    end
  end

  defp unseen_in(name, rows, total) do
    values = Enum.concat(rows)

    if length(values) >= @unseen * total,
      do: [
        %{
          name: name,
          rows: Enum.count(rows, &(&1 != [])),
          values: values |> Enum.uniq() |> length(),
          share: length(values) / total
        }
      ],
      else: []
  end

  # The columns that may hold only whole numbers: those that do in the first rows.
  defp whole_columns(raw, names) do
    named = Enum.with_index(names)

    if Nx.Type.integer?(Nx.type(raw)) do
      named
    else
      first = raw[0..(min(100, Nx.axis_size(raw, 0)) - 1)] |> Nx.transpose() |> Nx.to_list()

      for {values, name} <- Enum.zip(first, named),
          Enum.all?(values, &(is_atom(&1) or &1 == trunc(&1))),
          do: name
    end
  end

  ## Labels and classes

  defp classes(nil, _, _), do: nil

  defp classes(labels, test_labels, names) do
    train = labels |> Enum.reject(&is_nil/1) |> Enum.frequencies()
    test = test_labels && test_labels |> Enum.reject(&is_nil/1) |> Enum.frequencies()
    ids = (Map.keys(train) ++ Map.keys(test || %{})) |> Enum.uniq() |> Enum.sort()

    ids =
      if names,
        do: Enum.sort(Enum.uniq(Enum.to_list(0..(length(names) - 1)//1) ++ ids)),
        else: ids

    for c <- ids do
      %{
        class: c,
        # (Enum.at/2 counts a class -1 from the end.)
        name: to_string((names && c >= 0 && Enum.at(names, c)) || c),
        train: Map.get(train, c, 0),
        test: test && Map.get(test, c, 0)
      }
    end
  end

  defp labels_or_targets(nil, _task, _named?), do: {nil, nil}

  defp labels_or_targets(y, :regression, _named?), do: {nil, target_values(y)}

  # Named classes are classes, however many.
  defp labels_or_targets(y, task, named?) do
    if Tycho.Args.targets(y) == :columns do
      {nil, nil}
    else
      classes? = named? or task == :classification

      case Embeddings.labels(y, classes?) do
        {:classes, labels} ->
          {labels, nil}

        {:values, values} ->
          whole = whole(values)

          cond do
            whole && (classes? or length(Enum.uniq(whole)) <= 21) -> {whole, nil}
            task == :classification and Enum.any?(values, &is_number/1) -> {nil, nil}
            true -> {nil, target_values(y)}
          end
      end
    end
  end

  # Classes are counted from 0 or from 1, in whole numbers.
  defp perhaps_amounts(labels, type) do
    values = labels |> Enum.reject(&is_nil/1) |> Enum.uniq()

    if length(values) > 2 do
      {low, high} = Enum.min_max(values)

      if Nx.Type.float?(type) or low not in 0..1,
        do: %{count: length(values), low: low, high: high}
    end
  end

  # Whole numbers from 0 or 1 with hardly a gap.
  defp perhaps_classes([]), do: nil

  defp perhaps_classes(values) do
    {low, high} = Enum.min_max(values)
    count = values |> Enum.uniq() |> length()

    if low >= 0 and low <= 1 and count >= 0.9 * (high - low + 1),
      do: %{count: count, low: round(low), high: round(high)}
  end

  # Classes of which some are NaN: nil for those. Nil when they are not classes, or none is.
  defp whole(values) do
    {numbers, none} = Enum.split_with(values, &is_number/1)

    if none != [] and numbers != [] and Enum.all?(numbers, &(&1 == round(&1))),
      do: Enum.map(values, &if(is_number(&1), do: round(&1)))
  end

  # The targets of the test set are read as those of training: 15 test rows hold few
  # different ages, and are no classes for that.
  defp as_in_training(nil, _labels, _targets), do: {nil, nil}
  defp as_in_training(_y, nil, nil), do: {nil, nil}
  defp as_in_training(y, nil, _targets), do: {nil, target_values(y)}

  defp as_in_training(y, _labels, _targets) do
    if Tycho.Args.targets(y) == :columns do
      {nil, nil}
    else
      case Embeddings.labels(y, true) do
        {:classes, labels} -> {labels, nil}
        {:values, values} -> {whole(values), nil}
      end
    end
  end

  defp several(x, y) do
    cond do
      Nx.shape(x) == Nx.shape(y) and x |> Nx.equal(y) |> Nx.all() |> Nx.to_number() == 1 -> :input
      Tycho.Args.positions?(Nx.shape(y)) -> {:positions, y |> Nx.shape() |> Tuple.delete_at(0)}
      true -> div(Nx.size(y), Nx.axis_size(y, 0))
    end
  end

  # The rows of several numbers of which some are none.
  defp broken(y) do
    y
    |> Nx.is_nan()
    |> Nx.logical_or(Nx.is_infinity(y))
    |> Nx.reshape({Nx.axis_size(y, 0), :auto})
    |> Nx.any(axes: [1])
    |> Nx.sum()
    |> Nx.to_number()
  end

  defp target_values(y) do
    n = Nx.axis_size(y, 0)

    case Nx.reshape(y, {n, :auto}) |> Nx.shape() do
      {_, 1} ->
        y |> Nx.as_type(:f32) |> Nx.to_flat_list() |> Enum.map(&number/1)

      {_, k} ->
        raise ArgumentError,
              "a regression target must have one value per row, got #{k} per row"
    end
  end

  ## A numeric target

  @target_bins 30
  @robust_z 3.5
  @leak 0.95
  @leak_sure 0.975
  @leak_auc 0.92

  defp target(values, test_values, flat, picked, names, image) do
    finite = Enum.filter(values, &is_number/1)
    test_finite = test_values && Enum.filter(test_values, &is_number/1)
    all = finite ++ (test_finite || [])
    {lo, hi} = if all == [], do: {0.0, 1.0}, else: Enum.min_max(all)

    %{
      train: target_stats(finite),
      test: test_finite && target_stats(test_finite),
      missing: length(values) - length(finite),
      test_missing: if(test_values, do: length(test_values) - length(test_finite), else: 0),
      histogram: %{
        lo: lo,
        hi: hi,
        train: counts(finite, lo, hi),
        test: test_finite && counts(test_finite, lo, hi)
      },
      ks: test_finite && finite != [] && test_finite != [] && ks(finite, test_finite),
      outliers: target_outliers(values),
      capped: capped(finite),
      correlations: if(image == nil, do: correlations(flat, values, picked, names), else: [])
    }
  end

  # Different numbers that are one in f32, what networks compute in.
  defp lost?([v | rest], y) when is_number(v) do
    Nx.type(y) in [{:f, 64}, {:s, 64}, {:u, 64}] and Enum.all?(rest, &(&1 == v)) and
      y |> Nx.reshape({:auto}) |> then(&Nx.not_equal(&1, &1[0])) |> Nx.any() |> Nx.to_number() ==
        1
  end

  defp lost?(_, _), do: false

  defp target_stats([]), do: nil

  defp target_stats(values) do
    sorted = Enum.sort(values)
    n = length(sorted)
    mean = Enum.sum(sorted) / n
    std = :math.sqrt(Enum.sum(Enum.map(sorted, &((&1 - mean) ** 2))) / n)

    %{
      n: n,
      mean: mean,
      std: std,
      min: hd(sorted),
      q1: quantile(sorted, 0.25),
      median: quantile(sorted, 0.5),
      q3: quantile(sorted, 0.75),
      max: List.last(sorted),
      skew:
        if(std > 0,
          do: Enum.sum(Enum.map(sorted, &((&1 - mean) ** 3))) / n / std ** 3,
          else: 0.0
        )
    }
  end

  defp quantile(sorted, q) do
    pos = q * (length(sorted) - 1)
    i = floor(pos)
    a = Enum.at(sorted, i)
    b = Enum.at(sorted, min(i + 1, length(sorted) - 1))
    a + (b - a) * (pos - i)
  end

  defp counts(values, lo, hi) do
    span = if hi > lo, do: hi - lo, else: 1.0
    zero = List.duplicate(0, @target_bins)

    values
    |> Enum.reduce(zero |> List.to_tuple(), fn v, acc ->
      b = min(@target_bins - 1, trunc((v - lo) / span * @target_bins))
      put_elem(acc, b, elem(acc, b) + 1)
    end)
    |> Tuple.to_list()
  end

  # The largest gap between the two empirical distributions (Kolmogorov-Smirnov),
  # measured at each distinct value once both sides have passed all its copies: in the
  # middle of a run of equal values (a cap, an integer target) the gap means nothing.
  defp ks(a, b) do
    a = Enum.sort(a)
    b = Enum.sort(b)
    ks(a, b, length(a), length(b), 0, 0, 0.0)
  end

  defp ks([], [], _, _, _, _, d), do: d

  defp ks(a, b, na, nb, i, j, d) do
    v =
      case {a, b} do
        {[x | _], [y | _]} -> min(x, y)
        {[x | _], []} -> x
        {[], [y | _]} -> y
      end

    {a, i} = drop_upto(a, v, i)
    {b, j} = drop_upto(b, v, j)
    ks(a, b, na, nb, i, j, max(d, abs(i / na - j / nb)))
  end

  defp drop_upto([x | xs], v, i) when x <= v, do: drop_upto(xs, v, i + 1)
  defp drop_upto(xs, _v, i), do: {xs, i}

  # Of 800 normal values one is 3.5 standard deviations away every third time, and of 10,000
  # some always are: the limit goes up with the rows, so that normal values pass it once in
  # a hundred sets.
  defp far_limit(n), do: max(@robust_z, Float.round(far_limit(n, 3.0, 9.0, 30), 1))

  defp far_limit(_n, lo, hi, 0), do: (lo + hi) / 2

  defp far_limit(n, lo, hi, k) do
    z = (lo + hi) / 2

    if n * :math.erfc(z / :math.sqrt(2)) > 0.01,
      do: far_limit(n, z, hi, k - 1),
      else: far_limit(n, lo, z, k - 1)
  end

  # Far from the median, in median absolute deviations (scaled to a standard deviation).
  defp target_outliers(values) do
    finite = values |> Enum.with_index() |> Enum.filter(&is_number(elem(&1, 0)))
    sorted = finite |> Enum.map(&elem(&1, 0)) |> Enum.sort()

    if length(sorted) < 10 do
      %{count: 0, rows: [], limit: @robust_z}
    else
      limit = far_limit(length(sorted))
      median = quantile(sorted, 0.5)
      mad = sorted |> Enum.map(&abs(&1 - median)) |> Enum.sort() |> quantile(0.5)

      if mad == 0 do
        %{count: 0, rows: [], limit: limit}
      else
        far =
          for {v, row} <- finite,
              z = 0.6745 * (v - median) / mad,
              abs(z) > limit,
              do: %{row: row, value: v, z: Float.round(z, 1)}

        %{
          count: length(far),
          rows: far |> Enum.sort_by(&(-abs(&1.z))) |> Enum.take(10),
          limit: limit
        }
      end
    end
  end

  # Many rows at exactly the largest (or smallest) value, in a target with many values: more
  # than at the values next to it. A count (1 sold, 2 sold...) has many rows at them all.
  @doc false
  def capped(values) do
    n = length(values)
    frequencies = Enum.frequencies(values)

    if n < 50 or map_size(frequencies) < 20 do
      nil
    else
      sorted = Enum.sort(frequencies)

      [{:max, Enum.reverse(sorted)}, {:min, sorted}]
      |> Enum.flat_map(fn {side, [{v, rows} | next]} ->
        beside = next |> Enum.take(5) |> Enum.map(&elem(&1, 1)) |> Enum.sort() |> Enum.at(2)

        if rows >= 5 and rows / n >= 0.005 and rows >= 3 * beside,
          do: [%{side: side, value: v, rows: rows, count?: count?(v, next), next: next(next)}],
          else: []
      end)
      |> Enum.max_by(& &1.rows, fn -> nil end)
      |> case do
        nil -> nil
        c -> Map.put(c, :share, c.rows / n)
      end
    end
  end

  defp next([{v, _} | _]), do: v

  # Whole numbers one after the other.
  defp count?(v, next) do
    values = [v | next |> Enum.take(3) |> Enum.map(&elem(&1, 0))]

    Enum.all?(values, &(&1 == trunc(&1))) and
      values |> Enum.zip(tl(values)) |> Enum.all?(fn {a, b} -> abs(a - b) == 1 end)
  end

  # Each feature's correlation with the target, on the sampled rows: Pearson, and
  # Spearman (Pearson on the ranks: any monotonic relation).
  defp correlations(flat, values, picked, names) do
    y =
      if(picked, do: at(values, picked), else: values)

    {keep, kept} =
      y
      |> Enum.with_index()
      |> Enum.filter(&is_number(elem(&1, 0)))
      |> Enum.map(fn {v, i} -> {i, v} end)
      |> Enum.unzip()

    # (Of 12 rows and 2000 columns of random numbers, one follows the target at 0.95.)
    if length(keep) < 15 do
      []
    else
      x = Nx.take(flat, Nx.tensor(keep))
      y = Nx.tensor(kept, type: :f32)

      ok =
        x
        |> Nx.is_nan()
        |> Nx.logical_or(Nx.is_infinity(x))
        |> Nx.any(axes: [0])
        |> Nx.to_flat_list()

      pearson = x |> pearson(y) |> Nx.to_flat_list()
      spearman = x |> ranks() |> pearson(ranks(y)) |> Nx.to_flat_list()

      [names, pearson, spearman, ok]
      |> Enum.zip_with(fn [name, p, s, bad] ->
        %{name: name, pearson: corr(p, bad), spearman: corr(s, bad)}
      end)
      |> Enum.with_index(fn c, i -> Map.put(c, :index, i) end)
      |> Enum.sort_by(&(-max(abs(&1.pearson || 0), abs(&1.spearman || 0))))
    end
  end

  # What each feature says about the class by itself, on the sampled rows: the largest AUC of
  # a class against the rest, and the share of the rows that a rule on the feature alone gets
  # right (the most common class of each of at most 20 ranges), against `base`, always saying
  # the most common class. The AUC sees a class that is rare, the rule one that is in the
  # middle (an index of the class has an AUC of 0.5 for class 1 of 3).
  defp separations(flat, labels, names) do
    columns = flat |> Nx.transpose() |> Nx.to_list()

    columns
    |> Enum.zip(names)
    |> Enum.with_index()
    |> Enum.flat_map(fn {{values, name}, i} ->
      pairs = for {v, l} <- Enum.zip(values, labels), is_number(v), l != nil, do: {v, l}
      n = length(pairs)
      classes = Enum.frequencies_by(pairs, &elem(&1, 1))

      if n >= 50 and map_size(classes) > 1 do
        equal = pairs |> Enum.sort() |> Enum.chunk_by(&elem(&1, 0))
        {auc, class} = equal |> Enum.map(&by_class/1) |> best_auc(classes, n)

        [
          %{
            index: i,
            name: name,
            auc: auc && Float.round(auc, 3),
            class: class,
            alone: alone(equal, max(10, n / 20)) / n,
            base: (classes |> Map.values() |> Enum.max()) / n,
            # The rows where it is a number: only of those is anything said.
            rows: n,
            all?: n == length(Enum.reject(labels, &is_nil/1))
          }
        ]
      else
        []
      end
    end)
    |> Enum.sort_by(&{-(&1.auc || 0.5), -&1.alone})
  end

  # Of several labels: each feature with the one it says the most about, a label against the
  # rest. Their order tells which, and only those are looked at up close.
  defp label_separations(flat, y, picked, names) do
    y = Nx.reshape(y, {Nx.axis_size(y, 0), :auto})
    y = if picked, do: Nx.take(y, Nx.tensor(picked)), else: y

    for {feature, label} <- flat |> Nx.transpose() |> Nx.to_list() |> DataLabels.strongest(y),
        column = flat[[.., feature..feature]],
        found <- separations(column, Nx.to_list(y[[.., label]]), [Enum.at(names, feature)]),
        do: %{found | index: feature, class: label}
  end

  defp by_class(pairs), do: Enum.frequencies_by(pairs, &elem(&1, 1))

  defp best_auc(equal, classes, n) do
    for {class, k} <- classes, k >= 10, n - k >= 10 do
      {wins, _} =
        Enum.reduce(equal, {0.0, 0}, fn counts, {wins, below} ->
          mine = Map.get(counts, class, 0)
          others = (counts |> Map.values() |> Enum.sum()) - mine
          {wins + mine * (below + others / 2), below + others}
        end)

      auc = wins / (k * (n - k))
      {max(auc, 1 - auc), class}
    end
    |> Enum.max(fn -> {nil, nil} end)
  end

  # The rows right when each range says its most common class. Equal values share a range.
  defp alone(equal, size) do
    right = fn counts -> counts |> Enum.frequencies_by(&elem(&1, 1)) |> top_count() end

    {rows, total} =
      Enum.reduce(equal, {[], 0}, fn group, {rows, total} ->
        rows = group ++ rows
        if length(rows) >= size, do: {[], total + right.(rows)}, else: {rows, total}
      end)

    total + right.(rows)
  end

  defp top_count(counts) when counts == %{}, do: 0
  defp top_count(counts), do: counts |> Map.values() |> Enum.max()

  defp corr(v, 0) when is_float(v), do: Float.round(v, 3)
  defp corr(_, _), do: nil

  # Columns of x against y; a constant column gives NaN.
  defp pearson(x, y) do
    x = Nx.subtract(x, Nx.mean(x, axes: [0]))
    y = Nx.subtract(y, Nx.mean(y))
    num = Nx.dot(Nx.transpose(x), y)

    den =
      Nx.multiply(
        Nx.sqrt(Nx.sum(Nx.multiply(x, x), axes: [0])),
        Nx.sqrt(Nx.sum(Nx.multiply(y, y)))
      )

    Nx.divide(num, den)
  end

  # Ranks along the first axis; equal values share the mean of their ranks (a 0/1
  # column ranked by position would correlate with the row order, not the target).
  defp ranks(t) do
    shape = Nx.shape(t)
    m = elem(shape, 0)
    t = Nx.reshape(t, {m, :auto})
    order = Nx.argsort(t, axis: 0)
    sorted = Nx.take_along_axis(t, order, axis: 0)
    pos = Nx.iota(Nx.shape(sorted), axis: 0, type: :f32)
    edge = Nx.broadcast(0, {1, Nx.axis_size(t, 1)}) |> Nx.as_type(:u8)
    same = Nx.equal(sorted[1..-1//1], sorted[0..-2//1])
    same_before = Nx.concatenate([edge, same])
    same_after = Nx.concatenate([same, edge])
    first = same_before |> Nx.select(0.0, pos) |> Nx.cumulative_max(axis: 0)
    last = same_after |> Nx.select(m * 1.0, pos) |> Nx.cumulative_min(axis: 0, reverse: true)
    mean = Nx.divide(Nx.add(first, last), 2)

    mean
    |> Nx.take_along_axis(Nx.argsort(order, axis: 0), axis: 0)
    |> Nx.reshape(shape)
  end

  ## Features

  defp image_layout(_x, false), do: nil

  defp image_layout(x, nil), do: Tycho.Image.guess(x)

  defp image_layout(x, layout),
    do: Tycho.Image.layout(x, if(layout == true, do: nil, else: layout))

  # Rows to compute the statistics on: nil for all of them, else evenly spaced indices.
  defp sample(n, _width, :all), do: if(n > 0, do: nil)

  defp sample(n, width, nil), do: sample(n, width, max(500, div(@values, width)))

  defp sample(n, _width, k) when is_integer(k) and k > 0 do
    if k >= n, do: nil, else: for(i <- 0..(k - 1), do: div(i * n, k))
  end

  # The elements of a list at some of its places.
  defp at(list, places) do
    all = List.to_tuple(list)
    Enum.map(places, &elem(all, &1))
  end

  defp flatten(raw, nil), do: Nx.as_type(raw, :f32)
  defp flatten(raw, picked), do: raw |> Nx.take(Nx.tensor(picked)) |> Nx.as_type(:f32)

  # NaN and infinities per feature, over all rows: those whose exponent has every bit on.
  @exponents %{
    {:f, 64} => 0x7FF0000000000000,
    {:f, 32} => 0x7F800000,
    {:f, 16} => 0x7C00,
    {:bf, 16} => 0x7F80
  }

  defp bad_counts(raw) do
    width = Nx.axis_size(raw, 1)
    type = Nx.type(raw)

    at =
      cond do
        not Nx.Type.float?(type) ->
          []

        is_map_key(@exponents, type) ->
          raw |> Nx.to_binary() |> bad_at(elem(type, 1), @exponents[type], 0, [])

        # (x - x is NaN for both.)
        true ->
          raw
          |> Nx.subtract(raw)
          |> Nx.is_nan()
          |> Nx.to_binary()
          |> :binary.matches(<<1>>)
          |> Enum.map(&elem(&1, 0))
      end

    counts = Enum.frequencies_by(at, &rem(&1, width))
    for i <- 0..(width - 1), do: Map.get(counts, i, 0)
  end

  for bits <- [16, 32, 64] do
    defp bad_at(<<v::unquote(bits)-native, rest::binary>>, unquote(bits), on, i, at),
      do:
        bad_at(
          rest,
          unquote(bits),
          on,
          i + 1,
          if(Bitwise.band(v, on) == on, do: [i | at], else: at)
        )
  end

  defp bad_at(<<>>, _bits, _on, _i, at), do: at

  # The columns of a series say which step they are of.
  defp series_names(names, x, nil) do
    case Nx.shape(x) do
      {_, _, k} -> Tycho.Args.features(names || for(i <- 0..(k - 1), do: "feature #{i}"), x)
      _ -> names
    end
  end

  defp series_names(names, _x, _image), do: names

  defp feature_names(nil, width, _), do: Enum.map(0..(width - 1), &"feature #{&1}")

  defp feature_names(names, width, _) do
    names = Enum.map(names, &to_string/1)

    if length(names) != width,
      do: raise(ArgumentError, "features: needs #{width} names, got #{length(names)}")

    Tycho.Args.distinct(names)
  end

  # Columns that say the same as an earlier one, in every row: `{name, name of that one}`.
  defp same_columns(flat, raw, stats, names) do
    k = Nx.axis_size(flat, 0)
    bin = flat |> Nx.transpose() |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()
    names = List.to_tuple(names)

    for({std, i} <- Enum.with_index(stats.std), std not in [nil, 0.0], do: i)
    |> Enum.group_by(&:erlang.md5(binary_part(bin, &1 * k * 4, k * 4)))
    |> Map.values()
    |> Enum.flat_map(fn [first | others] ->
      for i <- others,
          same?(raw[[.., i]], raw[[.., first]]),
          do: {i, {elem(names, i), elem(names, first)}}
    end)
    |> Enum.sort()
    |> Enum.map(&elem(&1, 1))
  end

  # NaN in the same rows of both is the same too.
  defp same?(a, b) do
    none = fn t -> Nx.logical_and(Nx.is_nan(a), Nx.is_nan(b)) |> Nx.logical_or(t) end
    a |> Nx.equal(b) |> none.() |> Nx.all() |> Nx.to_number() == 1
  end

  # Per feature, ignoring NaN and infinities: lists of count, min, max, mean, std, far,
  # zmax and histogram (histograms only when asked). Computed in Elixir, one column at a
  # time: on the binary backend this is far faster than a dozen tensor operations.
  defp feature_stats(flat, histograms?) do
    {k, width} = Nx.shape(flat)
    bin = flat |> Nx.transpose() |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()
    size = k * 4

    columns =
      for i <- 0..(width - 1), do: column(binary_part(bin, i * size, size), histograms?)

    for key <- [:count, :min, :max, :mean, :std, :far, :zmax, :histogram],
        into: %{},
        do: {key, Enum.map(columns, &Map.fetch!(&1, key))}
  end

  defp column(bin, histograms?) do
    case welford(bin, 0, 0.0, 0.0, 1.0e300, -1.0e300) do
      {0, _, _, _, _} ->
        %{
          count: 0,
          min: nil,
          max: nil,
          mean: nil,
          std: nil,
          far: 0,
          zmax: 0.0,
          histogram: histograms? && List.duplicate(0, @bins)
        }

      {n, mean, m2, lo, hi} ->
        std = :math.sqrt(m2 / n)
        scale = if hi > lo, do: @bins / (hi - lo), else: 0.0
        hist = if histograms?, do: Tuple.duplicate(0, @bins)
        {hist, far, zmax} = spread(bin, lo, scale, mean, std, hist, 0, 0.0)
        # A flag that is rarely on is far from its mean, and not an extreme value.
        far = if far > 0 and two_values?(bin, lo, hi), do: 0, else: far
        far = if far > 0, do: far_of_others(bin, n, mean, std, far), else: far

        %{
          count: n,
          min: lo,
          max: hi,
          mean: mean,
          std: std,
          far: far,
          zmax: zmax,
          histogram: hist && Tuple.to_list(hist)
        }
    end
  end

  # In a column that is mostly one number (the ratings of who saw few films, the counts of a
  # rare word), any other is far from the mean: extreme are those far from the others too.
  @few_others 50

  defp far_of_others(bin, n, mean, std, far) do
    values = for <<v::float-32-native <- bin>>, do: v
    {most, times} = values |> Enum.frequencies() |> Enum.max_by(&elem(&1, 1))

    if times * 2 <= n do
      far
    else
      others = Enum.reject(values, &(&1 == most))
      k = length(others)
      usual = others |> Enum.map(&abs(&1 - most)) |> Enum.sort() |> Enum.at(div(k, 2))
      m = Enum.sum(others) / k
      sd = :math.sqrt((others |> Enum.map(&((&1 - m) ** 2)) |> Enum.sum()) / k)

      Enum.count(others, fn v ->
        ratio = abs(v - most) / usual

        abs(v - mean) > @far * std and
          (ratio > 10 or (k >= @few_others and ratio > 3 and abs(v - m) > @far * sd))
      end)
    end
  end

  # How many rows of a series go far from the mean of all its values, and the one that goes the
  # furthest.
  defp series(flat, picked) do
    {rows, steps} = Nx.shape(flat)
    bin = flat |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()

    with {n, mean, m2, lo, hi} when n > 0 and hi > lo <-
           welford(bin, 0, 0.0, 0.0, 1.0e300, -1.0e300),
         false <- two_values?(bin, lo, hi) do
      std = :math.sqrt(m2 / n)

      far =
        for i <- 0..(rows - 1),
            {z, step, v} =
              furthest(binary_part(bin, i * steps * 4, steps * 4), 0, mean, {0.0, 0, 0.0}),
            z > @far * std,
            do: %{
              row: if(picked, do: Enum.at(picked, i), else: i),
              step: step,
              value: v,
              z: z / std
            }

      %{rows: rows, far: length(far), top: Enum.max_by(far, & &1.z, fn -> nil end)}
    else
      _ -> nil
    end
  end

  defp furthest(<<v::float-32-native, rest::binary>>, i, mean, {far, _, _} = top) do
    d = abs(v - mean)
    furthest(rest, i + 1, mean, if(d > far, do: {d, i, v}, else: top))
  end

  defp furthest(<<_::32, rest::binary>>, i, mean, top), do: furthest(rest, i + 1, mean, top)
  defp furthest(<<>>, _i, _mean, top), do: top

  # Count, mean, sum of squared deviations, minimum and maximum. NaN and infinities do
  # not match a float pattern and are skipped.
  defp welford(<<v::float-32-native, rest::binary>>, n, mean, m2, lo, hi) do
    n = n + 1
    d = v - mean
    mean = mean + d / n
    welford(rest, n, mean, m2 + d * (v - mean), min(lo, v), max(hi, v))
  end

  defp welford(<<_::32, rest::binary>>, n, mean, m2, lo, hi),
    do: welford(rest, n, mean, m2, lo, hi)

  defp welford(<<>>, n, mean, m2, lo, hi), do: {n, mean, m2, lo, hi}

  # The histogram, how many values lie more than @far standard deviations from the
  # mean, and the largest distance in standard deviations.
  defp spread(<<v::float-32-native, rest::binary>>, lo, scale, mean, std, hist, far, zmax) do
    hist =
      if hist do
        b = ((v - lo) * scale) |> trunc() |> min(@bins - 1)
        put_elem(hist, b, elem(hist, b) + 1)
      end

    {far, zmax} =
      if std > 0 do
        z = abs(v - mean) / std
        {if(z > @far, do: far + 1, else: far), max(zmax, z)}
      else
        {far, zmax}
      end

    spread(rest, lo, scale, mean, std, hist, far, zmax)
  end

  defp spread(<<_::32, rest::binary>>, lo, scale, mean, std, hist, far, zmax),
    do: spread(rest, lo, scale, mean, std, hist, far, zmax)

  defp spread(<<>>, _lo, _scale, _mean, _std, hist, far, zmax), do: {hist, far, zmax}

  defp two_values?(<<v::float-32-native, rest::binary>>, lo, hi),
    do: (v == lo or v == hi) and two_values?(rest, lo, hi)

  defp two_values?(<<_::32, rest::binary>>, lo, hi), do: two_values?(rest, lo, hi)
  defp two_values?(<<>>, _lo, _hi), do: true

  defp list(t),
    do: t |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_flat_list() |> Enum.map(&number/1)

  defp number(v) when is_float(v), do: v
  defp number(v) when is_integer(v), do: v
  defp number(:infinity), do: nil
  defp number(:neg_infinity), do: nil
  defp number(:nan), do: nil

  defp features(_stats, _test, _names, image) when image != nil, do: []

  defp features(stats, test, names, nil) do
    none = List.duplicate(nil, length(names))

    {test_bad, test_mean, ends} =
      if test, do: {test.bad, test.mean, Enum.zip(test.min, test.max)}, else: {none, none, none}

    # (Lists side by side: looking each place up in them took a minute for 20,000 columns.)
    [names, by_column(stats), test_bad, test_mean, ends]
    |> Enum.zip()
    |> Enum.with_index(fn {name, s, test_bad, test_mean, ends}, i ->
      %{
        index: i,
        name: name,
        min: s.min,
        max: s.max,
        mean: s.mean,
        std: s.std,
        bad: s.bad,
        test_bad: test_bad || 0,
        far: s.far,
        zmax: s.zmax,
        constant: s.std == 0.0 and s.min != nil,
        lost: false,
        histogram: s.histogram,
        test_mean: test_mean,
        test_min: ends && elem(ends, 0),
        test_max: ends && elem(ends, 1)
      }
    end)
  end

  # The number that stands for "not known" in each feature, if one seems to: `rows` counts it in
  # all of them, `seen` in the sample.
  defp codes(features, _raw, nil), do: Enum.map(features, &Map.put(&1, :code, nil))

  defp codes(features, raw, flat) do
    size = Nx.axis_size(flat, 0) * 4
    bin = flat |> Nx.transpose() |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()

    Enum.map(features, fn f ->
      code =
        if f.min != nil and f.min < f.max,
          do: code(binary_part(bin, f.index * size, size), f.min, f.max)

      Map.put(f, :code, code && Map.put(code, :rows, times(raw, f.index, code.value)))
    end)
  end

  defp times(raw, column, value) do
    raw
    |> Nx.slice_along_axis(column, 1, axis: 1)
    |> Nx.as_type(:f32)
    |> Nx.equal(value)
    |> Nx.sum()
    |> Nx.to_number()
  end

  @nines [99, 999, 9999, 99_999, 999_999, 9_999_999]

  defp code(bin, lo, hi) do
    {lows, highs, above, below} = ends(bin, lo, hi, 0, 0, hi, lo)

    # The value, how often, the nearest of the others, and how far apart the others are.
    ends =
      Enum.filter(
        [{lo, lows, above, hi - above}, {hi, highs, below, below - lo}],
        fn {_value, times, _next, range} -> times >= 3 and range > 0 end
      )

    found = fn rule ->
      Enum.find(ends, fn {value, _, next, range} ->
        rule.(bin, value, abs(value - next), range)
      end)
    end

    sure = found.(&code?/4)
    surely? = sure != nil

    case sure || found.(&no_zero?/4) do
      {value, times, next, _} ->
        %{value: value, seen: times, next: next, zero: not surely?}

      nil ->
        nil
    end
  end

  # A 0 that is no measure, of a feature that never comes near it. (Most that are one are next
  # to small values: the area of a garage starts at 2.7 standard deviations from 0.)
  @from_zero 3.5

  defp no_zero?(bin, value, gap, _range) when value == 0 do
    bin = for <<v::float-32-native <- bin>>, v != 0, into: <<>>, do: <<v::float-32-native>>
    {n, mean, m2, _, _} = welford(bin, 0, 0.0, 0.0, 0.0, 0.0)
    std = :math.sqrt(m2 / n)
    gap >= std and abs(mean) > @from_zero * std and length(others(bin, value)) >= 10
  end

  defp no_zero?(_bin, _value, _gap, _range), do: false

  defp code?(bin, value, gap, range) do
    cond do
      trunc(abs(value)) == abs(value) and trunc(abs(value)) in @nines and
          (gap > range or (value < 0 and gap >= -value)) ->
        true

      value == -1.0 and gap >= 1 ->
        others = others(bin, value)
        length(others) >= 10 and Enum.all?(others, &(&1 == trunc(&1)))

      gap > 5 * range ->
        length(others(bin, value)) >= 10

      true ->
        false
    end
  end

  # The different values there are besides this one.
  defp others(bin, value) do
    for <<v::float-32-native <- bin>>, v != value, uniq: true, do: v
  end

  defp ends(<<v::float-32-native, rest::binary>>, lo, hi, lows, highs, above, below) do
    cond do
      v == lo -> ends(rest, lo, hi, lows + 1, highs, above, below)
      v == hi -> ends(rest, lo, hi, lows, highs + 1, above, below)
      true -> ends(rest, lo, hi, lows, highs, min(above, v), max(below, v))
    end
  end

  defp ends(<<_::32, rest::binary>>, lo, hi, lows, highs, above, below),
    do: ends(rest, lo, hi, lows, highs, above, below)

  defp ends(<<>>, _lo, _hi, lows, highs, above, below), do: {lows, highs, above, below}

  # A feature that does not change in the sample may in the other rows (a flag that is rarely
  # on), and one whose values are 2 billion and some hundredths changes, but not in f32.
  defp constants(features, raw, picked) do
    type = Nx.type(raw)
    ask = for %{constant: true, index: i} <- features, do: i

    if ask == [] or (picked == nil and type in [{:f, 32}, {:f, 16}, {:bf, 16}]) do
      features
    else
      columns = Nx.take(raw, Nx.tensor(ask), axis: 1)
      same = fn t -> ask |> Enum.zip(same_in_all(t)) |> Map.new() end
      {own, rounded} = {same.(columns), same.(Nx.as_type(columns, :f32))}

      Enum.map(features, fn f ->
        case own[f.index] do
          nil -> f
          same? -> %{f | constant: same?, lost: not same? and rounded[f.index]}
        end
      end)
    end
  end

  # Whether each column holds one value, without those that are NaN.
  defp same_in_all(t) do
    {n, width} = Nx.shape(t)
    {_, bits} = Nx.type(t)
    bin = t |> Nx.transpose() |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()
    size = div(bits, 8)

    for c <- 0..(width - 1) do
      column = binary_part(bin, c * n * size, n * size)

      column == :binary.copy(binary_part(column, 0, size), n) or
        case t[[.., c]] |> Nx.to_flat_list() |> Enum.filter(&is_number/1) do
          [] -> true
          [v | rest] -> Enum.all?(rest, &(&1 == v))
        end
    end
  end

  # The statistics of each feature, from the lists of them all.
  defp by_column(stats) do
    keys = Map.keys(stats)

    stats
    |> Map.values()
    |> Enum.zip_with(&(keys |> Enum.zip(&1) |> Map.new()))
  end

  defp pixels(flat, stats, flat_test, test) do
    %{min: lo, max: hi, mean: mean, std: std} = all_pixels(stats)
    scale = if hi > lo, do: @bins / (hi - lo), else: 0.0
    bin = flat |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()
    {hist, _, _} = spread(bin, lo, scale, 0.0, 0.0, Tuple.duplicate(0, @bins), 0, 0.0)

    %{
      min: lo,
      max: hi,
      mean: mean,
      std: std,
      test: test && Map.put(all_pixels(test), :brighter, brighter(flat, flat_test)),
      bad: Enum.sum(stats.bad),
      test_bad: if(test, do: Enum.sum(test.bad), else: 0),
      constant: Enum.count(stats.std, &(&1 == 0.0)),
      histogram: Tuple.to_list(hist)
    }
  end

  # The minimum, maximum, mean and standard deviation of every pixel of every image.
  defp all_pixels(stats) do
    lo = stats.min |> Enum.reject(&is_nil/1) |> Enum.min(fn -> 0.0 end)
    hi = stats.max |> Enum.reject(&is_nil/1) |> Enum.max(fn -> 0.0 end)
    count = Enum.sum(stats.count)
    sum = fn f -> Enum.zip_with([stats.count, stats.mean, stats.std], f) |> Enum.sum() end

    if count > 0 do
      mean = sum.(fn [n, m, _] -> n * (m || 0.0) end) / count
      square = sum.(fn [n, m, s] -> n * ((m || 0.0) ** 2 + (s || 0.0) ** 2) end) / count
      %{min: lo, max: hi, mean: mean, std: :math.sqrt(max(square - mean * mean, 0.0))}
    else
      %{min: lo, max: hi, mean: nil, std: nil}
    end
  end

  # Is the mean of the test images further from that of the others than chance takes it? Each
  # image counts as one: its pixels go together.
  defp brighter(flat, flat_test) do
    means = fn t -> t |> Nx.mean(axes: [1]) |> list() |> Enum.reject(&is_nil/1) end
    {a, b} = {mean_std(means.(flat)), mean_std(means.(flat_test))}

    case {a, b} do
      {{n, m, s}, {k, t, u}} when n > 1 and (s > 0 or u > 0) ->
        beyond_chance?((t - m) / mean_error(s, n, u, k), n + k, 1)

      _ ->
        false
    end
  end

  defp mean_std([]), do: nil

  defp mean_std(values) do
    n = length(values)
    mean = Enum.sum(values) / n
    {n, mean, :math.sqrt(Enum.sum(Enum.map(values, &((&1 - mean) ** 2))) / n)}
  end

  ## Rows

  # What the rows of both sides are compared in. The smaller of two sizes of float: 0.1 in f64
  # is not the 0.1 of f32. And a float for integers on one side only: 0.5 is not 0.
  defp common_type(a, a), do: a

  defp common_type({_, size} = a, {_, other} = b) do
    if Nx.Type.float?(a) and Nx.Type.float?(b),
      do: if(size <= other, do: a, else: b),
      else: Nx.Type.merge(a, b)
  end

  defp rows(raw) do
    {n, width} = Nx.shape(raw)
    {_, bits} = Nx.type(raw)
    bin = raw |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()
    size = div(width * bits, 8)
    for i <- 0..(n - 1), do: binary_part(bin, i * size, size)
  end

  # Rows of ids are the same when their texts are, and also when all that tells two texts
  # apart was lost on the way (a word out of the vocabulary, the end of a long one). With
  # `text` at hand the second are `merged`, and not copies of each other.
  defp duplicates(rows, labels, targets, text) do
    labels = labels && List.to_tuple(labels)
    alike = groups(rows)

    disagree = fn groups ->
      if labels, do: Enum.filter(groups, &several?(&1, labels)), else: []
    end

    says = text && said(text, alike)
    groups = if text, do: Enum.flat_map(alike, &groups(&1, says)), else: alike
    conflicting = disagree.(groups)

    %{
      rows: groups |> Enum.map(&(length(&1) - 1)) |> Enum.sum(),
      groups: length(groups),
      few: few(Map.new(groups, &{{hd(&1), length(&1)}, length(&1) - 1})),
      examples: Enum.take(groups, 20),
      conflicting: length(conflicting),
      conflicting_examples: Enum.take(conflicting, 20),
      agree: if(labels, do: out_of_step(groups, labels), else: far_apart(groups, targets)),
      merged: if(text, do: merged(Enum.filter(alike, &several?(&1, says)), disagree, says, text))
    }
  end

  # Do equal rows agree on their label more often than any two rows? One pair of each group, as
  # the many rows of one kind say one thing. Told only where they hardly do, and are enough to
  # show it if they did: what x says of the label, out of what is left to say (Cohen's kappa),
  # is under 0.1 with two standard errors.
  defp out_of_step(groups, labels) do
    pairs =
      for [i, j | _] <- groups, a = elem(labels, i), b = elem(labels, j), do: {a, b}

    n = length(pairs)

    any =
      labels
      |> Tuple.to_list()
      |> Enum.reject(&is_nil/1)
      |> then(fn of ->
        of |> Enum.frequencies() |> Enum.map(fn {_, c} -> (c / length(of)) ** 2 end) |> Enum.sum()
      end)

    if n >= 30 and any < 1 do
      same = Enum.count(pairs, fn {a, b} -> a == b end)
      left = 1 - any
      kappa = (same / n - any) / left
      error = :math.sqrt(max(any * left, 0) / n) / left

      if kappa + 2 * error < 0.1, do: %{groups: n, same: same, any: any}
    end
  end

  # The same for numbers: the correlation between the ranks of the targets of two equal rows.
  defp far_apart(_groups, nil), do: nil

  defp far_apart(groups, targets) do
    known = for {v, i} <- Enum.with_index(targets), is_number(v), do: {v, i}

    {ranks, _} =
      known
      |> Enum.sort()
      |> Enum.chunk_by(&elem(&1, 0))
      |> Enum.flat_map_reduce(0, fn same, before ->
        k = length(same)
        {for({_, i} <- same, do: {i, before + (k - 1) / 2}), before + k}
      end)

    ranks = Map.new(ranks)
    pairs = for [i, j | _] <- groups, a = ranks[i], b = ranks[j], do: (a - b) ** 2
    n = length(pairs)
    middle = (map_size(ranks) - 1) / 2
    spread = ranks |> Map.values() |> Enum.map(&((&1 - middle) ** 2)) |> Enum.sum()

    if n >= 30 and spread > 0 do
      r = 1 - Enum.sum(pairs) / n / (2 * spread / map_size(ranks))
      if r + 2 / :math.sqrt(n) < 0.2, do: %{groups: n, correlation: r}
    end
  end

  defp merged(groups, disagree, says, text) do
    apart = disagree.(groups)
    # One row of each text is enough to see it. Those with different labels come first.
    each = for g <- Enum.take(apart ++ (groups -- apart), 20), do: Enum.uniq_by(g, &says[&1])

    %{
      rows: groups |> Enum.map(&length/1) |> Enum.sum(),
      groups: length(groups),
      conflicting: length(apart),
      examples: each,
      texts: for(i <- each |> List.first([]) |> Enum.take(2), do: {i, elem(text, i)})
    }
  end

  # The indices of the rows that are the same, the largest groups first.
  defp groups(rows), do: rows |> Enum.with_index() |> groups_of()
  defp groups(indices, says), do: indices |> Enum.map(&{says[&1], &1}) |> groups_of()

  defp groups_of(pairs) do
    pairs
    |> Enum.group_by(&elem(&1, 0), &elem(&1, 1))
    |> Map.values()
    |> Enum.filter(&(length(&1) > 1))
    |> Enum.sort_by(&{-length(&1), hd(&1)})
  end

  defp several?(indices, %{} = of), do: indices |> Enum.uniq_by(&of[&1]) |> length() > 1

  defp several?(indices, of),
    do:
      indices |> Enum.map(&elem(of, &1)) |> Enum.reject(&is_nil/1) |> Enum.uniq() |> length() > 1

  # The words of the texts in some groups: what differs in case or punctuation is the same.
  defp said(text, groups), do: for(g <- groups, i <- g, into: %{}, do: {i, says(text, i)})

  defp says(text, i) do
    with [] <- Text.words(elem(text, i)), do: elem(text, i)
  end

  defp leakage(train_rows, test_rows, text, test_text) do
    index = train_rows |> Enum.with_index() |> Enum.group_by(&elem(&1, 0), &elem(&1, 1))
    train = List.to_tuple(train_rows)

    # The last of the rows alike, with the texts at hand the last that says the same.
    copied = fn
      alike, j when text != nil and test_text != nil ->
        said = says(test_text, j)
        alike |> Enum.reverse() |> Enum.find(&(says(text, &1) == said))

      alike, _ ->
        List.last(alike)
    end

    pairs =
      for {row, j} <- Enum.with_index(test_rows),
          alike = Map.get(index, row),
          i = copied.(alike, j),
          do: [j, i]

    times = for [_, i] <- pairs, do: {i, length(index[elem(train, i)])}

    # Equal to a row of another text: no copy, and the network cannot tell them apart.
    merged =
      if text != nil and test_text != nil do
        copied = MapSet.new(pairs, &hd/1)

        for {row, j} <- Enum.with_index(test_rows),
            is_map_key(index, row) and not MapSet.member?(copied, j),
            do: {j, hd(index[row])}
      end

    %{
      rows: length(pairs),
      pairs: Enum.take(pairs, 50),
      few: few(Enum.frequencies(times)),
      merged:
        merged &&
          %{
            rows: length(merged),
            texts:
              for(
                {j, i} <- Enum.take(merged, 1),
                do: {{j, elem(test_text, j)}, {i, elem(text, i)}}
              )
          }
    }
  end

  # Equal rows that are nearly all one of a few, each many times in the training set: a
  # default (who never bought), and not copies, which are of any row. From the count of each
  # `{row, times it is in the training set}`.
  @kinds 5
  @often 5
  defp few(counts) do
    total = counts |> Map.values() |> Enum.sum()

    often =
      counts
      |> Enum.filter(fn {{_, times}, _} -> times >= @often end)
      |> Enum.sort_by(&(-elem(&1, 1)))
      |> Enum.take(@kinds)

    {rows, enough} =
      Enum.reduce_while(often, {0, []}, fn {{_, times}, k}, {rows, taken} ->
        if rows >= 0.95 * total,
          do: {:halt, {rows, taken}},
          else: {:cont, {rows + k, [times | taken]}}
      end)

    if total >= @often and rows >= 0.8 * total,
      do: %{rows: rows, kinds: length(enough), most: Enum.max(enough)}
  end

  # Would as many equal rows come up by themselves, in a table whose values repeat like this?
  # (What `alike/3` says is low: in eight real tables where no row is a copy, it explains from
  # 22 to 80% of them, and by the rows it asks about, down to 13%. So ten times that, and what
  # a count of them varies: where 0.5 are expected, one pair is no copy. The square root of a
  # count varies by about a half.)
  @by_chance 0.1
  @varies 0.82
  @rows_asked 200
  @rows_looked 20_000
  @left 5
  # Values looked at to put the columns of one row in order.
  @cells 50_000

  # How many test rows have an equal one in training, the training set says itself, when enough
  # of its own rows do by chance: as many of them as it has within. (In those tables, split at
  # random 200 times each, that was right on average to 1%, and never off by 5 deviations.)
  # What goes beyond are copies. The pairs within vary too, two rows at a time.
  @twins 20
  defp as_within(%{rows: k} = leaked, %{by_chance: true} = copies, n, tests) do
    share = (copies.rows + copies.groups) / n

    if copies.rows + copies.groups >= @twins do
      expected = share * tests
      sd = :math.sqrt(expected * (1 - share) * (1 + 2 * tests / n))
      beyond = k - expected
      by_chance = k > 0 and beyond < max(5 * max(sd, 1), 0.01 * tests)
      Map.merge(leaked, %{by_chance: by_chance, expected: round(expected)})
    end
  end

  defp as_within(_, _, _, _), do: nil

  defp by_chance?(_rows, _of, _width, 0, _likely), do: false

  defp by_chance?(rows, of, width, found, likely) do
    looked = some(rows, @rows_looked)
    asked = some(of, @rows_asked)
    size = div(byte_size(hd(rows)), width)

    sum =
      asked |> Enum.map(&likely.(length(rows) * alike(&1, looked, {width, size}))) |> Enum.sum()

    expected = sum / length(asked) * length(of) / @by_chance
    :math.sqrt(found) - :math.sqrt(expected) < @varies
  end

  defp some(rows, count) do
    all = List.to_tuple(rows)
    for i <- Tycho.Args.evenly(tuple_size(all), count), do: elem(all, i)
  end

  # How likely another row is to have all the values of this one: the share of those that are
  # not it with its value in the first column, times the share of these with its value in the
  # second too, and so on. (Columns go together: of the husbands, nearly all are married.)
  # Where fewer than 5 are left, the last ones that were more speak for them, as if the
  # columns from there on did not go together: equal rows are more common than it says.
  defp alike(row, looked, {1, _size}),
    # A single column: the same value in three rows or more.
    do: if(Enum.count(looked, &(&1 == row)) >= 3, do: 1.0, else: 0.0)

  defp alike(row, looked, {width, size}) do
    others = Enum.reject(looked, &(&1 == row))

    with_it = fn rows, c ->
      value = binary_part(row, c * size, size)
      Enum.filter(rows, &(binary_part(&1, c * size, size) == value))
    end

    # Its rarest values first: of a category in columns of 0 and 1, the 1 tells the others.
    few = some(others, div(@cells, width))
    columns = Enum.sort_by(0..(width - 1), &length(with_it.(few, &1)))

    Enum.reduce_while(columns, {1.0, others}, fn c, {share, left} ->
      same = with_it.(left, c)

      case length(same) do
        k when k >= @left ->
          {:cont, {share * k / length(left), same}}

        k when k > 0 ->
          {:cont, {share * k / length(left), left}}

        # None of those left: of all of them, then.
        0 ->
          case length(with_it.(others, c)) do
            0 -> {:halt, {0.0, []}}
            k -> {:cont, {share * k / length(others), left}}
          end
      end
    end)
    |> elem(0)
  end

  ## Drift between train and test

  # Images almost the same as another, without those that are copies byte for byte: those are
  # already told.
  defp near({raw, rows, labels}, {raw_test, test_rows, test_labels}, image, ask) do
    if r = Near.search(raw, raw_test, image, ask) do
      rows = List.to_tuple(rows)
      test_rows = if raw_test, do: List.to_tuple(test_rows), else: rows
      labels = labels && List.to_tuple(labels)
      test_labels = if raw_test, do: test_labels && List.to_tuple(test_labels), else: labels

      copies = Enum.reject(r.pairs, fn {j, i, _} -> elem(test_rows, j) == elem(rows, i) end)

      # Within one set, each pair is found from both sides.
      once = fn pairs ->
        pairs =
          if raw_test, do: pairs, else: Enum.uniq_by(pairs, fn {j, i, _} -> Enum.sort([j, i]) end)

        Enum.map(pairs, &Tuple.to_list/1)
      end

      pairs = once.(copies)

      disagree =
        if labels && test_labels,
          do:
            Enum.count(pairs, fn [j, i, _] ->
              {a, b} = {elem(test_labels, j), elem(labels, i)}
              a != nil and b != nil and a != b
            end),
          else: 0

      %{
        rows: length(copies),
        searched: r.searched,
        of: r.of,
        pairs: Enum.take(pairs, 50),
        disagree: disagree,
        alike: once.(r.alike),
        # One each is no group: the pairs say more.
        group: if(r.group == 1 and copies != [], do: nil, else: r.group)
      }
    end
  end

  defp drift(stats, test, names, image) do
    if image do
      []
    else
      features = length(names)

      for {name, %{mean: m, std: s, count: n}, %{mean: t, count: k, std: u}, i} <-
            Enum.zip([names, by_column(stats), by_column(test), 0..(features - 1)]),
          is_number(m) and is_number(t) and is_number(s) and s > 0,
          shift = (t - m) / s,
          abs(shift) > 0.5,
          beyond_chance?((t - m) / mean_error(s, n, u, k), n + k, features) do
        %{index: i, name: name, train: m, test: t, shift: Float.round(shift, 2)}
      end
      |> Enum.sort_by(&(-abs(&1.shift)))
    end
  end

  # A column in cents on one side and in reais on the other, around 0, keeps its mean. Its values
  # are then further from the middle, or closer: most of them, as one enormous value does it to
  # the standard deviation alone.
  @wider 2.5
  defp spread_apart({flat, stats}, {flat_test, test_stats}, names, group) do
    features = length(names)
    moved = stats |> drift(test_stats, names, nil) |> MapSet.new(& &1.index)

    for {name, %{std: s, mean: m}, %{std: u, mean: t}, i} <-
          Enum.zip([names, by_column(stats), by_column(test_stats), 0..(features - 1)]),
        is_number(m) and is_number(t) and s > 0,
        u >= 2 * s or u <= s / 2,
        not MapSet.member?(moved, i),
        far = from_the_middle(flat, i),
        far_test = from_the_middle(flat_test, i),
        {usual, usual_test} = {middle(far), middle(far_test)},
        usual > 0,
        (usual_test >= @wider * usual and u > s) or (usual_test <= usual / @wider and u < s),
        {n, k} = if(group, do: units(group), else: {length(far), length(far_test)}),
        share = Enum.count(far_test, &(&1 > usual)) / length(far_test),
        beyond_chance?((share - 0.5) / :math.sqrt(0.25 / n + 0.25 / max(k, 1)), n + k, features) do
      %{index: i, name: name, train: s, test: u, times: u / s}
    end
    |> Enum.sort_by(&if(&1.times > 0, do: -abs(:math.log(&1.times)), else: -1000))
  end

  defp units(%{train: train, test: test}),
    do: {length(Enum.uniq(apart(train))), length(Enum.uniq(apart(test)))}

  defp from_the_middle(flat, i) do
    values = flat[[.., i]] |> Nx.to_flat_list() |> Enum.filter(&is_number/1)
    middle = middle(values)
    Enum.map(values, &abs(&1 - middle))
  end

  defp middle(values), do: values |> Enum.sort() |> Enum.at(div(length(values), 2))

  # The rows of one person are alike, and a split that takes whole people moves a mean more than
  # one that takes rows. What is within that says so (`by_units`), and is no sign of a bad split.
  defp by_units([], _, _, _, _), do: []

  defp by_units(drift, stats, flat, opts, picked) do
    case opts[:group] do
      %{train: train} ->
        units = train |> then(&if(picked, do: at(&1, picked), else: &1)) |> apart()
        means = List.to_tuple(stats.mean)
        n = length(train)
        k = length(opts[:group].test)

        for d <- drift do
          m = elem(means, d.index)
          values = flat[[.., d.index]] |> Nx.to_flat_list()
          more = vary(for {v, u} <- Enum.zip(values, units), is_number(v), do: {u, v - m})
          sure? = abs(d.shift) > 4 * :math.sqrt(more * (1 / n + 1 / k))
          Map.put(d, :by_units, not sure?)
        end

      _ ->
        Enum.map(drift, &Map.put(&1, :by_units, false))
    end
  end

  # A row of nobody is on its own.
  defp apart(units), do: units |> Enum.with_index() |> Enum.map(fn {u, i} -> u || {:row, i} end)

  # The variance of a sum of values around 0, against that if every row were on its own (the
  # design effect of a sample taken by clusters). Never less than 1.
  defp vary(pairs) do
    alone = pairs |> Enum.map(fn {_, v} -> v * v end) |> Enum.sum()

    together =
      pairs
      |> Enum.group_by(&elem(&1, 0), &elem(&1, 1))
      |> Enum.map(fn {_, vs} -> Enum.sum(vs) ** 2 end)
      |> Enum.sum()

    if alone > 0, do: max(together / alone, 1.0), else: 1.0
  end

  # The same of the classes, all of them together (Rao and Scott's correction of a chi-squared).
  defp classes_vary(labels, test_labels, %{train: train, test: [_ | _] = test}) do
    rows = Enum.zip(labels ++ test_labels, apart(train ++ test))
    rows = Enum.reject(rows, fn {l, _} -> is_nil(l) end)
    n = length(rows)
    shares = rows |> Enum.frequencies_by(&elem(&1, 0)) |> Map.new(fn {c, k} -> {c, k / n} end)

    if map_size(shares) < 2 do
      1.0
    else
      together =
        rows
        |> Enum.group_by(&elem(&1, 1), &elem(&1, 0))
        |> Enum.map(fn {_, of} ->
          size = length(of)
          seen = Enum.frequencies(of)

          # Of the classes this one has none of, only their shares count: all but those seen.
          {here, left} =
            Enum.reduce(seen, {0.0, 1.0}, fn {c, k}, {sum, left} ->
              p = shares[c]
              {sum + (k - size * p) ** 2 / p, left - p}
            end)

          here + size * size * max(left, 0.0)
        end)
        |> Enum.sum()

      max(together / (n * (map_size(shares) - 1)), 1.0)
    end
  end

  defp classes_vary(_, _, _), do: 1.0

  defp targets_vary(targets, %{train: train, test: [_ | _]}) do
    rows = for {v, u} <- Enum.zip(targets, apart(train)), is_number(v), do: {u, v}
    mean = Enum.sum(Enum.map(rows, &elem(&1, 1))) / max(length(rows), 1)
    vary(Enum.map(rows, fn {u, v} -> {u, v - mean} end))
  end

  defp targets_vary(_, _), do: 1.0

  # With the larger of the two spreads for the test side: one enormous value there moves its
  # mean, and its standard deviation as much.
  defp mean_error(s, a, t, b), do: :math.sqrt(s * s / a + max(s, t || 0.0) ** 2 / max(b, 1))

  # The mean of 20 rows is often half a standard deviation from that of the others, and of
  # 1000 features some always is. Once in a hundred sets, with all of them counted.
  defp beyond_chance?(t, rows, features) when rows > 2 do
    t = abs(t)
    t > 6 or 2 * features * (1 - Tycho.Seeds.t_cdf(t, rows - 2)) < 0.01
  end

  defp beyond_chance?(_, _, _), do: false

  ## Outliers

  defp outliers(flat, stats, labels, image, picked) do
    picked = picked && List.to_tuple(picked)

    scores =
      if image,
        do: image_scores(flat, labels),
        else: table_scores(flat, stats)

    scores
    |> Enum.with_index()
    |> Enum.reject(fn {s, _} -> is_nil(s) end)
    |> Enum.sort_by(fn {s, _} -> -s end)
    |> Enum.take(12)
    |> Enum.map(fn {s, i} ->
      %{row: if(picked, do: elem(picked, i), else: i), score: Float.round(s, 2)}
    end)
  end

  defp table_scores(flat, stats) do
    {k, width} = Nx.shape(flat)
    bin = flat |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()
    means = stats.mean |> Enum.map(&(&1 || 0.0)) |> List.to_tuple()
    stds = stats.std |> Enum.map(&if(is_number(&1) and &1 > 0, do: &1)) |> List.to_tuple()
    size = width * 4
    for i <- 0..(k - 1), do: row_z(binary_part(bin, i * size, size), 0, means, stds, 0.0)
  end

  defp row_z(<<v::float-32-native, rest::binary>>, j, means, stds, acc) do
    acc =
      case elem(stds, j) do
        nil -> acc
        s -> max(acc, abs(v - elem(means, j)) / s)
      end

    row_z(rest, j + 1, means, stds, acc)
  end

  defp row_z(<<_::32, rest::binary>>, j, means, stds, acc),
    do: row_z(rest, j + 1, means, stds, acc)

  defp row_z(<<>>, _j, _means, _stds, acc), do: acc

  # Distance to the mean image of the row's class (of all rows without labels), in
  # standard deviations of those distances within the class.
  defp image_scores(flat, labels) do
    n = Nx.axis_size(flat, 0)
    labels = labels || List.duplicate(0, n)
    groups = labels |> Enum.with_index() |> Enum.group_by(&elem(&1, 0), &elem(&1, 1))
    scores = :array.new(n, default: nil)

    groups
    |> Enum.reduce(scores, fn {_class, idx}, acc ->
      rows = Nx.take(flat, Nx.tensor(idx))
      mean = Nx.mean(rows, axes: [0])
      d = rows |> Nx.subtract(mean) |> Nx.pow(2) |> Nx.sum(axes: [1]) |> Nx.sqrt()
      mu = d |> Nx.mean() |> Nx.to_number()
      sd = d |> Nx.standard_deviation() |> Nx.to_number()
      sd = if is_number(sd) and sd > 0, do: sd, else: 1.0

      d
      |> list()
      |> Enum.zip(idx)
      |> Enum.reduce(acc, fn {v, i}, a -> :array.set(i, if(v, do: (v - mu) / sd), a) end)
    end)
    |> :array.to_list()
  end

  defp class_means(flat, labels) do
    n = Nx.axis_size(flat, 0)
    labels = labels || List.duplicate(0, n)

    labels
    |> Enum.with_index()
    |> Enum.reject(&(elem(&1, 0) == nil))
    |> Enum.group_by(&elem(&1, 0), &elem(&1, 1))
    |> Enum.sort()
    |> Enum.map(fn {class, idx} ->
      %{class: class, mean: flat |> Nx.take(Nx.tensor(idx)) |> Nx.mean(axes: [0])}
    end)
  end

  ## Findings

  defp findings(r) do
    [
      &leakage_findings/1,
      &group_findings/1,
      &near_findings/1,
      &List.wrap(&1[:misread]),
      &DataLabels.findings(&1, fn a, b, n, m -> chance(a, b, n, m) end),
      &target_leak_findings/1,
      &bad_findings/1,
      &label_findings/1,
      &conflict_findings/1,
      &merged_findings/1,
      &class_findings/1,
      &order_findings/1,
      &class_shift_findings/1,
      &duplicate_findings/1,
      &unseen_findings/1,
      &drift_findings/1,
      &spread_findings/1,
      &code_findings/1,
      &far_findings/1,
      &scale_findings/1,
      &read_as_amounts_findings/1,
      &target_scale_findings/1,
      &constant_findings/1,
      &same_column_findings/1,
      &wide_findings/1,
      &pixel_findings/1,
      &target_bad_findings/1,
      &target_constant_findings/1,
      &target_capped_findings/1,
      &target_outlier_findings/1,
      &target_shift_findings/1,
      &target_skew_findings/1,
      &outputs_findings/1
    ]
    |> Enum.flat_map(& &1.(r))
    |> Enum.sort_by(&level_order(&1.level))
  end

  defp outputs_findings(%{outputs: 1}) do
    [
      finding(
        "several_outputs",
        "warning",
        "The targets were not checked",
        "y holds numbers that are not whole, and task: says that they are classes.",
        "Give the class of each row, counted from 0. For numbers, leave task: out."
      )
    ]
  end

  # An autoencoder's: there is nothing more to check.
  defp outputs_findings(%{outputs: :input}), do: []

  defp outputs_findings(%{outputs: {:positions, shape}}) do
    [
      finding(
        "several_outputs",
        "info",
        "The targets were not checked",
        "y has an answer for each position of a row (#{inspect(shape)}): a mask, or a tag per " <>
          "word. Only x was looked at.",
        "How rare each class is matters there too: of masks where 9 pixels in 10 are " <>
          "background, a network that only answers background is right 90% of the time."
      )
    ]
  end

  defp outputs_findings(%{outputs: k}) when is_integer(k) do
    [
      finding(
        "several_outputs",
        "info",
        "The targets were not checked",
        "y has #{k} columns of numbers that are neither one-hot nor labels (only 0 and 1). Only x " <>
          "was looked at.",
        "To check them, give one at a time: y[[.., 0]]."
      )
    ]
  end

  defp outputs_findings(_), do: []

  # Names are given from class 0 on, and labels are often counted from 1: every name is then
  # that of the class next to it, and nothing fails.
  defp label_findings(%{classes: classes, named: k}) when is_integer(k) do
    case Enum.filter(classes || [], &(&1.class not in 0..(k - 1)//1)) do
      [] ->
        []

      odd ->
        {lo, hi} = classes |> Enum.filter(&(&1.train + (&1.test || 0) > 0)) |> ends()

        [
          finding(
            "labels",
            "critical",
            "Labels that no name was given for",
            "classes: gives #{count(k, "name")}, from label 0 to #{k - 1}, and the labels go from " <>
              "#{lo} to #{hi}: #{Enum.map_join(Enum.take(odd, 5), ", ", & &1.class)}" <>
              "#{if length(odd) > 5, do: "..."} #{verb(odd, "has", "have")} no name.",
            if(lo == 1 and hi == k,
              do:
                "They are counted from 1, so every name here is that of another class, and a " <>
                  "network with #{k} outputs never learns the last one. Subtract 1 from y.",
              else:
                "A class is the place of its output in the network, from 0 on: give each label " <>
                  "its own, and a name to each of them."
            )
          )
        ]
    end
  end

  defp label_findings(_), do: []

  defp ends(classes), do: classes |> Enum.map(& &1.class) |> Enum.min_max()

  defp level_order("critical"), do: 0
  defp level_order("warning"), do: 1
  defp level_order(_), do: 2

  defp finding(id, level, title, detail, hint),
    do: %{id: id, level: level, title: title, detail: detail, hint: hint}

  @few_values "Its values repeat, and go together, so much that chance alone may make this many equal rows: nothing in them tells copies from different cases. "

  defp leakage_findings(%{leakage: %{rows: k, by_chance: true}, test_rows: t}) when k > 0 do
    [
      finding(
        "leakage",
        "info",
        "Test rows equal to a training one",
        "#{k} of the #{t} test rows (#{pct(k, t)}) have the same values as a training row.",
        @few_values <>
          "If they are other people or things that look the same here, nothing is wrong, and the model will meet them in use as well. Were rows repeated before the split, or are there several of the same person or thing? Then the test score overstates how the model does on unseen ones."
      )
    ]
  end

  defp leakage_findings(%{leakage: %{rows: k, expected: chance}, test_rows: t}) when k > 0 do
    [
      finding(
        "leakage",
        if((k - chance) / t >= 0.05, do: "critical", else: "warning"),
        "Test rows also in the training set",
        "#{k} of the #{t} test rows (#{pct(k, t)}) have the same values as a training row. " <>
          "Chance makes about #{chance} of them, as often as within the training set.",
        "The others look like copies made before the split, or more rows of the same person or thing. The test score counts them as new data and overstates how the model does on unseen rows."
      )
    ]
  end

  defp leakage_findings(%{leakage: %{rows: k, few: %{} = few}, test_rows: t}) when k > 0 do
    [
      finding(
        "leakage",
        "info",
        "Test rows equal to a training one",
        "#{k} of the #{t} test rows (#{pct(k, t)}) have the same values as a training row, and " <>
          "#{if few.rows == k, do: "all", else: few.rows} of them are #{same_few(few)}.",
        "That is how those look of whom nothing is known: who never bought, a blank form, an " <>
          "empty picture. If so, nothing is wrong: the model will meet them in use as well, and " <>
          "without them the test would be of other people. If they are one row written many " <>
          "times, remove it from one side."
      )
    ]
  end

  defp leakage_findings(%{leakage: %{rows: k}, test_rows: t}) when k > 0 do
    [
      finding(
        "leakage",
        cond do
          k / t >= 0.05 -> "critical"
          k / t >= 0.01 -> "warning"
          true -> "info"
        end,
        "Test rows also in the training set",
        "#{k} of the #{t} test rows (#{pct(k, t)}) have exactly the values of a training row.",
        "If they are copies, the test score counts them as new data and overstates how the model does on unseen rows: remove them from one side. If they are other people or things that look the same here, leave them."
      )
    ]
  end

  defp leakage_findings(_), do: []

  defp same_few(%{kinds: 1, most: n}),
    do: "the same row, which the training set has #{n} times"

  defp same_few(%{kinds: k, most: n}),
    do: "one of only #{k} different rows, which the training set has up to #{n} times each"

  defp group_findings(%{groups: %{shared: k} = g, test_rows: t}) when is_integer(k) and k > 0 do
    [
      finding(
        "group_leakage",
        cond do
          g.shared_rows / t >= 0.05 -> "critical"
          g.shared_rows / t >= 0.01 -> "warning"
          true -> "info"
        end,
        "The same #{g.name} in train and test",
        "#{g.shared_rows} of the #{t} test rows (#{pct(g.shared_rows, t)}) are of a #{g.name} " <>
          "with rows in the training set too: #{k} of the #{g.test} in the test set " <>
          "(#{Enum.join(g.examples, ", ")}#{if k > length(g.examples), do: "..."}).",
        "A model can recognize the #{g.name} instead of learning what the label depends on, " <>
          "and the test score then overstates how it does on a new one. Split by " <>
          "#{g.name}: all the rows of one on the same side. It is only right as it is when " <>
          "the model will be used on the ones it was trained on."
      )
    ]
  end

  defp group_findings(%{groups: %{shared: nil, train: units} = g, rows: n}) when units < n do
    [
      finding(
        "grouped",
        "info",
        "The rows are not independent",
        "#{n} rows of #{units} different ones (#{g.name}).",
        "Keep all the rows of one on the same side of every split, and give group: to " <>
          "Tycho.Slices and Tycho.Versus, which then count them and not the rows."
      )
    ]
  end

  defp group_findings(_), do: []

  # As many columns as rows: a plane through all the points, whatever their labels.
  @test_is_seen "The test score counts them as new. "
  @test_is_nan "The prediction of such a row is NaN, and so is the loss of the whole test. "

  defp near_findings(%{near: %{group: k}, test_rows: t}) when k != nil and t != nil do
    [
      finding(
        "near_groups",
        "critical",
        if(k == 1,
          do: "Many test images have a training image almost the same",
          else: "Most test images have many training images almost the same"
        ),
        "For half of them, at least #{k} training #{images(k)} far closer than the next one: " <>
          if(k == 1, do: "the same image in both sets, ", else: "") <>
          "the frames of a video, a burst of photos, or images altered before the split.",
        @test_is_seen <>
          "Split by video (scene, person, original image), and say it with group:. To augment, " <>
          "split first."
      )
    ]
  end

  defp near_findings(%{near: %{group: k}, groups: nil}) when k != nil do
    [
      finding(
        "near_groups",
        "warning",
        "The images come in groups almost the same",
        "Half of them have at least #{k} #{if k == 1, do: "other", else: "others"} far closer than the next one: the frames of a " <>
          "video, a burst of photos, or altered images of the same one.",
        "Keep each group on one side when you split, or the test score is about images the " <>
          "model has seen. Say which go together with group:."
      )
    ]
  end

  defp near_findings(%{near: %{rows: k, searched: n} = near, test_rows: t}) when k > 0 do
    of = "#{k} of the #{n} #{if t, do: "test "}images"
    of = if n < near.of, do: of <> " looked at (of #{near.of})", else: of

    labels =
      case near.disagree do
        0 -> ""
        1 -> " One pair has two different labels."
        d -> " #{d} pairs have two different labels."
      end

    # What is compared is coarse, and plain sea is like plain sea: it is for who looks to say.
    changed =
      "the same one resized, compressed again, cropped or mirrored, the same thing " <>
        "photographed twice, or two things that only look alike (plain sky, two fields)."

    [
      if t do
        finding(
          "near_copies",
          cond do
            k / n >= 0.05 -> "critical"
            k / n >= 0.01 -> "warning"
            true -> "info"
          end,
          "Test images that look almost the same as a training one",
          "#{of} (#{pct(k, n)}) have a training image far closer than chance brings two " <>
            "images of this set: #{changed}#{labels}",
          "Look at the pairs. Those that are the same count as new in the test score: keep " <>
            "both images of each on one side. If they are of the same person or thing, split " <>
            "by it (group:): its other images may look less alike."
        )
      else
        finding(
          "near_copies",
          "info",
          "Images that look almost the same as another",
          "#{of} (#{pct(k, n)}) have another far closer than chance brings two images of this " <>
            "set: #{changed}#{labels}",
          "Look at the pairs, and keep both images of those that are the same on one side " <>
            "when you split."
        )
      end
    ]
  end

  defp near_findings(_), do: []

  defp images(1), do: "image"
  defp images(_), do: "images"

  defp wide_findings(%{image: nil, tokens: false, rows: n, features: features} = r)
       when length(features) >= n do
    equal? = r.duplicates.rows > 0

    [
      finding(
        "wide",
        "info",
        "As many columns as rows, or more",
        "#{length(features)} columns for #{n} rows: even a linear model can fit any labels " <>
          "here, random ones included#{if equal?, do: " (but in rows that are equal)"}, unless " <>
          "the columns repeat each other, so a perfect training score says nothing.",
        "Judge it only on rows it has not seen, start from a small model with strong " <>
          "regularization (weight decay, dropout, stopping early), and compare over several " <>
          "seeds: here they move the score a lot."
      )
    ]
  end

  defp wide_findings(_), do: []

  defp bad_findings(%{image: nil, features: features}) do
    bad = Enum.filter(features, &(&1.bad > 0))
    test = Enum.filter(features, &(&1.test_bad > 0))

    values = fn features, key ->
      k = features |> Enum.map(& &1[key]) |> Enum.sum()
      "In #{names_text(features)}: #{count(k, "value")} in all."
    end

    if(bad == [],
      do: [],
      else: [
        finding(
          "nan",
          "critical",
          "NaN or infinite values",
          values.(bad, :bad),
          "One NaN in a batch makes the loss NaN. Fill them (the mean, a flag column) or drop those rows."
        )
      ]
    ) ++
      if test == [],
        do: [],
        else: [
          finding(
            "nan_test",
            "critical",
            "NaN or infinite values in the test set",
            values.(test, :test_bad),
            @test_is_nan <>
              "Fill them as in the training set, with the training set's own mean, and not the test's."
          )
        ]
  end

  defp bad_findings(%{pixels: %{bad: k, test_bad: t}}) do
    if(k == 0,
      do: [],
      else: [
        finding(
          "nan",
          "critical",
          "NaN or infinite pixels",
          "#{count(k, "pixel value")} #{if k == 1, do: "is", else: "are"} NaN or infinite.",
          "One NaN in a batch makes the loss NaN."
        )
      ]
    ) ++
      if t == 0,
        do: [],
        else: [
          finding(
            "nan_test",
            "critical",
            "NaN or infinite pixels in the test set",
            "#{count(t, "pixel value")} #{if t == 1, do: "is", else: "are"} NaN or infinite.",
            @test_is_nan <> "Look at those images: are they read as the training ones are?"
          )
        ]
  end

  defp bad_findings(_), do: []

  defp conflict_findings(%{duplicates: %{agree: %{correlation: r} = agree}}) do
    [
      finding(
        "conflicting",
        "warning",
        "Identical rows with targets that have nothing in common",
        "Of #{agree.groups} groups of identical training rows, the targets of the first two are " <>
          "as far apart as those of any two rows of the set (rank correlation " <>
          "#{:erlang.float_to_binary(r + 0.0, decimals: 2)}).",
        "Are x and y in step? Shuffled or sorted apart, or joined by the wrong column, each row " <>
          "has the target of another one, and nothing can be learned. If they are in step, " <>
          "these columns say next to nothing about the target of such rows."
      )
    ]
  end

  # Equal rows whose labels are those of any two rows.
  defp conflict_findings(%{duplicates: %{conflicting: k, agree: %{} = agree}}) when k > 0 do
    [
      finding(
        "conflicting",
        "warning",
        "Identical rows with labels that have nothing in common",
        "Of #{agree.groups} groups of identical training rows, the first two have the same label in #{pct(agree.same, agree.groups)}. Any two rows of the set have it in #{pct(agree.any, 1)}.",
        "Are x and y in step? Shuffled or sorted apart, or joined by the wrong column, each row has the label of another one, and nothing can be learned. If they are in step, these columns say next to nothing about the label of such rows."
      )
    ]
  end

  defp conflict_findings(%{duplicates: %{conflicting: k, by_chance: true}}) when k > 0 do
    [
      finding(
        "conflicting",
        "info",
        "Identical rows with different labels",
        "#{count(k, "group")} of identical training rows #{if k == 1, do: "does", else: "do"} not agree on their label.",
        "Its values repeat, and go together, so much that different cases may well look the same here. Then what tells them apart is not in x, and the probability of a model for them should say how often each label comes. But a wrong label looks just like that: look at some of them. No model can get all of them right."
      )
    ]
  end

  defp conflict_findings(%{duplicates: %{conflicting: k, few: %{}}}) when k > 0 do
    [
      finding(
        "conflicting",
        "info",
        "Identical rows with different labels",
        "#{count(k, "group")} of identical training rows #{if k == 1, do: "does", else: "do"} not agree on their label.",
        "Nearly all the equal rows are one of a few, as those of whom nothing is known are: different cases look the same here. No model can get all of them right, and its probability for them should say how often each label comes."
      )
    ]
  end

  defp conflict_findings(%{duplicates: %{conflicting: k}} = r) when k > 0 do
    [
      finding(
        "conflicting",
        "warning",
        "Identical rows with different labels",
        "#{count(k, "group")} of identical training rows #{if k == 1, do: "does", else: "do"} not agree on their label.",
        "No model can get all of them right. If they are copies, some are mislabeled; Tycho.Kino.#{if r.labels, do: "Labels", else: "Examples"} can point out others during training." <>
          if(r.tokens and r.duplicates.merged == nil,
            do:
              " Or they are different texts that became the same ids, with words out of the " <>
                "vocabulary or cut at the end: text: tells them apart.",
            else: ""
          )
      )
    ]
  end

  defp conflict_findings(_), do: []

  defp merged_findings(r), do: merged_here(r) ++ merged_there(r)

  defp merged_there(%{leakage: %{merged: %{rows: k, texts: [{{j, b}, {i, a}}]}}, test_rows: t}) do
    quoted = &"“#{Text.clip(&1, 70)}”"

    [
      finding(
        "merged_test",
        if(k / t > 0.02, do: "warning", else: "info"),
        "Test texts that became the row of another one",
        "#{count(k, "test row")} (#{pct(k, t)}) #{if k == 1, do: "holds", else: "hold"} the ids of a training text that is another: " <>
          "#{quoted.(b)} (test row #{j}) and #{quoted.(a)} (row #{i}), for one.",
        "The network answers both the same. What tells them apart is out of the vocabulary (rare words that share one id) or past the end of the row: keep more words, cut the rare ones in pieces, or make the rows longer."
      )
    ]
  end

  defp merged_there(_), do: []

  defp merged_here(%{duplicates: %{merged: %{rows: k} = m}, rows: n}) when k > 0 do
    [{i, a}, {j, b}] = m.texts
    quoted = &"“#{Text.clip(&1, 70)}”"

    [
      finding(
        "merged",
        if(k / n > 0.02, do: "warning", else: "info"),
        "Different texts became the same row",
        "#{count(k, "training row")} (#{pct(k, n)}) hold the ids of another text: #{quoted.(a)} " <>
          "(row #{i}) and #{quoted.(b)} (row #{j}), for one." <>
          case m.conflicting do
            0 -> ""
            1 -> " One group of them does not even agree on the label."
            c -> " #{c} groups of them do not even agree on the label."
          end,
        "The network cannot tell them apart. What does is out of the vocabulary (rare words that share one id) or past the end of the row: keep more words, cut the rare ones in pieces, or make the rows longer."
      )
    ]
  end

  defp merged_here(_), do: []

  @shuffle "Batches taken in this order show the model a few answers at a time, and it forgets " <>
             "the others. Unless something shuffles the rows on the way to the training, " <>
             "shuffle them once, x and y together, and before splitting them."

  defp order_findings(%{order: %{target: true}}) do
    [
      finding(
        "ordered",
        "warning",
        "The rows are in the order of the target",
        "From the first row to the last the target only goes one way.",
        @shuffle
      )
    ]
  end

  defp order_findings(%{order: %{blocks: blocks, expected: expected, rows: n}}) do
    [
      finding(
        "ordered",
        "warning",
        "The rows come in blocks of one class",
        "The #{n} rows are in #{blocks} blocks with the same class from end to end. In a random " <>
          "order there would be about #{round(expected)}.",
        @shuffle
      )
    ]
  end

  defp order_findings(_), do: []

  defp class_findings(%{classes: nil}), do: []

  defp class_findings(%{classes: classes} = r) do
    amounts =
      if r.amounts,
        do: " If y holds amounts and not classes, say it with task: :regression.",
        else: ""

    present = Enum.filter(classes, &(&1.train > 0))

    imbalance =
      case present do
        [_, _ | _] ->
          big = Enum.max_by(present, & &1.train)
          small = Enum.min_by(present, & &1.train)
          ratio = big.train / small.train

          cond do
            ratio >= 3 ->
              [
                finding(
                  "imbalance",
                  if(ratio >= 10, do: "warning", else: "info"),
                  "Unbalanced classes",
                  "Class #{big.name} has #{big.train} rows, class #{small.name} only #{small.train} (#{round_ratio(ratio)} times fewer).",
                  "Accuracy can look good while the rare classes are ignored: watch their recall (Tycho.Kino.Confusion), and consider class weights or resampling." <>
                    amounts
                )
              ]

            true ->
              []
          end

        [one] when one.train > 1 ->
          [
            finding(
              "one_class",
              "critical",
              "Only one class in training",
              "All #{one.train} training rows are of class #{one.name}.",
              "There is nothing to tell apart, and always saying it is never wrong. Were the labels read right, or only the first rows of a sorted file taken?"
            )
          ]

        _ ->
          []
      end

    missing_train = Enum.filter(classes, &(&1.train == 0 and (&1.test || 0) > 0))
    missing_test = Enum.filter(classes, &(&1.test == 0 and &1.train > 0))

    # Said on its own where nothing else says it.
    read_as =
      if r.amounts && imbalance == [] && missing_train == [] do
        [
          finding(
            "read_as_classes",
            "info",
            "The answers are read as classes",
            "y holds #{r.amounts.count} different whole numbers, from #{r.amounts.low} to #{r.amounts.high}.",
            "If they are amounts (a rating, a count), say it with task: :regression: an amount has checks of its own."
          )
        ]
      else
        []
      end

    read_as ++
      imbalance ++
      if(missing_train != [],
        do: [
          finding(
            "missing_train",
            "warning",
            "Classes only in the test set",
            "#{class_names(missing_train)} #{verb(missing_train, "appears", "appear")} in the test set but not in training.",
            "The model cannot learn them." <> amounts
          )
        ],
        else: []
      ) ++
      if(missing_test != [],
        do: [
          finding(
            "missing_test",
            "info",
            "Classes missing from the test set",
            "#{class_names(missing_test)} #{verb(missing_test, "has", "have")} no test rows.",
            "The test score says nothing about them."
          )
        ],
        else: []
      )
  end

  # Two sets split at random have about the same classes. Both how far they are and whether
  # chance would do it: in a large test set any difference is "significant".
  defp class_shift_findings(%{classes: [_, _ | _] = classes, test_rows: t} = r)
       when is_integer(t) and t > 0 do
    {train, test} = {Enum.map(classes, & &1.train), Enum.map(classes, &(&1.test || 0))}
    {n, m} = {Enum.sum(train), Enum.sum(test)}
    present = classes |> Enum.filter(&(&1.train > 0 and (&1.test || 0) > 0))

    with true <- n > 0 and m > 0 and present != [],
         gap = 0.5 * Enum.sum(Enum.zip_with(train, test, &abs(&1 / n - &2 / m))),
         true <- gap > 0.05 and chance(train, test, n, m) < 0.001 do
      top = Enum.max_by(classes, &abs(&1.train / n - (&1.test || 0) / m))
      vary = r[:units_vary] || 1.0
      by_units? = vary > 1.0 and chance(train, test, n, m, vary) >= 0.001

      [
        finding(
          "class_shift",
          if(gap > 0.1 and not by_units?, do: "warning", else: "info"),
          "The classes have other shares in the test set",
          "Class #{top.name} is #{pct(top.train, n)} of the training rows and #{pct(top.test || 0, m)} of the test's: " <>
            if(by_units?,
              do: "a random split by #{r.groups.name} may do that, with #{few_units(r.groups)}.",
              else: "more than a random split would do."
            ),
          "A classifier learns how common each class is, so its probabilities and its threshold are likely to be off there, and the accuracy of the two sets cannot be compared: look at the recall of each class. " <>
            if(by_units?,
              do:
                "Splits that keep each #{r.groups.name} on one side and the classes alike on both " <>
                  "(stratified by group), or several splits, tell more.",
              else:
                "How were they split (a file in the order of its classes, cut in two, does this), and which one is like the data it will be used on?"
            )
        )
      ]
    else
      _ -> []
    end
  end

  defp class_shift_findings(_), do: []

  defp few_units(%{name: name, train: a, test: b}),
    do: "#{a} in training and #{b} in the test set, and the rows of each #{name} alike"

  # The chi-squared test of two rows of counts with the same shares: how often chance alone
  # does this much.
  defp chance(train, test, n, m, vary \\ 1.0) do
    # The test is of counts that are not tiny: the rarest classes count together until chance
    # would bring five of them to the smaller set.
    cells =
      train
      |> Enum.zip(test)
      |> Enum.filter(fn {a, b} -> a + b > 0 end)
      |> Enum.sort_by(fn {a, b} -> a + b end)
      |> together(5 * (n + m) / min(n, m))

    df = max(1, length(cells) - 1)

    chi2 =
      cells
      |> Enum.map(fn {a, b} ->
        {ea, eb} = {(a + b) * n / (n + m), (a + b) * m / (n + m)}
        (a - ea) ** 2 / ea + (b - eb) ** 2 / eb
      end)
      |> Enum.sum()

    Tycho.Seeds.chi2_tail(chi2 / vary, df)
  end

  defp together([{a, b}, {c, d} | rest], least) when a + b < least,
    do: [{a + c, b + d} | rest] |> Enum.sort_by(fn {a, b} -> a + b end) |> together(least)

  defp together(cells, _least), do: cells

  defp duplicate_findings(%{duplicates: %{rows: k, by_chance: true}, rows: n}) when k > 0 do
    [
      finding(
        "duplicates",
        "info",
        "Duplicated rows",
        "#{count(k, "training row")} (#{pct(k, n)}) #{if k == 1, do: "has", else: "have"} the same values as another one.",
        @few_values <>
          "Look for copies only if no two rows should be of the same person or thing."
      )
    ]
  end

  defp duplicate_findings(%{duplicates: %{rows: k, few: %{} = few}, rows: n}) when k > 0 do
    [
      finding(
        "duplicates",
        "info",
        "Duplicated rows",
        "#{count(k, "training row")} (#{pct(k, n)}) have the same values as another one, and " <>
          "most of them are #{same_few(few)}.",
        "That is how those look of whom nothing is known (who never bought, a blank form), and " <>
          "then nothing is wrong. If it is one row written many times, a join or an append went " <>
          "wrong."
      )
    ]
  end

  defp duplicate_findings(%{duplicates: %{rows: k}, rows: n}) when k > 0 do
    [
      finding(
        "duplicates",
        if(k / n > 0.05, do: "warning", else: "info"),
        "Duplicated rows",
        "#{count(k, "training row")} (#{pct(k, n)}) #{if k == 1, do: "has", else: "have"} exactly the values of another one.",
        "Copies weigh more in the loss than other rows. Usually harmless in small numbers; many of them often mean a join or an append went wrong, unless other people or things can look the same here."
      )
    ]
  end

  defp duplicate_findings(_), do: []

  defp drift_findings(%{drift: [_ | _] = drift} = r) do
    case Enum.reject(drift, & &1.by_units) do
      [] ->
        [
          finding(
            "drift",
            "info",
            "Train and test differ",
            moved(drift),
            "A random split by #{r.groups.name} may do that, with #{few_units(r.groups)}. " <>
              "One test set of so few says little: several splits tell more."
          )
        ]

      sure ->
        [
          finding(
            "drift",
            "warning",
            "Train and test differ",
            moved(sure),
            "The test set does not look like the training set: check how it was split (by time? by source?), and whether both sides are in the same units, with the columns in the same order and standardized with the same numbers."
          )
        ]
    end
  end

  defp drift_findings(_), do: []

  defp spread_findings(%{spread: [_ | _] = spread}) do
    one? = length(spread) == 1

    num = &Tycho.Slices.num/1
    said = fn f -> "#{f.name} (#{num.(f.test)} against #{num.(f.train)})" end

    [
      finding(
        "spread",
        "warning",
        "A feature spreads otherwise in the test set",
        "#{count(length(spread), "feature")} #{if one?, do: "has", else: "have"} a standard deviation in the test set far from that of the training set: " <>
          Enum.map_join(Enum.take(spread, 3), ", ", said) <>
          if(length(spread) > 3, do: "…", else: "."),
        if(Enum.any?(spread, &(&1.test == 0)),
          do:
            "One with 0 has the same value in every test row: was it filled in, or lost on the way? ",
          else: ""
        ) <>
          "Another unit on one side (cents, millimeters), or a standardization with other numbers, does that and may leave the mean where it was. Use on both sides the mean and the standard deviation of the training set."
      )
    ]
  end

  defp spread_findings(_), do: []

  defp moved(drift) do
    "#{count(length(drift), "feature")} #{if length(drift) == 1, do: "has", else: "have"} a mean that moves by more than half a standard deviation from train to test: " <>
      Enum.map_join(Enum.take(drift, 3), ", ", &"#{&1.name} (#{signed(&1.shift)} sd)") <>
      if(length(drift) > 3, do: "…", else: ".")
  end

  defp code_findings(%{image: nil, features: features, rows: n, sampled: sampled}) do
    case Enum.filter(features, & &1.code) do
      [] ->
        []

      coded ->
        said =
          coded
          |> Enum.take(3)
          |> Enum.map_join("; ", fn %{name: name, code: c} ->
            "#{name} is #{plain(c.value)} in #{count(c.rows, "row")} (#{pct(c.rows, n)}), and " <>
              "no other value#{if sampled < n, do: " of the #{sampled} rows sampled"} is " <>
              "#{if(c.value < c.next, do: "below", else: "above")} #{plain(c.next)}"
          end)

        more = length(coded) - 3

        [
          finding(
            "missing_code",
            if(Enum.all?(coded, &doubtful?(&1.code)), do: "info", else: "warning"),
            "A number that may stand for a missing value",
            said <> if(more > 0, do: "; and #{more} more features", else: "") <> ".",
            "If it does, the network takes it for a measure, and a mean or a standard deviation " <>
              "with it in is wrong. Put the mean of the others in its place, and a column that " <>
              "says where it was. If it is a real value, such as a limit, leave it."
          )
        ]
    end
  end

  defp code_findings(_), do: []

  # -1 and 0 may well be measures.
  defp doubtful?(%{value: value} = code), do: value == -1.0 or code.zero

  defp plain(v) when v == trunc(v) and abs(v) < 1.0e15, do: "#{trunc(v)}"
  defp plain(v), do: fmt(v)

  # Of a series of one channel, few rows that go far are worth a look; when many do, it is how
  # the series is (a sound is near zero most of the time, and its words are not).
  @few_rows 0.05

  defp far_findings(%{series: %{far: k, rows: n, top: top}, features: features}) do
    coded? = Enum.any?(features, &(&1.code && &1.code.value == top[:value]))

    if k == 0 or k > max(1, @few_rows * n) or coded? do
      []
    else
      [
        finding(
          "outliers",
          "warning",
          "Extreme values",
          "#{count(k, "row")} of #{n} #{if k == 1, do: "goes", else: "go"} more than #{trunc(@far)} standard deviations " <>
            "from the mean of the series (row #{top.row}: #{fmt(top.value)} at step #{top.step}, #{round_ratio(top.z)} sd).",
          "A fault of the sensor, a unit error, or a row far louder than the others. Look at the " <>
            "rows (below); drop them, clip, or scale each row by its own values."
        )
      ]
    end
  end

  defp far_findings(%{image: nil, tokens: false, features: features}) do
    # Those that are the code of a missing value were told as such.
    far? = fn %{code: code} = f ->
      coded = if code && abs(code.value - f.mean) > @far * f.std, do: code.seen, else: 0
      f.far > coded
    end

    far = features |> Enum.filter(far?) |> Enum.sort_by(&(-&1.zmax))

    if far == [] do
      []
    else
      top = hd(far)

      [
        finding(
          "outliers",
          "warning",
          "Extreme values",
          "#{names_text(far)} #{verb(far, "has", "have")} values more than #{trunc(@far)} standard deviations from their mean (#{top.name}: up to #{round_ratio(top.zmax)} sd).",
          "A typo, a unit error or a long tail. Look at the rows (below); clip, fix or take a log."
        )
      ]
    end
  end

  defp far_findings(_), do: []

  defp unseen_findings(%{unseen: [_ | _] = unseen, test_rows: t}) do
    for %{name: name} = u <- Enum.sort_by(unseen, &(-&1.share)) do
      level = if u.share >= 0.2, do: "warning", else: "info"

      hint =
        "If #{if name, do: "it is an id", else: "they are ids"} looked up in an embedding, the " <>
          "network has learned nothing of the new ones: what it looks up is still what chance " <>
          "gave at the start. Measure these rows apart. If new ones will come in use as well, " <>
          "train an id that stands for any of them, or give the network something else it can " <>
          "know of them; if not, split so that each one is in training too."

      if name,
        do:
          finding(
            "unseen",
            level,
            "Values of #{name} never seen in training",
            "#{u.rows} of the #{t} test rows (#{pct(u.rows, t)}) have a value of #{name} that no " <>
              "training row has: #{u.values} different ones.",
            hint
          ),
        else:
          finding(
            "unseen",
            level,
            "Ids never seen in training",
            "#{pct(u.share, 1)} of the ids of the test set are in no training row: #{u.values} " <>
              "different ones, in #{u.rows} of the #{t} rows (#{pct(u.rows, t)}).",
            hint
          )
    end
  end

  defp unseen_findings(_), do: []

  defp scale_findings(%{image: nil, tokens: false, features: features}) do
    stds = features |> Enum.map(& &1.std) |> Enum.filter(&(is_number(&1) and &1 > 0))

    case stds do
      [_, _ | _] ->
        big = Enum.max_by(features, &(&1.std || 0))

        small =
          features |> Enum.filter(&(is_number(&1.std) and &1.std > 0)) |> Enum.min_by(& &1.std)

        if big.std / small.std > 1000 do
          [
            finding(
              "scale",
              "warning",
              "Features on very different scales",
              "#{big.name} has a standard deviation of #{fmt(big.std)}, #{small.name} of #{fmt(small.std)}.",
              "Gradient descent struggles with that: standardize each feature (subtract the mean, divide by the standard deviation)." <>
                if(small.std < 1.0e-6,
                  do:
                    " Compute them in f64, and without a floor such as max(sd, 1.0e-6): " <>
                      "#{count(Enum.count(stds, &(&1 < 1.0e-6)), "feature")} would become 0.",
                  else: ""
                )
            )
          ]
        else
          []
        end

      _ ->
        []
    end
  end

  defp scale_findings(_), do: []

  defp read_as_amounts_findings(%{numbered: %{count: count, low: low, high: high}}),
    do: [
      finding(
        "read_as_amounts",
        "info",
        "The answers are read as amounts",
        "y holds #{count} different whole numbers, from #{low} to #{high}.",
        "If each is the number of a class, say it with task: :classification: what is said of " <>
          "the target here is of amounts, and classes have checks of their own."
      )
    ]

  defp read_as_amounts_findings(_), do: []

  # The layers start with answers near 0 and about 1 apart: a target that is nowhere near that
  # is learned slowly, and its loss (tiny, or huge) hides it.
  defp target_scale_findings(%{target: %{train: %{std: std, mean: mean}} = target})
       when is_number(std) and is_number(mean) and std > 0 and not is_map_key(target, :several) do
    if std < 0.1 or std > 100 or abs(mean) > 10 * std,
      do: [
        finding(
          "target_scale",
          "info",
          "The target is not on the scale a network starts at",
          "It is #{fmt(mean)} on average, with a standard deviation of #{fmt(std)}.",
          "A network starts with answers near 0 and about 1 apart, and may stop well short of what " <>
            "it can learn, with a loss that looks fine. Train on the target less its mean, over its " <>
            "standard deviation (both of the training rows), and give the panels inverse: to undo " <>
            "it. If the training already does that, there is nothing to change."
        )
      ],
      else: []
  end

  defp target_scale_findings(_), do: []

  defp constant_findings(%{image: nil, tokens: false, features: features}) do
    # A flag written as 1 or left blank has one value, and it says something all the same.
    {blank, constant} =
      features |> Enum.filter(& &1.constant) |> Enum.split_with(&((&1.bad || 0) > 0))

    lost = Enum.filter(features, & &1.lost)
    # In the test set, another value or several.
    other =
      Enum.filter(constant, fn f ->
        is_number(f.test_min) and (f.test_min != f.min or f.test_max != f.min)
      end)

    if(constant == [],
      do: [],
      else: [
        finding(
          "constant",
          if(other == [], do: "info", else: "warning"),
          "Constant features",
          "#{names_text(constant)} always #{verb(constant, "has", "have")} the same value" <>
            if(other == [],
              do: ".",
              else:
                " in the training set, and #{if other == constant, do: verb(constant, "it", "they"), else: names_text(other)} " <>
                  "#{verb(other, "has", "have")} others in the test set."
            ),
          if(other == [],
            do: "They carry no information; they can be dropped.",
            else:
              "Nothing can be learned of what never changes: the weights on it never saw what " <>
                "its other values mean, and those move the prediction all the same. Drop it, or see why " <>
                "the training rows have only one (a sorted file, one source?)."
          )
        )
      ]
    ) ++
      blank_findings(blank) ++
      if lost == [],
        do: [],
        else: [
          finding(
            "constant",
            "warning",
            "Features that stop changing in f32",
            "#{names_text(lost)} #{verb(lost, "has", "have")} different values, and all become " <>
              "the same one in f32, what networks compute in.",
            "f32 keeps 7 digits: of 1733900000.25, not the cents. Subtract the smallest value " <>
              "(of a time, the first) before converting."
          )
        ]
  end

  defp constant_findings(_), do: []

  defp blank_findings([]), do: []

  defp blank_findings(blank) do
    [
      finding(
        "constant",
        "warning",
        "Features with one value, or none",
        Enum.map_join(Enum.take(blank, 5), "; ", fn f ->
          "#{f.name} is #{fmt(f.min)} or not a number (in #{count(f.bad, "row")})"
        end) <> if(length(blank) > 5, do: "; and #{length(blank) - 5} more", else: "") <> ".",
        "If the blank says something (no coupon, not measured), put a number of its own in its " <>
          "place, such as 0: it is then a feature like the others. If it does not, drop it."
      )
    ]
  end

  defp same_column_findings(%{same_columns: [_ | _] = same}) do
    k = length(same)

    [
      finding(
        "same_columns",
        "info",
        "Columns that repeat another",
        "#{k} #{if k == 1, do: "column says", else: "columns say"} the same as another in every row: " <>
          Enum.map_join(Enum.take(same, 3), ", ", fn {a, b} -> "#{a} and #{b}" end) <>
          if(k > 3, do: ", and #{k - 3} more.", else: "."),
        "Nothing is lost by dropping them. With both, what a network attributes to one is shared between the two, and it looks half as important."
      )
    ]
  end

  defp same_column_findings(_), do: []

  defp pixel_findings(%{pixels: %{} = p}) do
    # From 0 to 1, from -1 to 1, or with a mean of 0 and a standard deviation of 1 (which
    # reaches 3 or more): all of them scaled. So is the logarithm of a spectrogram, a few units
    # wide: what slows a network down is a mean many deviations away from 0, or a wide range.
    scaled? =
      max(abs(p.max), abs(p.min)) <= 1.5 or p.std == nil or
        (p.std <= 4 and abs(p.mean) <= max(2, 2 * p.std))

    if(scaled?,
      do: [],
      else: [
        finding(
          "pixel_range",
          "info",
          "Pixels not scaled",
          "Pixel values go from #{fmt(p.min)} to #{fmt(p.max)}.",
          scale_hint(p)
        )
      ]
    ) ++ pixel_drift(p)
  end

  defp pixel_findings(_), do: []

  # Dividing by the largest does not bring to 0 to 1 what goes below 0 (decibels, from -80 to 0),
  # or starts far above it.
  defp scale_hint(%{min: low, max: high}) when low >= 0 and low * 10 <= high do
    top = if high > 128 and high <= 255, do: 255, else: high

    "Networks usually train better on inputs around 0 to 1: divide by #{fmt(top)}, " <>
      "in the test set as well."
  end

  defp scale_hint(p) do
    "Networks usually train better on inputs around 0: take away the mean " <>
      "(#{fmt(p.mean)}) and divide by the standard deviation (#{fmt(p.std)}), with these " <>
      "same two numbers in the test set."
  end

  # One side divided by 255, or standardized, and the other not. And images that are lighter or
  # darker, by more than half a standard deviation of the pixels.
  defp pixel_drift(%{std: s, mean: m, test: %{std: u, mean: t} = test} = train)
       when is_number(s) and is_number(u) and s > 0 and u > 0 do
    wide = fn p -> p.max - p.min end
    times = fn a, b -> max(a / b, b / a) end
    shift = (t - m) / s

    cond do
      times.(s, u) > 3 and times.(wide.(train), wide.(test)) > 3 ->
        [
          finding(
            "drift",
            "critical",
            "The test images are on another scale",
            "Their pixels go from #{fmt(test.min)} to #{fmt(test.max)}, and those of training " <>
              "from #{fmt(train.min)} to #{fmt(train.max)}.",
            "Was one of them divided by 255, or standardized, and the other not? A network knows " <>
              "only the scale it was trained on. Prepare both with the same function."
          )
        ]

      abs(shift) > 0.5 and test.brighter ->
        [
          finding(
            "drift",
            "warning",
            "Train and test differ",
            "The test images are #{if shift > 0, do: "lighter", else: "darker"}: the mean of " <>
              "their pixels is #{fmt(t)}, and #{fmt(m)} in training (#{signed(Float.round(shift, 2))} sd).",
            "Were both scaled the same way? If so, they were taken in another way (camera, " <>
              "light, source): check how the set was split."
          )
        ]

      true ->
        []
    end
  end

  defp pixel_drift(_), do: []

  defp target_leak_findings(%{target: %{correlations: [_ | _] = cs}}) do
    # The total at the end of the file, or a -999 for not known in both columns, is enough for
    # a Pearson near 1. By the ranks, where no row counts more than another, they say nothing
    # of each other.
    {far, leaks} =
      cs
      |> Enum.filter(&(abs(&1.pearson || 0) >= @leak or abs(&1.spearman || 0) >= @leak))
      |> Enum.split_with(&(abs(&1.spearman || 1) < 0.5))

    far_rows(far) ++ given_away(leaks)
  end

  defp target_leak_findings(%{separations: [_ | _] = all, classes: [_ | _] = classes} = r) do
    two? = Enum.count(classes, &(&1.train > 0)) == 2

    # From few rows of the rarer class an AUC is loose: of 14 frauds, one of 0.977 came out
    # as 0.99 or more in nearly half of the samples. (Its error: Hanley and McNeil, 1982.)
    rare = classes |> Enum.map(& &1.train) |> Enum.filter(&(&1 > 0)) |> Enum.min()
    rare = max(rare * r.sampled / r.rows, 1)
    least = fn auc -> auc - 2 * auc * :math.sqrt((1 - auc) / (1 + auc) / rare) end
    orders = fn %{auc: auc} -> two? and auc != nil and auc >= 0.99 and least.(auc) >= 0.98 end

    # The share of the errors of always saying the most common class that it removes.
    removes = &((&1.alone - &1.base) / max(1 - &1.base, 1.0e-9))

    leaks =
      all
      |> Enum.filter(&(removes.(&1) >= 0.95 or (two? and (&1.auc || 0) >= @leak_auc)))
      |> Enum.sort_by(&(-&1.alone))

    if leaks == [] do
      []
    else
      sure? = Enum.any?(leaks, &(removes.(&1) >= 0.95 or orders.(&1)))

      [
        finding(
          "target_leak",
          if(sure?, do: "critical", else: "warning"),
          "Features that #{if sure?, do: "give", else: "almost give"} the class away",
          leak_detail(leaks, classes, two?, Enum.any?(leaks, &(removes.(&1) >= 0.5))),
          "Is it known when the model has to predict? What is measured after the fact, or made from the answer, will not be there, and the test score will lie: drop it. If it is known in time, the problem is easy: a rule on it is the score to beat."
        )
      ]
    end
  end

  defp target_leak_findings(_), do: []

  defp far_rows([]), do: []

  defp far_rows(far) do
    [
      finding(
        "far_rows",
        "warning",
        "A few rows make a feature follow the target",
        Enum.map_join(Enum.take(far, 5), ", ", fn c ->
          "#{c.name} (Pearson #{c.pearson}, by the ranks #{c.spearman})"
        end) <>
          ": some rows are so far from the others in both that they alone make the first number.",
        "Look at the largest and the smallest values: a row with the totals, left at the end of " <>
          "the file, or a code for not known (-999) in both columns. Without them the feature " <>
          "says little of the target by itself."
      )
    ]
  end

  defp given_away([]), do: []

  defp given_away(leaks) do
    # One of them leaves 5% of the squared error.
    sure? = Enum.any?(leaks, &(max(abs(&1.pearson || 0), abs(&1.spearman || 0)) >= @leak_sure))

    [
      finding(
        "target_leak",
        if(sure?, do: "critical", else: "warning"),
        "Features that #{if sure?, do: "give", else: "almost give"} the target away",
        Enum.map_join(Enum.take(leaks, 5), ", ", fn c ->
          "#{c.name} (Pearson #{c.pearson}, Spearman #{c.spearman})"
        end) <> " #{verb(leaks, "follows", "follow")} the target closely.",
        "Is it known when the model has to predict? What is computed from the target, or measured after it, will not be there, and the test score will lie: drop it. If it is known in time (the value of an hour before, say), it is the score to beat: how far off is it by itself?"
      )
    ]
  end

  # With a rare class, always saying the other is right nearly always, and so is any rule:
  # what the feature does is in the order it puts the rows in.
  defp leak_detail(leaks, classes, true, false) do
    rare = classes |> Enum.filter(&(&1.train > 0)) |> Enum.min_by(& &1.train)

    "One feature alone puts a row of class #{rare.name} and another one in the right order " <>
      (leaks
       |> Enum.sort_by(&(-&1.auc))
       |> Enum.take(5)
       |> Enum.map_join(", ", &"#{pct(&1.auc, 1)} of the time (#{&1.name})")) <>
      ". By chance it would be 50% (this is the AUC). It can still take many of the other " <>
      "class for it, as there are so many more."
  end

  defp leak_detail(leaks, _classes, two?, _) do
    "With one feature alone, a rule gets right " <>
      Enum.map_join(Enum.take(leaks, 5), ", ", fn s ->
        "#{pct(s.alone, 1)} of the #{unless s.all?, do: "#{s.rows} "}rows#{unless s.all?, do: " that have it"} " <>
          "(#{s.name}#{if two?, do: ", AUC #{s.auc}"})"
      end) <>
      ". Always saying the most common class gets #{pct(hd(leaks).base, 1)}" <>
      if(hd(leaks).all?, do: ".", else: " of those.") <>
      if(Enum.all?(leaks, & &1.all?),
        do: "",
        else: " The rows without it (not a number) were left out."
      )
  end

  # Many zeros at the bottom are rarely a cut: no sale, no rain, nothing bought.
  defp target_bad_findings(%{target: %{missing: k, test_missing: t}} = r),
    do: not_numbers(k, t, r)

  defp target_bad_findings(%{unlabeled: %{train: k, test: t}} = r), do: not_numbers(k, t, r)
  defp target_bad_findings(_), do: []

  defp not_numbers(0, 0, _), do: []

  defp not_numbers(k, t, %{rows: n, test_rows: m}) do
    sides =
      [k > 0 && "#{k} of the #{n} training rows", t > 0 && "#{t} of the #{m} test rows"]
      |> Enum.filter(& &1)
      |> Enum.join(" and ")

    [
      finding(
        "target_nan",
        "critical",
        "Targets that are NaN or infinite",
        "Those of #{sides}.",
        "One of them in a batch makes the loss NaN. A row without its target teaches nothing: drop it."
      )
    ]
  end

  defp target_constant_findings(%{target: %{lost: true, train: %{n: n, min: value}}}) do
    [
      finding(
        "target_constant",
        "critical",
        "The target stops changing in f32",
        "Its #{n} training rows have different values, and all become the same one in f32, what networks compute in: #{fmt(value)}.",
        "f32 keeps 7 digits. Subtract the smallest value (of a time, the first) before converting, and add it back to what the model says."
      )
    ]
  end

  defp target_constant_findings(%{target: %{train: %{std: std, n: n, min: value}}})
       when std == 0 and n > 1 do
    [
      finding(
        "target_constant",
        "critical",
        "The target never changes",
        "All #{n} training rows have #{fmt(value)}.",
        "There is nothing to learn from them. Was the right column read, or only the first rows of a sorted file?"
      )
    ]
  end

  defp target_constant_findings(_), do: []

  defp target_capped_findings(%{target: %{capped: %{side: :min, value: zero} = c}})
       when zero == 0 do
    [
      finding(
        "target_capped",
        "info",
        "Many targets are exactly zero",
        "#{c.rows} rows (#{pct(c.rows, round(c.rows / c.share))}) have a target of 0, its smallest value.",
        "A mass at zero is often real (nothing happened), and a squared loss pulls every prediction toward it. Consider predicting whether it is zero apart from how much it is when it is not."
      )
    ]
  end

  # Orders of a customer, nights of a stay: a count starts where it starts.
  defp target_capped_findings(%{target: %{capped: %{side: :min, count?: true} = c}}) do
    [
      finding(
        "target_capped",
        "info",
        "Many targets have the smallest value",
        "#{c.rows} rows (#{pct(c.rows, round(c.rows / c.share))}) have a target of #{fmt(c.value)}, and the next ones are #{fmt(c.next)}.",
        "Of a count that starts there, this is ordinary, and a squared loss pulls the predictions toward it. If smaller values were cut to it, the true ones are unknown: the model cannot learn below it."
      )
    ]
  end

  defp target_capped_findings(%{target: %{capped: %{} = c}}) do
    [
      finding(
        "target_capped",
        "warning",
        "The target looks capped",
        "#{c.rows} rows (#{pct(c.rows, round(c.rows / c.share))}) have exactly the #{if c.side == :max, do: "largest", else: "smallest"} value, #{fmt(c.value)}.",
        "If values beyond a limit were cut to it, the model cannot learn past it, and those rows will carry large errors: drop them, or keep in mind that their true value is unknown."
      )
    ]
  end

  defp target_capped_findings(_), do: []

  defp target_outlier_findings(%{
         target: %{outliers: %{count: k, rows: [top | _], limit: limit}, train: t}
       })
       when k > 0 do
    [
      finding(
        "target_outliers",
        "warning",
        "Target values far from the others",
        "#{count(k, "row")} (#{pct(k, t.n)}) #{if k == 1, do: "has", else: "have"} a target more than #{limit} robust standard deviations from the median (row #{top.row}: #{fmt(top.value)}).",
        "A squared loss weighs them heavily. Check them for typos or unit errors; a log of the target or a robust loss (Huber) tames a genuine long tail."
      )
    ]
  end

  defp target_outlier_findings(_), do: []

  defp target_shift_findings(%{target: %{ks: ks, train: t, test: u} = target} = r)
       when is_float(ks) and ks > 0.1 do
    # Two samples of the same values are this far apart once in a thousand times.
    chance = 1.95 * :math.sqrt(1 / t.n + 1 / u.n)
    # The rows of one person have about the same target: it is people that a split draws.
    by_units? = ks <= chance * :math.sqrt(target[:units_vary] || 1.0)

    if ks <= chance,
      do: [],
      else: [
        finding(
          "target_shift",
          if(by_units?, do: "info", else: "warning"),
          "The target differs between train and test",
          "Mean #{fmt(t.mean)} in train, #{fmt(u.mean)} in test; the largest gap between their distributions is #{round(ks * 100)}% of the rows (Kolmogorov-Smirnov).",
          if(by_units?,
            do:
              "A random split by #{r.groups.name} may do that, with #{few_units(r.groups)}. " <>
                "One test set of so few says little: several splits tell more.",
            else:
              "The test set may not measure what the model was trained on: check how it was split (by time, by place?)."
          )
        )
      ]
  end

  defp target_shift_findings(_), do: []

  # (One typo is enough for a skewness: those rows have a finding of their own.)
  defp target_skew_findings(%{target: %{train: %{skew: skew, min: min, n: n}, outliers: far}})
       when skew > 1.5 and min > 0 and (far == nil or far.count == 0 or far.count / n > 0.005) do
    [
      finding(
        "target_skew",
        "info",
        "The target has a long tail",
        "Its skewness is #{Float.round(skew, 1)}: a few large values, many small ones.",
        "Predicting its log often trains better and spreads the error evenly; give Tycho.Kino.Regression `inverse: &Nx.exp/1` to see the errors in the target's own units."
      )
    ]
  end

  defp target_skew_findings(_), do: []

  defp names_text(features) do
    names = Enum.map(features, & &1.name)
    shown = Enum.take(names, 5)

    Enum.join(shown, ", ") <>
      if(length(names) > 5, do: " and #{length(names) - 5} more", else: "")
  end

  defp class_names([one]), do: "Class #{Tycho.Args.shown(one.name)}"

  defp class_names(classes),
    do: "Classes " <> Enum.map_join(classes, ", ", &Tycho.Args.shown(&1.name))

  defp verb([_], one, _many), do: one
  defp verb(_, _one, many), do: many

  defp pct(k, n) when k > 0 and k / n < 0.0005, do: "less than 0.1%"
  defp pct(k, n), do: "#{Float.round(100 * k / n, 1)}%"
  defp count(1, word), do: "1 #{word}"
  defp count(k, word), do: "#{k} #{word}s"
  defp round_ratio(r) when r >= 10, do: round(r)
  defp round_ratio(r), do: Float.round(r, 1)
  defp signed(v) when v > 0, do: "+#{v}"
  defp signed(v), do: "#{v}"

  defp fmt(v) when is_number(v) do
    a = abs(v)

    cond do
      a == 0 -> "0"
      a >= 1.0e4 or a < 1.0e-3 -> :erlang.float_to_binary(v * 1.0, scientific: 1)
      a >= 100 -> "#{round(v)}"
      true -> "#{Float.round(v * 1.0, 3)}"
    end
  end
end
