defmodule Tycho.Examples do
  @moduledoc """
  Which training examples the network finds hard, and why: every example of a sample is
  followed epoch by epoch, and sorted into what happened to it.

      tracker = Tycho.Examples.track(model, x, y)
      # ... train with Tycho.Axon.attach/2 (it sends the weights each epoch) ...
      result = Tycho.Examples.result(tracker)
      Tycho.Examples.indices(result, :mislabeled)

  `Tycho.Kino.Examples` shows the same live.

  ## What is measured

  At the end of each epoch, for each example: the probability the model gives to the
  example's label, the class it predicts, and the **margin**, how much more the model
  believes the label than the strongest other class (the difference of their logits;
  negative when it predicts another class). Over the epochs:

    * **AUM**, the area under the margin: the mean margin (Pleiss et al., 2020). A wrong
      label is pulled toward its true class by its similar neighbors, so its margin stays
      negative as long as the network has not learned it by heart. One learned by heart
      early, as a large network trained long does with most of them, has a margin like
      any other;
    * **forgetting events**: how many times the example went from right to wrong
      (Toneva et al., 2019);
    * **confidence** and **variability**, the mean and the standard deviation of the
      probability of the label (the "data map" of Swayamdipta et al., 2020).

  ## Categories

  Each example gets the first that applies:

    * `:mislabeled`: a suspect label: the model keeps preferring another class, by far (an
      AUM below -2: its label less than 14% as likely as that class, on average), it gives
      the label under 20% in most epochs, and at the end it either predicts another class
      with confidence (at least `:confident`, default 0.5: a majority; with two classes
      every wrong prediction is) or got it right only by memorizing it after a long time
      wrong. See "How far to trust it". Not said of a class with a negative AUM in most
      examples (of at least 5): the model has not learned the class, usually a rare one, or
      most of its labels are wrong (a few percent of wrong labels among the other classes can
      outnumber a rare one), and from here the two look the same;
    * `:never_learned`: never right in any epoch;
    * `:forgotten`: right at some epoch, wrong at the end;
    * `:unstable`: right at the end, but forgotten at least once on the way;
    * `:easy`: right from the first epochs (the first `:easy` fraction, default 0.1)
      and never forgotten. Often most of the examples: see "Dropping examples" before
      dropping any;
    * `:learned`: the rest.

  ## How far to trust it

  A wrong label and a right one that is unlikely look the same from here: of 100 customers who
  look like those who stay, a few leave. Measured on 13 public datasets (tables, and small
  images and texts given as vectors; 270 trainings of 10 to 60 epochs, networks from linear to
  four layers), with labels changed on purpose, at random or to the class most often confused
  with theirs, and set by how often the network is right on other rows:

  | Right on other rows | Changed | Of the suspects, changed | Of the changed, suspects |
  | ------------------- | ------- | ------------------------ | ------------------------ |
  | 85% or more         | 3%      | 97%                      | 8%                       |
  | 85% or more         | 10%     | 99%                      | 14%                      |
  | 70% to 85%          | 3%      | 67%                      | 11%                      |
  | 70% to 85%          | 10%     | 83%                      | 7%                       |
  | under 70%           | 3%      | 44%                      | 7%                       |
  | under 70%           | 10%     | 53%                      | 2%                       |

  With every label right, it named 0.2% of the examples on average, 1.4% at most.

  Most changed labels are not suspects. Those the network is unsure of are in
  `:never_learned`, `:forgotten` and `:unstable`. Those it learns by heart are right at the
  end, often from early on, and nothing here tells them from right labels: of the 5800 changed
  labels a network had right at the end, 32 were suspects; with networks up to 512 wide trained
  for 100 or 150 epochs, 8 of 3329. So: look at the suspects one by one. They are not the
  list of the wrong labels, and what is not among them is not clean.

  ## Dropping examples

  On the same data, 3000 rows, each trained again three times and tested on 5000 others with
  their true labels:

    * without the `:easy` examples (21% to 93% of the rows, in 12 trainings) the accuracy fell
      by 7 to 74 points, where as many rows drawn at random cost 0 to 8: the network still
      needs to see the plain cases. Toneva et al. (2019) dropped a part of them, not all;
    * without the suspects (13 to 60 rows, in 6 trainings, 4 of them with 10% of the labels
      changed) it fell by 0 to 1.6 points, as it did without as many rows drawn at random:
      too few rows to change the result.

  Classification only: `y` holds one-hot rows or class indices, as in
  `Tycho.Embeddings.labels/1`.

  ## Without the model

  A training whose predictions are computed elsewhere sends them as `:examples` events
  instead: the Python package's `Run.examples`, or `emit/3` from a loop without
  `Tycho.Axon`. `track/1` and `Tycho.Kino.Examples.new/1` follow those, with no
  model and no data: the examples and their labels come with the events.

  A classifier that sends its predictions (`Tycho.Predictions`, `Run.predictions` in Python)
  needs nothing more: its examples are up to 1000 of those rows. They are often of the
  validation, which the training does not see: a wrong label is not learned by heart there, and
  those of a class it does not know yet are never learned. A training that sends both has the
  examples of `Run.examples`.
  """

  defmodule Tracker do
    @moduledoc false
    @derive {Inspect, only: [:id]}
    defstruct [:agent, :id, :labels, :indices]
  end

  # Less than this given to the label, in most epochs (those in which it was memorized at the
  # end do not count for it). Where the classes overlap many a right label is at 0.4.
  @unlikely 0.2

  # And its margin is below this on average: the label is less than e^-2 (14%) as likely as the
  # class the model prefers. With a margin only below 0, where the classes overlap and 3% of the
  # labels were wrong, four in five of the examples named had a right label.
  @doubt -2.0

  @categories [:mislabeled, :never_learned, :forgotten, :unstable, :easy, :learned]
  @options ~w(confident easy)a

  @doc "The categories, in order of priority."
  def categories, do: @categories

  @doc false
  def sample(x, y, samples) do
    {[x, y], idx} = Tycho.Args.sample([x, y], samples)
    {x, y, idx}
  end

  @doc false
  def labels!(y, who \\ "Tycho.Examples")

  def labels!(%Nx.Tensor{} = y, who) do
    n = Nx.axis_size(y, 0)

    case Tycho.Args.targets(y) do
      :column ->
        indices!(y, who)

      :classes ->
        y |> Nx.reshape({n, :auto}) |> Nx.argmax(axis: 1) |> Nx.to_list()

      :columns ->
        Tycho.Args.one_answer!(Nx.shape(y), who, "y has shape")

        raise ArgumentError,
              "#{who} needs one class per row, and y has #{div(Nx.size(y), n)} columns that are " <>
                "not one-hot: several labels a row, or several numbers. For labels, " <>
                "Tycho.Kino.Labels takes them all; here, give one label at a time, y[[.., 0]], with " <>
                "that column of the model's output, Axon.nx(model, & &1[[.., 0..0]]). For " <>
                "numbers, see Tycho.Regression"
    end
  end

  defp indices!(y, who) do
    values = y |> Nx.flatten() |> Nx.to_list()

    case Enum.find(values, &(not (is_number(&1) and &1 >= 0 and &1 == round(&1)))) do
      nil ->
        Enum.map(values, &round/1)

      bad ->
        raise ArgumentError,
              "#{who} needs class labels (class indices or one-hot rows), " <>
                "got a value such as #{inspect(bad)}"
    end
  end

  @doc """
  One epoch's observation of the examples, from the model's probabilities (`{n, classes}`,
  rows summing to 1, or the one column of a sigmoid; logits are told apart, as in
  `Tycho.Calibration.measure/3`) and the labels (class indices, a list or a tensor):
  `%{p, margin, predicted, confidence}`, lists with one value per example (`nil` where the
  model gives NaN).
  """
  def observe(probs, labels) do
    probs =
      probs
      |> Tycho.Args.tensor!("probs")
      |> Tycho.Predict.warn_score("Tycho.Examples")
      |> Tycho.Predict.probabilities()

    labels = labels!(Tycho.Args.tensor!(labels, "labels"))
    {n, k} = Nx.shape(probs)

    unless length(labels) == n,
      do: raise(ArgumentError, "#{n} rows of probabilities for #{length(labels)} labels")

    Tycho.Predict.check_classes!(labels, k, "Tycho.Examples")

    label = labels |> Nx.tensor(type: :s32) |> Nx.new_axis(1)
    logp = probs |> Nx.max(1.0e-7) |> Nx.log()
    p = probs |> Nx.take_along_axis(label, axis: 1) |> Nx.reshape({n})
    own = logp |> Nx.take_along_axis(label, axis: 1) |> Nx.reshape({n})
    is_label = Nx.equal(Nx.iota({n, k}, axis: 1), label)

    other =
      is_label
      |> Nx.select(Nx.Constants.neg_infinity(:f32), logp)
      |> Nx.reduce_max(axes: [1])

    p = numbers(p)

    %{
      p: p,
      margin: own |> Nx.subtract(other) |> numbers(),
      # A row of NaN has no highest one.
      predicted:
        probs |> Nx.argmax(axis: 1) |> Nx.to_flat_list() |> Enum.zip_with(p, &if(&2, do: &1)),
      confidence: probs |> Nx.reduce_max(axes: [1]) |> numbers()
    }
  end

  defp numbers(t), do: t |> Nx.to_flat_list() |> Enum.map(&if(is_number(&1), do: &1))

  @doc false
  # Not one prediction that is a number: what broke is the model, and no example is to blame.
  def broken?(%{p: p}), do: p != [] and not Enum.any?(p, &is_number/1)

  @doc """
  The analysis of a list of observations (oldest first, each `observe/2`'s result with
  an `:epoch`), for the examples with these labels and original indices. Returns
  `%{epochs, examples, counts, unlearned}`; `unlearned` has the classes the model has not
  learned, or only late (over the epochs, it preferred another class for most of their
  examples), and each example is

      %{index, label, category, aum, forgets, learned_at, first_right, right,
        predicted, confidence, mean, variability, correctness, p, history}

  `learned_at` is the epoch from which it stayed right to the end (nil if wrong at the
  end), `first_right` the first epoch it was right, `right` whether it is right at the
  end, `predicted` and `confidence` the last prediction, `mean` and `variability` the
  mean and standard deviation of the probability of its label, `correctness` the share of
  epochs it was right, `p` that probability epoch by epoch and `history` the predicted
  class epoch by epoch. An epoch whose predictions are all NaN is left out: it is the model
  that broke.

  Before the first epoch, or when every epoch is NaN, nothing is measured: no example, and
  every count 0.

  Options: `:confident` (0.5) and `:easy` (0.1), see the moduledoc.
  """
  def analyze(observations, labels, indices, opts \\ []) do
    options!(opts, "Tycho.Examples.analyze/4")
    confident = Keyword.get(opts, :confident, 0.5)
    easy = Keyword.get(opts, :easy, 0.1)
    observations = Enum.reject(observations, &broken?/1)
    n = length(labels)

    unless length(indices) == n and Enum.all?(observations, &(length(&1.p) == n)),
      do:
        raise(
          ArgumentError,
          "the observations, the labels and the indices are not of the same examples"
        )

    if observations == [],
      do: nothing(),
      else: analyzed(observations, labels, indices, confident, easy)
  end

  defp nothing do
    %{epochs: [], examples: [], counts: Map.new(@categories, &{&1, 0}), unlearned: []}
  end

  @doc false
  # The options of analyze/4, where they are given (result/2, the widget).
  def options!(opts, who) do
    Tycho.Args.options!(opts, @options, who)

    case Keyword.get(opts, :confident, 0.5) do
      c when is_number(c) and c > 0 and c <= 1 -> :ok
      c -> raise ArgumentError, "confident: must be a probability above 0, got: #{inspect(c)}"
    end

    case Keyword.get(opts, :easy, 0.1) do
      e when is_number(e) and e >= 0 and e <= 1 ->
        :ok

      e ->
        raise ArgumentError,
              "easy: must be a share of the epochs, from 0 to 1, got: #{inspect(e)}"
    end
  end

  defp analyzed(observations, labels, indices, confident, easy) do
    epochs = Enum.map(observations, & &1.epoch)
    count = length(epochs)
    easy_by = Enum.at(epochs, max(0, ceil(easy * count) - 1))

    columns = fn key ->
      observations |> Enum.map(&Map.fetch!(&1, key)) |> transpose(length(labels))
    end

    examples =
      [
        indices,
        labels,
        columns.(:p),
        columns.(:margin),
        columns.(:predicted),
        columns.(:confidence)
      ]
      |> Enum.zip_with(fn [index, label, p, margin, predicted, confidence] ->
        example(index, label, epochs, p, margin, predicted, confidence, confident, easy_by)
      end)

    unlearned = unlearned(examples)

    examples =
      for e <- examples do
        if e.category == :mislabeled and e.label in unlearned,
          do: %{e | category: fate(e, easy_by)},
          else: e
      end

    counts = Map.new(@categories, fn c -> {c, Enum.count(examples, &(&1.category == c))} end)
    %{epochs: epochs, examples: examples, counts: counts, unlearned: unlearned}
  end

  # A class the model prefers another to for most of its examples: the labels are hardly all
  # wrong, so it has not learned the class.
  defp unlearned(examples) do
    for {label, own} <- Enum.group_by(examples, & &1.label),
        length(own) >= 5,
        2 * Enum.count(own, &(&1.aum < 0)) > length(own),
        do: label
  end

  defp transpose([], n), do: List.duplicate([], n)
  defp transpose(rows, _n), do: rows |> Enum.zip() |> Enum.map(&Tuple.to_list/1)

  defp example(index, label, epochs, p, margin, predicted, confidence, confident, easy_by) do
    right = Enum.map(predicted, &(&1 == label))
    said = Enum.filter(p, &is_number/1)
    margin = Enum.filter(margin, &is_number/1)
    n = length(epochs)
    last_right = List.last(right) || false
    forgets = right |> Enum.chunk_every(2, 1, :discard) |> Enum.count(&(&1 == [true, false]))

    first_right =
      case Enum.find_index(right, & &1) do
        nil -> nil
        i -> Enum.at(epochs, i)
      end

    learned_at =
      if last_right do
        k = right |> Enum.reverse() |> Enum.take_while(& &1) |> length()
        Enum.at(epochs, n - k)
      end

    aum = mean(margin)
    mean_p = mean(said)
    final_confidence = List.last(confidence)

    suspect? =
      said != [] and aum < @doubt and median(said) < @unlikely and
        (last_right or (is_number(final_confidence) and final_confidence >= confident))

    example = %{
      index: index,
      label: label,
      category: :mislabeled,
      aum: aum,
      forgets: forgets,
      learned_at: learned_at,
      first_right: first_right,
      right: last_right,
      predicted: List.last(predicted),
      confidence: final_confidence,
      mean: mean_p,
      variability: std(said, mean_p),
      correctness: if(n > 0, do: Enum.count(right, & &1) / n, else: 0.0),
      p: p,
      history: predicted
    }

    if suspect?, do: example, else: %{example | category: fate(example, easy_by)}
  end

  defp fate(%{first_right: nil}, _easy_by), do: :never_learned
  defp fate(%{right: false}, _easy_by), do: :forgotten
  defp fate(%{forgets: k}, _easy_by) when k > 0, do: :unstable
  defp fate(%{learned_at: at}, easy_by) when at <= easy_by, do: :easy
  defp fate(_, _easy_by), do: :learned

  defp mean([]), do: 0.0
  defp mean(values), do: Enum.sum(values) / length(values)

  defp median(values), do: values |> Enum.sort() |> Enum.at(div(length(values), 2))

  defp std([], _), do: 0.0

  defp std(values, m),
    do: :math.sqrt(Enum.sum(Enum.map(values, &((&1 - m) ** 2))) / length(values))

  ## Following a training without Kino

  @doc """
  Starts following the examples of `x` and `y` during training: every epoch event with
  weights (see `Tycho.Axon.attach/2`) adds an observation; a `:start` event starts
  over. Returns a tracker for `result/2` and `stop/1`.

  Options: `:samples` (how many rows, evenly spaced; default 1000), `:run` (only follow
  this run), `:id` (the listener id).
  """
  def track(model, x, y, opts \\ []) do
    Tycho.Args.options!(opts, ~w(samples id run)a, "Tycho.Examples.track/4")
    x = Tycho.Args.tensor!(x, "x")
    y = Tycho.Args.tensor!(y, "y")
    Tycho.Args.same_rows!(x, y)
    Tycho.Predict.check_input!(model, x)
    Tycho.Predict.one_answer!(model, x, "Tycho.Examples")
    {x, y, indices} = sample(x, y, Keyword.get(opts, :samples, 1000))
    labels = labels!(y)
    Tycho.Predict.check_classes!(labels, Tycho.Predict.outputs(model, x), "Tycho.Examples")
    predict = Tycho.Predict.build(model, indices, labels)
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
            Tycho.Follow.epoch(id, "Tycho.Examples", meta, fn ->
              obs = params |> predict.(x) |> observe(labels) |> Map.put(:epoch, meta[:epoch])
              Agent.update(agent, &[obs | &1])
            end)

          _ ->
            :ok
        end
      end,
      Keyword.take(opts, [:run])
    )

    %Tracker{agent: agent, id: id, labels: labels, indices: indices}
  end

  @doc """
  Starts following the examples of the `:examples` events (see `emit/3`), for a training
  whose predictions are computed elsewhere: another framework, such as the Python
  package's `Run.examples`, or a loop without `Tycho.Axon`; or, without them, of the
  `:predictions` of a classifier (`Tycho.Predictions`). The examples and their
  labels come with the events; events about other examples than the ones followed so
  far, and a `:start` event, start over. Options: `:run`, `:id`.
  """
  def track(opts) when is_list(opts) do
    Tycho.Args.options!(opts, ~w(id run)a, "Tycho.Examples.track/1")
    id = Keyword.get(opts, :id, {__MODULE__, make_ref()})
    empty = %{labels: [], indices: [], observations: [], own: false}
    {:ok, agent} = Agent.start(fn -> empty end)

    Tycho.listen(
      id,
      fn _measurements, meta ->
        case meta do
          %{type: :start} ->
            Agent.update(agent, fn _ -> empty end)

          %{type: :examples} ->
            with {labels, indices, obs} <- from_event(meta) do
              Agent.update(agent, fn s ->
                if(s.own, do: s, else: empty)
                |> add_event(labels, indices, obs)
                |> Map.put(:own, true)
              end)
            end

          %{type: :predictions} ->
            with {labels, indices, obs, _} <- from_predictions(meta),
                 do:
                   Agent.update(
                     agent,
                     &if(&1.own, do: &1, else: add_event(&1, labels, indices, obs))
                   )

          _ ->
            :ok
        end
      end,
      Keyword.take(opts, [:run])
    )

    %Tracker{agent: agent, id: id}
  end

  @doc false
  # The same examples: one more observation. Others: start over.
  def add_event(%{labels: labels, indices: indices} = s, labels, indices, obs),
    do: %{s | observations: [obs | s.observations]}

  def add_event(s, labels, indices, obs),
    do: %{s | labels: labels, indices: indices, observations: [obs]}

  @doc "The analysis so far (see `analyze/4`), with its options."
  def result(tracker, opts \\ [])

  def result(%Tracker{labels: nil} = tracker, opts) do
    s = Tycho.Follow.get(tracker.agent, & &1, "Tycho.Examples")
    analyze(Enum.reverse(s.observations), s.labels, s.indices, opts)
  end

  def result(%Tracker{} = tracker, opts) do
    observations = tracker.agent |> Tycho.Follow.get(& &1, "Tycho.Examples") |> Enum.reverse()
    analyze(observations, tracker.labels, tracker.indices, opts)
  end

  @doc "Stops following."
  def stop(%Tracker{} = tracker), do: Tycho.Follow.stop(tracker.id, tracker.agent)

  ## Examples observed elsewhere

  @doc """
  Emits one epoch's observation of the examples as an `:examples` event, for a training
  that computes its own predictions (a loop without `Tycho.Axon`; the Python
  package's `Run.examples` sends the same event): `probs` the model's probabilities
  (`{n, classes}`, or the one column of a sigmoid), `labels` the class indices (or one-hot rows). `track/1` and
  `Tycho.Kino.Examples.new/1` follow these events.

  Options: `:run`, `:epoch`, `:index` (the rows of the examples in the data; default
  0 to n − 1).
  """
  def emit(probs, labels, opts \\ []) do
    Tycho.Args.options!(opts, ~w(run epoch index)a, "Tycho.Examples.emit/3")

    probs =
      probs
      |> Tycho.Args.tensor!("probs")
      |> Tycho.Predict.warn_score("Tycho.Examples")
      |> Tycho.Predict.probabilities()

    labels = labels!(Tycho.Args.tensor!(labels, "labels"), "Tycho.Examples.emit/3")
    n = length(labels)

    unless Nx.rank(probs) == 2 and Nx.axis_size(probs, 0) == n,
      do:
        raise(ArgumentError, "probs: expected {#{n}, classes}, got: #{inspect(Nx.shape(probs))}")

    index = Keyword.get_lazy(opts, :index, fn -> Enum.to_list(0..(n - 1)//1) end)

    unless is_list(index) and length(index) == n,
      do: raise(ArgumentError, "index: expected a list of #{n} rows, got: #{inspect(index)}")

    obs = observe(probs, labels)

    Tycho.emit(%{}, %{
      type: :examples,
      run: opts[:run],
      epoch: opts[:epoch],
      examples: %{
        index: index,
        label: labels,
        p: obs.p,
        margin: obs.margin,
        predicted: obs.predicted,
        confidence: obs.confidence
      }
    })
  end

  @doc false
  # An :examples event as {labels, indices, observation}; nil when it is not well formed.
  def from_event(%{examples: %{label: labels} = ex} = meta) when is_list(labels) do
    n = length(labels)
    index = Map.get(ex, :index) || Enum.to_list(0..(n - 1)//1)
    columns = [index | Enum.map(~w(p margin predicted confidence)a, &Map.get(ex, &1))]

    if Enum.all?(columns, &(is_list(&1) and length(&1) == n)) and
         Enum.all?(labels, &is_integer/1) do
      p = Enum.map(ex.p, &float/1)

      {labels, index,
       %{
         epoch: Map.get(meta, :epoch),
         p: p,
         margin: Enum.map(ex.margin, &float/1),
         # Where the model gives NaN, no class is the highest (as observe/2 has it).
         predicted: Enum.zip_with(ex.predicted, p, &if(&2, do: &1)),
         confidence: Enum.map(ex.confidence, &float/1)
       }}
    end
  end

  def from_event(_), do: nil

  # As many as `track/4` follows, of the rows whose predictions were sent.
  @of_predictions 1000

  @doc false
  # The same of a :predictions event, and what it says of the rows and of the classes
  # (Tycho.Predictions); nil when they are not of classes, or not well formed.
  def from_predictions(meta) do
    case Tycho.Predictions.from_event!(meta) do
      %{task: :classification} = sent ->
        {[outputs, y], at} = Tycho.Args.sample([sent.outputs, sent.y], @of_predictions)
        labels = Nx.to_flat_list(y)
        obs = outputs |> observe(labels) |> Map.put(:epoch, sent.epoch)

        pick = fn list ->
          list = List.to_tuple(list)
          Enum.map(at, &elem(list, &1))
        end

        {labels, pick.(sent.index), obs,
         %{
           inputs: sent.inputs && Nx.take(sent.inputs, Nx.tensor(at)),
           texts: sent.texts && pick.(sent.texts),
           classes: sent.classes,
           features: sent.features,
           categories: sent.categories
         }}

      _ ->
        nil
    end
  rescue
    ArgumentError -> nil
  end

  defp float(v) when is_number(v), do: v * 1.0
  # A margin of -inf (a probability of 0) comes as an atom from Python.
  defp float(:neg_infinity), do: -16.0
  defp float(:infinity), do: 16.0
  defp float(_), do: nil

  ## Using the result

  @doc """
  The original row indices of the examples in a category (or a list of categories), most
  telling first: the problems by AUM, the lowest first; the easy and learned ones by the epoch
  they were learned, then the highest AUM. Use
  them with `Nx.take/2` to look at those rows, or to drop them and train again.
  """
  def indices(result, categories) do
    categories = categories!(categories)

    result.examples
    |> Enum.filter(&(&1.category in categories))
    |> Enum.sort_by(&telling/1)
    |> Enum.map(& &1.index)
  end

  # The problems first, the lowest margin first; then those that went well, the soonest
  # learned and the surest first.
  defp telling(%{category: c} = e) when c in [:easy, :learned],
    do: {1, e.learned_at, -e.aum, e.index}

  defp telling(e), do: {0, e.aum, e.index}

  @doc """
  The examples as plain rows, for `Kino.DataTable.new/1`: one map per example, the most
  suspicious (lowest AUM) first. Pass `:category` to keep one category.
  """
  def rows(result, opts \\ []) do
    Tycho.Args.options!(opts, [:category], "Tycho.Examples.rows/2")
    category = Keyword.get(opts, :category)
    if category, do: categories!(category)

    result.examples
    |> Enum.filter(&(category == nil or &1.category == category))
    |> Enum.sort_by(&{&1.aum, &1.index})
    |> Enum.map(fn e ->
      %{
        "index" => e.index,
        "label" => e.label,
        "category" => Atom.to_string(e.category),
        "predicted" => e.predicted,
        "confidence" => round3(e.confidence),
        "aum" => round3(e.aum),
        "forgets" => e.forgets,
        "learned at" => e.learned_at
      }
    end)
  end

  defp categories!(categories) do
    categories = List.wrap(categories)

    case Enum.reject(categories, &(&1 in @categories)) do
      [] ->
        categories

      [bad | _] ->
        raise ArgumentError,
              "#{inspect(bad)} is not a category. The categories: #{inspect(@categories)}"
    end
  end

  defp round3(v) when is_float(v), do: Float.round(v, 3)
  defp round3(v), do: v
end
