defmodule Tycho.Predictions do
  @moduledoc """
  The answers of a model to a fixed set of rows, at each epoch, from a training that
  predicts by itself: one written in Python (`run.predictions`), one of Axon that is asked to
  (`predictions: true` in `Tycho.Axon.attach/2`), or a loop of yours (`emit/3`).

  > #### Experimental {: .warning}
  >
  > Its functions and options may still change in a 0.x version.

  The widgets that look at predictions take the model and the data, and predict with the
  weights of each epoch. Where the model is not here, they take what the training sends, and
  are made without the model:

      Tycho.Kino.Confusion.new(run: "resnet", classes: ["cat", "dog", "bird"])
      Tycho.Kino.Calibration.new(run: "resnet")
      Tycho.Kino.Threshold.new(run: "fraud", cost: {50, 1})
      Tycho.Kino.Slices.new(run: "fraud", by: [:class, {:feature, "amount"}], features: names)
      Tycho.Kino.Regression.new(run: "prices", target: "price", features: names)
      Tycho.Kino.Labels.new(run: "films", labels: genres)
      Tycho.Kino.Anomaly.new(run: "payments", recall: 0.8)

  In Python, before the end of each epoch (the guide "Can I watch a PyTorch training here?"
  has more):

      run.predictions(y_val, logits=model(x_val), inputs=x_val)

  A recording keeps them, and `read/2` gives them back as tensors, for the functions that
  take predictions:

      last = Tycho.Predictions.read("resnet.tycho") |> List.last()
      Tycho.Calibration.measure(last.outputs, last.y)
      Tycho.Threshold.choose(last.outputs, last.y, cost: {50, 1})
  """

  alias Tycho.{Anomaly, Labels, Positions}

  @who "Tycho.Predictions.emit/3"
  @tasks [:classification, :regression, :labels, :copies]
  @sent Map.new(@tasks, &{to_string(&1), &1})
  @types %{"f32" => {:f, 32}, "u8" => {:u, 8}, "s32" => {:s, 32}}

  # A model whose predictions come made: what Tycho.Predict takes in the place of one.
  defmodule Sent do
    @moduledoc false
    defstruct [:task, :outputs]
  end

  @doc """
  Sends the predictions of an epoch as a `:predictions` event: `outputs` the model's
  probabilities (`{n, classes}`, or the one column of a sigmoid), or the numbers it
  predicts (`task: :regression`), and `y` the class indices (or one-hot rows), or the targets.
  Before the event of the epoch, with the same rows every time.

  Of several labels a row, `y` has a column of 0 and 1 for each and `outputs` one too, a
  probability or a logit: they are read so when the rows of `y` are not one-hot.

  Of a model that gives an answer for each position of a row (the pixels of a mask, the words of
  a text), `outputs` is `{n, h, w, classes}` or `{n, words, classes}` and `y` has the class of
  each, as an index (below 0, or 255: none) or one-hot. Some thousands of them are sent, spread
  over all the rows and the same ones every time, each as a row: enough for the rarest class to
  be seen. `measure/2` counts all of them.

  Of a model that copies its input (an autoencoder), with `task: :copies`, `outputs` are the
  copies and `y` the rows themselves, of any shape. Neither is sent: only the error of each row
  and of each column, and up close the few rows copied worst, for `Tycho.Kino.Anomaly`.

  Options:
    * `:run`, `:epoch` (counted from 0, as in the other events);
    * `:task`: `:classification`, `:regression`, `:labels` for several labels a row, or
      `:copies` (the first or `:labels`, as `y` says, by default);
    * `:index`: the rows of the data they are (default 0 to n - 1), and `:rows`, how many
      the data has;
    * `:inputs`: the rows of `x`, to be shown with the predictions, and `:features`, the names
      of its columns, with `:categories`, what the numbers of some stand for
      (`%{"color" => ["red", "blue"]}`). Once is enough, at the first epoch: the widgets keep
      them;
    * `:classes`: the names of the classes, or of the labels, once too;
    * of copies, `:anomalies`: 1 for each row that is one and 0 for the others; and `:shuffled`:
      the copies of `Tycho.Anomaly.shuffle(y)`. `:features` go with every epoch.
  """
  def emit(outputs, y, opts \\ []) do
    Tycho.Args.options!(
      opts,
      ~w(run epoch task index rows inputs features categories classes anomalies shuffled)a,
      @who
    )

    if opts[:task] == :copies, do: copies(outputs, y, opts), else: answers(outputs, y, opts)
  end

  defp copies(copies, x, opts) do
    for key <- [:inputs, :categories, :classes],
        opts[key] != nil,
        do: raise(ArgumentError, "#{@who}: #{key}: is not of a model that copies its input")

    x = Tycho.Args.tensor!(x, "y")
    setup = Anomaly.setup!(x, Keyword.take(opts, [:anomalies, :features]), @who)
    emit_copies(copies, opts[:shuffled], setup, opts)
    :ok
  end

  @doc false
  # With what `Tycho.Anomaly.setup!/3` gives of the rows, which is the same at every epoch. It
  # answers with how they are copied.
  def emit_copies(copies, shuffled, setup, opts) do
    {errors, seen, packed} = Anomaly.pack(copies, shuffled, setup, @who)
    features = opts[:features] |> Tycho.Args.names!("features")

    send_event(opts, setup.n, %{
      task: "copies",
      shape: [setup.n, 1],
      outputs: errors,
      y: setup.hits && :binary.list_to_bin(setup.hits),
      features: features && Enum.map(features, &to_string/1),
      copies: packed
    })

    seen
  end

  defp answers(outputs, y, opts) do
    for key <- [:anomalies, :shuffled],
        opts[key] != nil,
        do: raise(ArgumentError, "#{@who}: #{key}: is of a model that copies, with task: :copies")

    outputs = Tycho.Args.tensor!(outputs, "outputs")
    y = Tycho.Args.tensor!(y, "y")
    Tycho.Args.same_rows!(outputs, y, {"the predictions", "y"})

    task = opts[:task] || if(Tycho.Args.labels?(y), do: :labels, else: :classification)

    unless task in @tasks,
      do:
        raise(
          ArgumentError,
          "#{@who}: task: is :classification, :regression, :labels or :copies, got: " <>
            inspect(task)
        )

    {outputs, y, opts} =
      cond do
        task == :classification and Tycho.Args.positions?(Nx.shape(outputs)) ->
          positions!(outputs, y, opts)

        task == :classification ->
          y = Nx.tensor(Tycho.Examples.labels!(y, @who))
          {Tycho.Predict.probabilities(outputs), y, opts}

        task == :labels ->
          {labels!(outputs, y, opts), Nx.as_type(y, :u8), opts}

        true ->
          Tycho.Args.one_answer!(Nx.shape(outputs), @who, "the predictions have shape")
          {number!(outputs, "the predictions"), number!(y, "y"), opts}
      end

    inputs = opts[:inputs] && Tycho.Args.tensor!(opts[:inputs], "inputs")
    if inputs, do: Tycho.Args.same_rows!(inputs, y, {"inputs", "y"})
    features = opts[:features] |> Tycho.Args.names!("features")
    classes = opts[:classes] |> Tycho.Args.names!("classes")

    categories = Tycho.Args.categories!(opts[:categories], features)

    send_event(opts, Nx.axis_size(outputs, 0), %{
      task: to_string(task),
      shape: Tuple.to_list(Nx.shape(outputs)),
      outputs: f32(outputs),
      y: if(task == :labels, do: Nx.to_binary(y), else: f32(y)),
      inputs: inputs && packed(inputs),
      features: features && Enum.map(features, &to_string/1),
      categories: if(categories != %{}, do: by_column(categories)),
      classes: classes && Enum.map(classes, &to_string/1)
    })
  end

  defp send_event(opts, n, predictions) do
    index = Keyword.get_lazy(opts, :index, fn -> Enum.to_list(0..(n - 1)//1) end)

    unless is_list(index) and length(index) == n and
             Enum.all?(index, &(is_integer(&1) and &1 >= 0)),
           do: raise(ArgumentError, "#{@who}: index: expected a list of #{n} rows")

    Tycho.emit(%{}, %{
      type: :predictions,
      run: opts[:run],
      epoch: opts[:epoch],
      predictions:
        Map.merge(predictions, %{
          index: for(i <- index, into: <<>>, do: <<i::32-little>>),
          rows: opts[:rows] || Enum.max(index) + 1
        })
    })
  end

  # The probability of each label.
  defp labels!(outputs, y, opts) do
    Labels.setup!(y, [labels: opts[:classes]], @who)

    if Nx.shape(outputs) != Nx.shape(y),
      do:
        raise(
          ArgumentError,
          "#{@who}: an output for each label, and the predictions have shape " <>
            "#{inspect(Nx.shape(outputs))} for a y of #{inspect(Nx.shape(y))}"
        )

    outputs |> Nx.as_type(:f32) |> Labels.probabilities()
  end

  # Some of the positions, each as a row.
  defp positions!(outputs, y, opts) do
    for key <- [:index, :rows, :inputs, :features, :categories],
        opts[key] != nil,
        do:
          raise(
            ArgumentError,
            "#{@who}: #{key}: is of the rows, and these are an answer for each position"
          )

    {at, some, y} = outputs |> Positions.read!(y, @who) |> Positions.pick()

    opts =
      Keyword.merge(opts, index: at, rows: Nx.size(outputs) |> div(Nx.axis_size(outputs, -1)))

    {Tycho.Predict.probabilities(some), y, opts}
  end

  @doc """
  How often the answers are right, of all of them, with the overlap of each class: for the masks
  of a segmentation, where the accuracy hides the small classes.

      Tycho.Predictions.measure(Axon.predict(model, state, x_test), masks)
      #=> %{accuracy: 0.979, iou: 0.685, count: 819_200, classes: [%{class: 0, ...}, ...]}

  Both as `emit/3` takes them, with an answer for each position or one for each row. The `:iou`
  (intersection over union) of a class is what was right over all that is of it or was said to be,
  and that of the whole is the mean over the classes there are. Of each class, `:classes` also
  has `:count`, how many are of it, `:said`, how many were said to be, and `:right`, the share of
  its own that were found.
  """
  def measure(outputs, y) do
    who = "Tycho.Predictions.measure/2"
    outputs = Tycho.Args.tensor!(outputs, "outputs")
    y = Tycho.Args.tensor!(y, "y")
    Tycho.Args.same_rows!(outputs, y, {"the predictions", "y"})

    if Tycho.Args.positions?(Nx.shape(outputs)) do
      outputs |> Positions.read!(y, who) |> Positions.measure()
    else
      labels = Nx.tensor(Tycho.Examples.labels!(y, who))

      outputs
      |> Nx.reshape({Nx.axis_size(outputs, 0), :auto})
      |> Positions.read_rows!(labels, who)
      |> Positions.measure()
    end
  end

  defp by_column(categories) do
    for c <- 0..(categories |> Map.keys() |> Enum.max()),
        do:
          with(
            {:ok, names} <- Map.fetch(categories, c),
            do: Tuple.to_list(names),
            else: (_ -> nil)
          )
  end

  defp number!(t, what) do
    n = Nx.axis_size(t, 0)

    unless Nx.size(t) == n,
      do:
        raise(
          ArgumentError,
          "#{@who}: one number for each row, and #{what} have shape #{inspect(Nx.shape(t))}"
        )

    Nx.reshape(t, {n, 1})
  end

  defp f32(t), do: t |> Nx.as_type(:f32) |> Nx.to_binary()

  defp packed(t) do
    {name, type} =
      case Nx.type(t) do
        {:u, 8} -> {"u8", {:u, 8}}
        {kind, _} when kind in [:s, :u] -> {"s32", {:s, 32}}
        _ -> {"f32", {:f, 32}}
      end

    data = t |> Nx.as_type(type) |> Nx.to_binary()
    %{shape: Tuple.to_list(Nx.shape(t)), type: name, data: data}
  end

  @doc """
  The predictions in a recording, an entry for each epoch, of its last training (or of the
  one named `:run`), or of a run of `Tycho.Runs.list/2`:

    * `:run`, `:epoch`;
    * `:task`: `:classification`, `:regression`, `:labels` (several a row) or `:copies`;
    * `:outputs`: the probabilities, `{n, classes}` (two columns for a sigmoid) or
      `{n, labels}`, or the numbers predicted, `{n, 1}`; `:y`: the class of each row, or its
      target, or its labels, `{n, labels}`;
    * `:index`: which rows of the data they are, and `:rows`, how many it has;
    * `:inputs`: the rows themselves (`nil` when the training sent none), or `:texts`;
    * `:classes` (or labels) and `:features`: their names, if it gave them, and `:categories`, what the
      numbers of a column stand for (`%{column => names}`).

  Of a model that copies its input, `:outputs` is the error of each row, `{n, 1}`, and `:y` which
  ones are anomalies (`nil` when it was not said): `Tycho.Anomaly` takes the entry as it is.
  """
  def read(run, opts \\ [])

  def read(%Tycho.Run{} = run, opts) do
    Tycho.Args.options!(opts, [:run], "Tycho.Predictions.read/2")
    run |> Tycho.Report.resolve(opts[:run]) |> Tycho.Recorder.of_run() |> last_training(nil)
  end

  def read(path, opts) when is_binary(path) do
    Tycho.Args.options!(opts, [:run], "Tycho.Predictions.read/2")
    path |> Tycho.Recorder.stream() |> last_training(opts[:run] && to_string(opts[:run]))
  end

  defp last_training(events, wanted) do
    events
    |> Enum.reduce({nil, []}, fn {_, _, meta}, {run, found} ->
      name = meta[:run] && to_string(meta[:run])

      cond do
        wanted != nil and name != wanted -> {run, found}
        # Trained again, or another one: from an epoch on when it goes on from there.
        meta[:type] == :start -> {name, before(found, name, meta[:epoch])}
        meta[:type] != :predictions -> {run, found}
        true -> {name, [Map.put(from_event!(meta), :run, meta[:run]) | found]}
      end
    end)
    |> then(fn {run, found} ->
      found |> Enum.filter(&(name(&1.run) == run)) |> Enum.reverse() |> with_inputs()
    end)
  end

  @doc false
  # The `x` and the options that a function of a model and its data takes, of the rows that a
  # training sent. Without the rows themselves, all that is known of each is where it is in
  # the data: there is nothing to search in that.
  def rows(%{task: :copies} = given, opts) do
    samples = {:given, given.index, given.rows}
    {given, opts |> Keyword.put(:samples, samples) |> named(:features, given.features)}
  end

  def rows(given, opts) do
    n = length(given.index)

    opts =
      opts
      |> Keyword.put(:samples, {:given, given.index, given.rows})
      |> named(if(given.task == :labels, do: :labels, else: :classes), given.classes)

    if given.inputs do
      # (Those given by hand may be of other columns: they name them by their place.)
      {given.inputs,
       opts |> named(:features, given.features) |> named(:categories, given.categories)}
    else
      x = given.index |> Nx.tensor(type: :f32) |> Nx.reshape({n, 1})
      opts = Keyword.put(opts, :features, ["row"])

      if given.texts,
        do: {x, named(opts, :text, {:rows, given.texts})},
        else: {x, opts |> without_rows() |> Keyword.put(:discover, false)}
    end
  end

  # A list has the text of each row of the data; a function would need the row.
  defp without_rows(opts),
    do: if(is_list(opts[:text]), do: opts, else: Keyword.delete(opts, :text))

  defp named(opts, _key, nil), do: opts
  defp named(opts, key, names), do: Keyword.put_new(opts, key, names)

  @doc false
  # What the widgets of predictions find in those of a recorded training, for its diagnosis:
  # `[{source, epoch, findings}]`, but for the sources in `but`, which said it while it trained.
  def findings(run, but \\ []) do
    case run |> read() |> Enum.reverse() do
      [] ->
        []

      [last | _] = sent ->
        # The same rows as the last epoch's: the others cannot be compared with it.
        sent = sent |> Enum.take_while(&same_rows?(&1, last)) |> Enum.reverse()
        model = %Sent{task: last.task, outputs: Nx.axis_size(last.outputs, 1)}

        sources =
          case last.task do
            :classification -> [calibration: &calibration/5, slices: &slices/5]
            :regression -> [regression: &regression/5, slices: &slices/5]
            :labels -> [labels: &labels/5]
            :copies -> [anomaly: &anomaly/5]
          end

        for {source, find} <- sources,
            to_string(source) not in but,
            {x, opts} = rows(last, []),
            # (No calibration of a classifier that has learned nothing to tell, and the like.)
            found = attempt(fn -> find.(sent, model, x, last.y, opts) end),
            found != [],
            do: {source, last.epoch, found}
    end
  end

  defp attempt(find) do
    find.()
  rescue
    ArgumentError -> []
  end

  defp same_rows?(a, b),
    do:
      a.index == b.index and a.task == b.task and Nx.shape(a.outputs) == Nx.shape(b.outputs) and
        binary(a.y) == binary(b.y)

  # (Of copies, nothing may be said of the rows.)
  defp binary(y), do: y && Nx.to_binary(y)

  defp calibration(sent, model, x, y, opts) do
    {_, labels, _, few} = Tycho.Calibration.prepare!(model, x, y, opts, "Tycho.Predictions")

    observed =
      for s <- sent do
        s.outputs
        |> Tycho.Calibration.observe(labels, Keyword.take(opts, [:classes]))
        |> Map.merge(%{epoch: s.epoch, few: few})
      end

    Tycho.Calibration.analyze(observed).findings
  end

  defp slices(sent, model, x, y, opts) do
    alias Tycho.Slices
    {setup, x} = Slices.prepare!(model, x, y, opts, "Tycho.Predictions")
    predict = Slices.predictor(model, setup, opts)

    entries =
      for s <- sent do
        errors = s.outputs |> predict.(x) |> Slices.measure(setup)
        {errors |> Slices.observe(setup) |> Map.put(:epoch, s.epoch), errors}
      end

    {_, errors} = List.last(entries)
    by_epoch = for {o, errors} <- entries, do: {o.epoch, Slices.pack(errors)}

    found =
      for slice <- Slices.discover(errors, setup),
          do: Map.put(slice, :history, Slices.history(slice, setup, by_epoch))

    entries |> Enum.map(&elem(&1, 0)) |> Slices.analyze(setup, found) |> Map.get(:findings)
  end

  # (As its widget: not before three epochs.)
  defp regression([_, _, _ | _] = sent, model, x, y, opts) do
    alias Tycho.Regression
    {x, setup} = Regression.prepare!(model, x, y, opts)
    observe = Regression.observer(model, setup, opts, setup.indices)
    observed = for s <- sent, do: s.outputs |> observe.(x) |> Map.put(:epoch, s.epoch)
    Regression.analyze(observed, setup.targets, setup.indices, setup: setup).findings
  end

  defp regression(_sent, _model, _x, _y, _opts), do: []

  defp labels([_, _, _ | _] = sent, _model, _x, y, opts),
    do: Labels.findings(List.last(sent).outputs, y, Keyword.take(opts, [:labels]))

  defp labels(_sent, _model, _x, _y, _opts), do: []

  defp anomaly([_, _, _ | _] = sent, _model, _x, _y, opts),
    do: sent |> List.last() |> Anomaly.findings(Keyword.take(opts, [:features]))

  defp anomaly(_sent, _model, _x, _y, _opts), do: []

  defp name(run), do: run && to_string(run)

  defp before(found, name, epoch) when is_integer(epoch) and epoch > 0,
    do: Enum.reject(found, &(name(&1.run) == name and &1.epoch >= epoch))

  defp before(found, name, _), do: Enum.reject(found, &(name(&1.run) == name))

  # They come once, with the first epoch of the same rows.
  defp with_inputs(epochs) do
    {epochs, _} =
      Enum.map_reduce(epochs, nil, fn e, last ->
        # Each is sent once, and the names of the classes maybe before the rows.
        same? = last != nil and e.index == last.index and shape(e.y) == shape(last.y)
        once = if same?, do: [:inputs, :texts, :classes, :features, :categories], else: []
        e = Enum.reduce(once, e, fn key, e -> Map.update!(e, key, &(&1 || last[key])) end)
        {e, e}
      end)

    epochs
  end

  defp shape(y), do: y && Nx.shape(y)

  @doc false
  # A :predictions event as tensors; raises when it is not well formed.
  def from_event!(%{predictions: %{task: "copies", shape: [n, 1], outputs: errors} = p} = meta)
      when is_integer(n) and n > 0 and byte_size(errors) == 4 * n do
    outputs = errors |> Nx.from_binary(:f32) |> Nx.reshape({n, 1})
    hits = p[:y]
    if hits != nil and not (is_binary(hits) and byte_size(hits) == n), do: malformed!()

    copies =
      case p[:copies] do
        %{shape: [^n | _]} = sent ->
          Anomaly.unpack(sent, Nx.to_flat_list(outputs), hits && :binary.bin_to_list(hits))

        _ ->
          nil
      end

    index = index(p, n)

    %{
      epoch: meta[:epoch],
      task: :copies,
      outputs: outputs,
      y: hits && Nx.from_binary(hits, :u8),
      index: index,
      rows: max(p[:rows] || 0, Enum.max(index) + 1),
      inputs: nil,
      texts: nil,
      classes: nil,
      features: names(p[:features], nil),
      categories: nil,
      copies: copies || malformed!()
    }
  end

  def from_event!(%{predictions: %{shape: [n, k], outputs: outputs, y: y} = p} = meta)
      when is_integer(n) and is_integer(k) and n > 0 and k > 0 and
             byte_size(outputs) == 4 * n * k do
    task = @sent[p[:task]] || :classification
    outputs = outputs |> Nx.from_binary(:f32) |> Nx.reshape({n, k})

    y =
      cond do
        # A byte for each: there are as many as there are predictions.
        task == :labels and byte_size(y) == n * k ->
          y |> Nx.from_binary(:u8) |> Nx.reshape({n, k})

        task != :labels and byte_size(y) == 4 * n ->
          y |> Nx.from_binary(:f32) |> Nx.as_type(if(task == :regression, do: :f32, else: :s64))

        true ->
          malformed!()
      end

    index = index(p, n)

    %{
      epoch: meta[:epoch],
      task: task,
      outputs: if(task == :classification, do: two(outputs), else: outputs),
      y: y,
      index: index,
      rows: max(p[:rows] || 0, Enum.max(index) + 1),
      inputs: inputs(p[:inputs], n),
      texts: names(p[:texts], n),
      classes: names(p[:classes], nil),
      features: names(p[:features], nil),
      categories: categories(p[:categories])
    }
  end

  def from_event!(_), do: malformed!()

  defp index(p, n) do
    case p[:index] do
      i when is_binary(i) and byte_size(i) == 4 * n -> for <<r::32-little <- i>>, do: r
      _ -> Enum.to_list(0..(n - 1)//1)
    end
  end

  defp malformed!,
    do:
      raise(ArgumentError, "the predictions of this epoch are not as run.predictions sends them")

  # One for each column: the names its numbers stand for, or nil.
  defp categories(sent) when is_list(sent) do
    found = for {[_ | _] = names, c} <- Enum.with_index(sent), into: %{}, do: {c, names}
    if found != %{}, do: found
  end

  defp categories(_), do: nil

  defp names([_ | _] = names, n) when n == nil or length(names) == n, do: names
  defp names(_, _), do: nil

  @doc false
  # What is wrong with the images of an event, or nil.
  def misread(%{predictions: %{inputs: %{shape: [n | _]} = sent}} = meta) when is_integer(n) do
    with %Nx.Tensor{} = x <- inputs(sent, n),
         {h, w, 3, order} <- Tycho.Image.guess(x) do
      # Python sends the images it was given with the channels first with them last: as they
      # were, they may be either.
      turned = if order == :last, do: Nx.transpose(x, axes: [0, 3, 1, 2])

      Tycho.Image.misread(x, {h, w, 3, order}, meta[:language]) ||
        (turned && Tycho.Image.misread(turned, {h, w, 3, :first}, meta[:language]))
    else
      _ -> nil
    end
  end

  def misread(_), do: nil

  # The one column of a sigmoid, as the two classes there are.
  defp two(outputs) do
    if Nx.axis_size(outputs, 1) == 1,
      do: Nx.concatenate([Nx.subtract(1, outputs), outputs], axis: 1),
      else: outputs
  end

  defp inputs(%{shape: [n | _] = shape, type: type, data: data}, n)
       when is_map_key(@types, type) do
    {_, bits} = type = @types[type]

    if byte_size(data) == div(bits, 8) * Enum.product(shape),
      do: data |> Nx.from_binary(type) |> Nx.reshape(List.to_tuple(shape))
  end

  defp inputs(_, _), do: nil
end
