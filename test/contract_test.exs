Code.require_file("support/answers.exs", __DIR__)

defmodule Tycho.ContractTest do
  # What each widget owes to each kind of answer, as the tables below say:
  #
  #   * yes: it measures it, and its numbers are those worked out here, without Tycho;
  #   * one: it takes one column at a time. Not told which, it says that it took one, or refuses
  #     and says that there are several. Told which, it is a yes;
  #   * no: it refuses, or says that this is not for it.
  #
  # A widget that shows numbers of an answer that it does not read, and says nothing, fails.
  # Forecast, Labels and Anomaly are experimental, and are held to their columns all the same.
  use ExUnit.Case, async: false

  import Kino.Test

  alias Tycho.Answers

  @moduletag :capture_log
  setup :configure_livebook_bridge

  @tables """
  | The model answers | Confusion | Examples | Calibration | Threshold | Labels |
  |---|---|---|---|---|---|
  | one of several classes | yes | yes | yes | one | no |
  | yes or no | yes | yes | yes | yes | yes |
  | yes or no, in two outputs | yes | yes | yes | yes | no |
  | a number | no | no | no | no | no |
  | several numbers | no | no | no | no | no |
  | several labels | one | one | one | one | yes |
  | a copy of its input | no | no | no | no | no |
  | a score with no limit | no | no | no | no | no |
  | one for each position | no | no | no | no | no |

  | The model answers | Regression | Forecast | Anomaly | Slices | Embeddings |
  |---|---|---|---|---|---|
  | one of several classes | no | no | no | yes | yes |
  | yes or no | no | no | no | yes | yes |
  | yes or no, in two outputs | no | no | no | yes | yes |
  | a number | yes | yes | no | yes | yes |
  | several numbers | one | yes | no | one | one |
  | several labels | no | no | no | one | one |
  | a copy of its input | one | no | yes | one | one |
  | a score with no limit | no | no | no | no | yes |
  | one for each position | no | no | no | no | no |
  """

  @panels ~w(Confusion Examples Calibration Threshold Slices Embeddings Regression Forecast
             Labels Anomaly)

  # What it is to say that an answer is not of the widget, or that it is one of several.
  @not_for_it ~r/look like scores|an error or a distance|targets are only 0 and 1|every row has one label|add up to 1|inputs have the answer|one of \d+ outputs/i
  @several ~r/one of \d+ outputs|output 0 of|first of the \d+ columns|one label at a time|class: says which one/i

  setup_all do
    :logger.add_handler(:contract, __MODULE__, %{})
    on_exit(fn -> :logger.remove_handler(:contract) end)
    %{answers: Answers.all(), promised: promised()}
  end

  test "the tables have every widget and every kind of answer", context do
    assert context.promised |> Map.keys() |> Enum.map(&elem(&1, 1)) |> Enum.uniq() |> Enum.sort() ==
             Enum.sort(@panels)

    assert context.promised |> Map.keys() |> Enum.map(&elem(&1, 0)) |> Enum.uniq() |> Enum.sort() ==
             context.answers |> Enum.map(& &1.kind) |> Enum.uniq() |> Enum.sort()
  end

  # README.md says that what is experimental is marked so in its documentation.
  test "the docs agree on what is experimental" do
    {:ok, modules} = :application.get_key(:tycho, :modules)
    group = Mix.Project.config()[:docs][:groups_for_modules][:Experimental]

    assert Enum.sort(group) ==
             Enum.sort(for m <- modules, doc(m) =~ "> #### Experimental {: .warning}", do: m)

    [_, listed] = String.split(doc(Tycho.Kino), "**Experimental**")
    [listed | _] = String.split(listed, "\n\n")

    assert Enum.sort(for [_, name] <- Regex.scan(~r/`(Tycho\.Kino\.\w+)`/, listed), do: name) ==
             Enum.sort(for m <- group, "Tycho.Kino." <> _ = name <- [inspect(m)], do: name)
  end

  defp doc(module) do
    case Code.fetch_docs(module) do
      {:docs_v1, _, _, _, %{"en" => doc}, _, _} -> doc
      _ -> ""
    end
  end

  for panel <- @panels do
    test "#{panel} does what its table says with each kind of answer", context do
      Process.register(self(), :contract)

      broken =
        for a <- context.answers,
            {opts, owed} <-
              owed(unquote(panel), context.promised[{a.kind, unquote(panel)}], a.kind),
            why = broken(unquote(panel), owed, a, opts),
            do: "#{a.kind} (#{a.name}) #{inspect(opts)}: #{why}"

      assert broken == [], Enum.join(broken, "\n")
    end
  end

  defp promised do
    for table <- String.split(@tables, "\n\n"),
        String.starts_with?(table, "| The model answers"),
        [[_ | panels], _line | rows] =
          table |> String.split("\n", trim: true) |> Enum.map(&cells/1),
        [kind | owed] <- rows,
        {panel, cell} <- Enum.zip(panels, owed),
        into: %{},
        do: {{kind, panel}, cell}
  end

  defp cells(line), do: line |> String.split("|", trim: true) |> Enum.map(&String.trim/1)

  # With the one that is asked for. (Of several labels, the column of the model has to be taken
  # out too: that is a yes or no.)
  defp owed("Threshold", "one", "one of several classes"), do: [{[], "one"}, {[class: 1], "yes"}]
  defp owed("Slices", "one", "several labels"), do: [{[], "one"}, {[output: 1], "no"}]
  defp owed("Slices", "one", _kind), do: [{[], "one"}, {[output: 1], "yes"}]
  defp owed("Regression", "one", _kind), do: [{[], "one"}, {[output: 1], "yes"}]
  defp owed(_panel, cell, _kind), do: [{[], cell}]

  ## The widget

  # Why the widget does not do what it owes, or nil.
  defp broken(panel, owed, a, opts) do
    run = "contract#{System.unique_integer([:positive])}"
    heard = fn _, m -> if m[:type] == :findings, do: send(:contract, {:said, m.findings}) end
    Tycho.listen(run, heard, run: run)
    module = Module.concat(Tycho.Kino, panel)
    all = [run: run, id: {run, panel}] ++ opts
    args = if panel == "Anomaly", do: [a.model, a.x, all], else: [a.model, a.x, a.y, all]

    case made(module, args) do
      {:refuses, why} ->
        refused(owed, why)

      widget ->
        Tycho.emit(%{}, %{type: :start, run: run, epochs: 3})

        for e <- 0..2,
            do:
              Tycho.emit(%{"loss" => 1.0}, %{type: :epoch, run: run, epoch: e, params: a.params})

        Tycho.emit(%{}, %{type: :done, run: run})
        wait(fn said -> wrong(owed, panel, connect(widget, nil, 30_000), said, a, opts) end)
    end
  after
    for %{id: id} <- :telemetry.list_handlers(Tycho.event()),
        String.contains?(inspect(id), "contract"),
        do: :telemetry.detach(id)

    heard("")
  end

  defp made(module, args) do
    apply(module, :new, args)
  rescue
    e in ArgumentError -> {:refuses, Exception.message(e)}
  end

  defp refused("yes", why), do: "refuses: #{why}"
  defp refused("no", _why), do: nil

  defp refused("one", why),
    do: if(why =~ @several, do: nil, else: "does not say of which: #{why}")

  # Until it is right, for 10 s at most: some work in a process of their own.
  defp wait(wrong, said \\ "", tries \\ 500) do
    said = heard(said)
    why = wrong.(said)

    if why && tries > 0 do
      Process.sleep(20)
      wait(wrong, said, tries - 1)
    else
      why
    end
  end

  defp heard(said) do
    receive do
      {:said, more} -> heard(said <> text(more))
    after
      0 -> said
    end
  end

  def log(%{level: level, msg: {:string, said}}, _) when level in [:warning, :error] do
    if Process.whereis(:contract), do: send(:contract, {:said, IO.chardata_to_string(said)})
  end

  def log(_, _), do: :ok

  defp text(said), do: inspect(said, limit: :infinity, printable_limit: :infinity)

  defp wrong(_owed, _panel, %{error: error}, _said, _a, _opts) when error != nil, do: error

  defp wrong("yes", panel, page, said, a, opts) do
    with nil <- of_last_epoch(page), nil <- doubts(said <> text(page), opts) do
      expected = expected(panel, a, opts)
      shown = shown(panel, page)

      Enum.find_value(expected, fn {what, value} ->
        if not close?(value, shown[what]),
          do: "#{what} is #{inspect(shown[what], limit: 8)}, and not #{inspect(value, limit: 8)}"
      end)
    end
  end

  defp wrong(owed, _panel, page, said, _a, _opts) do
    first_of = with %{labels: %{first_of: k}} <- page, do: k, else: (_ -> nil)
    said = said <> text(page) <> if(first_of, do: "first of the #{first_of} columns", else: "")

    says =
      if owed == "no",
        do: Regex.compile!(@not_for_it.source <> "|" <> @several.source, "i"),
        else: @several

    if said =~ says, do: nil, else: "shows numbers, and does not say that it is not for it"
  end

  # (Asked for one of several, it goes on saying so.)
  defp doubts(said, []),
    do: with([what] <- Regex.run(@not_for_it, said), do: "says that it is not for it: #{what}")

  defp doubts(_said, _opts), do: nil

  defp of_last_epoch(page) do
    epochs = page[:epochs] || page[:history] || page[:frames] || page[:columns]
    if match?(%{epoch: 2}, List.last(epochs)), do: nil, else: "has not got to the last epoch"
  end

  defp close?(a, b) when is_list(a) and is_list(b),
    do: length(a) == length(b) and Enum.zip_reduce(a, b, true, &(&3 and close?(&1, &2)))

  defp close?(a, b) when is_number(a) and is_number(b), do: abs(a - b) <= 0.002 + 1.0e-3 * abs(a)
  defp close?(a, b), do: a == b

  ## What it shows

  defp shown("Confusion", page), do: List.last(page.history) |> Map.take([:pred, :probs])

  defp shown("Examples", page),
    do: %{pred: page.stats.predicted, mean: page.stats.mean, labels: page.labels}

  defp shown("Calibration", page), do: List.last(page.epochs).metrics
  defp shown("Threshold", page), do: List.last(page.epochs) |> Map.put(:positives, page.positives)
  defp shown("Slices", page), do: List.last(page.epochs) |> Map.put(:task, page.task)

  defp shown("Embeddings", page) do
    p3 = List.last(page.frames).p3 |> Enum.chunk_every(3)
    %{labels: page.labels.values, spread: spread(p3)}
  end

  defp shown("Regression", page) do
    last = List.last(page.epochs)
    Map.merge(last.metrics, %{predictions: last.predictions, targets: page.targets})
  end

  defp shown("Labels", page), do: List.last(page.epochs).metrics
  defp shown(panel, page) when panel in ~w(Forecast Anomaly), do: List.last(page.epochs).metrics

  ## What it is, worked out without Tycho

  defp expected("Confusion", a, _), do: %{pred: predicted(a), probs: probs(a)}

  defp expected("Examples", a, _),
    do: %{pred: predicted(a), mean: said_of_right(a), labels: classes(a)}

  defp expected("Calibration", a, _) do
    probs = probs(a)

    %{
      accuracy: accuracy(a),
      confidence: probs |> Enum.map(&Enum.max/1) |> mean(),
      nll: a |> said_of_right() |> Enum.map(&(-:math.log(max(&1, 1.0e-12)))) |> mean(),
      brier:
        Enum.zip_with(probs, classes(a), fn row, c ->
          row
          |> Enum.with_index(fn p, i -> (p - if(i == c, do: 1, else: 0)) ** 2 end)
          |> Enum.sum()
        end)
        |> mean()
    }
  end

  defp expected("Threshold", a, opts) do
    class = opts[:class] || 1
    scores = for row <- a.out, do: score(row, class)
    yes = for c <- classes(a), do: c == class
    %{auc: auc(scores, yes), positives: Enum.count(yes, & &1)}
  end

  defp expected("Slices", a, opts) do
    if a.kind in ["a number", "several numbers", "a copy of its input"],
      do: %{task: :regression, error: errors(a, opts[:output] || 0) |> Enum.map(&abs/1) |> mean()},
      else: %{task: :classification, error: 1 - accuracy(a)}
  end

  defp expected("Embeddings", a, _) do
    number? = a.kind == "a number"
    k = length(hd(a.out))
    labels = if number?, do: Enum.map(a.truth, &hd/1), else: classes(a)
    # The layer of the answers is there when there are several. The distances between the points
    # are those between them, when there are three or fewer: three axes have them all.
    points = if a.activation == :softmax, do: probs(a), else: a.out
    if k in 2..3, do: %{labels: labels, spread: spread(points)}, else: %{labels: labels}
  end

  defp expected("Regression", a, opts) do
    column = opts[:output] || 0
    errors = errors(a, column)
    targets = Enum.map(a.truth, &Enum.at(&1, column))
    squares = fn list -> list |> Enum.map(&(&1 ** 2)) |> mean() end

    %{
      predictions: Enum.map(a.out, &Enum.at(&1, column)),
      targets: targets,
      mae: errors |> Enum.map(&abs/1) |> mean(),
      rmse: :math.sqrt(squares.(errors)),
      bias: mean(errors),
      r2: 1 - squares.(errors) / squares.(Enum.map(targets, &(&1 - mean(targets))))
    }
  end

  defp expected("Forecast", a, _) do
    steps = for c <- 0..(length(hd(a.out)) - 1), do: errors(a, c)
    by_step = for errors <- steps, do: errors |> Enum.map(&abs/1) |> mean()
    %{mae: mean(by_step), by_step: by_step, bias: steps |> List.flatten() |> mean()}
  end

  defp expected("Labels", a, _) do
    pairs = Enum.zip(List.flatten(a.out), List.flatten(a.truth))
    [found, alarms, missed] = for s <- [{true, 1}, {true, 0}, {false, 1}], do: count(pairs, s)

    by_label =
      for c <- 0..(length(hd(a.out)) - 1),
          do: auc(Enum.map(a.out, &Enum.at(&1, c)), Enum.map(a.truth, &(Enum.at(&1, c) == 1)))

    %{
      precision: found / (found + alarms),
      recall: found / (found + missed),
      f1: 2 * found / (2 * found + alarms + missed),
      right: 1 - (alarms + missed) / length(pairs),
      auc: mean(by_label)
    }
  end

  defp expected("Anomaly", a, _) do
    squares = Enum.zip_with(List.flatten(a.out), List.flatten(a.truth), &((&1 - &2) ** 2))
    %{error: mean(squares)}
  end

  defp count(pairs, {yes, truth}),
    do: Enum.count(pairs, fn {o, t} -> o > 0 == yes and t == truth end)

  defp mean(list), do: Enum.sum(list) / length(list)

  defp errors(a, column),
    do: Enum.zip_with(a.out, a.truth, &(Enum.at(&1, column) - Enum.at(&2, column)))

  # The class of each row: its index, or where the 1 is.
  defp classes(a) do
    for row <- a.truth,
        do: if(length(row) == 1, do: trunc(hd(row)), else: Enum.find_index(row, &(&1 == 1)))
  end

  defp probs(a) do
    for row <- a.out do
      # (1 - p would be 0 in one so sure.)
      row = if length(row) == 1, do: [0 | row], else: row
      for z <- row, do: 1 / (row |> Enum.map(&:math.exp(&1 - z)) |> Enum.sum())
    end
  end

  defp predicted(a), do: for(row <- probs(a), do: Enum.find_index(row, &(&1 == Enum.max(row))))

  defp accuracy(a),
    do: mean(Enum.zip_with(predicted(a), classes(a), &if(&1 == &2, do: 1, else: 0)))

  defp said_of_right(a), do: Enum.zip_with(probs(a), classes(a), &Enum.at/2)

  # The logit of a class against the others.
  defp score([z], 1), do: z

  defp score(row, class) do
    rest = List.delete_at(row, class)
    Enum.at(row, class) - :math.log(rest |> Enum.map(&:math.exp/1) |> Enum.sum())
  end

  # How often one that is comes before one that is not.
  defp auc(scores, yes) do
    {ones, zeros} = scores |> Enum.zip(yes) |> Enum.split_with(&elem(&1, 1))

    wins =
      for {a, _} <- ones,
          {b, _} <- zeros,
          do: if(a > b, do: 1, else: if(a == b, do: 0.5, else: 0))

    mean(wins)
  end

  # The distances from the first point, as shares of the largest.
  defp spread([first | rest]) do
    far = for p <- rest, do: :math.sqrt(Enum.zip_reduce(first, p, 0, &((&1 - &2) ** 2 + &3)))
    Enum.map(far, &(&1 / Enum.max(far)))
  end
end
