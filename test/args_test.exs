Code.require_file("support/broken_training.exs", __DIR__)

defmodule Tycho.ArgsTest do
  use ExUnit.Case, async: false

  import Kino.Test

  alias Tycho.Args

  setup :configure_livebook_bridge

  test "unknown options are refused, with the closest known one" do
    assert Args.options!([every: 5], [:every, :run], "f/1") == [every: 5]
    # Given twice, the first one counts, as in any keyword list.
    assert Args.options!([every: 5, every: 6], [:every], "f/1")[:every] == 5

    error = assert_raise ArgumentError, fn -> Args.options!([evry: 5], [:every, :run], "f/1") end
    assert error.message =~ "f/1: unknown option :evry (did you mean :every?)"
    assert error.message =~ "Known options: :every, :run"

    assert_raise ArgumentError, ~r/unknown options :a, :b\./, fn ->
      Args.options!([a: 1, b: 2], [:every], "f/1")
    end

    assert_raise ArgumentError, ~r/must be a keyword list/, fn -> Args.options!(5, [], "f/1") end
  end

  test "each widget, and each function, refuses an option that it does not know" do
    models = Tycho.BrokenTraining.models()

    taken =
      for {kind, _model, new} <- Tycho.BrokenTraining.widgets(models),
          not refuses?(fn -> new.(id: {:options, kind}, run: "options", rnu: 1) end),
          do: kind

    assert taken == []

    x = Nx.iota({4, 4}, type: :f32)

    for {name, call} <- [
          # Every run would be heard, and not the one named.
          {"Tycho.listen/3", fn -> Tycho.listen(:options, fn _, _ -> :ok end, rnu: "a") end},
          {"Tycho.Selection.link/2", fn -> Tycho.Selection.link(x, rnu: false) end},
          {"Tycho.Attention.normalize/2", fn -> Tycho.Attention.normalize(x, rnu: 1) end},
          {"Tycho.Attribution.explainer/2",
           fn -> Tycho.Attribution.explainer(models.dense, rnu: 1) end},
          {"Tycho.Attribution",
           fn -> Tycho.Attribution.explainer(models.dense).(%{}, x[0..0], rnu: 1) end}
        ],
        do: assert_raise(ArgumentError, ~r/^#{Regex.escape(name)}: unknown option :rnu/, call)
  end

  defp refuses?(call) do
    call.()
    false
  rescue
    e in ArgumentError -> e.message =~ "unknown option :rnu"
  end

  test "a name in the middle of a sentence is quoted when it is only punctuation" do
    assert Enum.map(["dog", "é", 3, :cat], &Args.shown/1) == ["dog", "é", "3", "cat"]
    assert Enum.map([",", ". .", "'", ""], &Args.shown/1) == ["“,”", "“. .”", "“'”", "“”"]
  end

  test "an option renamed before 0.1 says its new name" do
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1, activation: :sigmoid)
    x = Nx.iota({4, 2}, type: :f32)
    y = Nx.tensor([0, 1, 0, 1])

    for {old, new, widget} <- [
          {:inputs, :features, fn o -> Tycho.Kino.Decision.new(model, x, y, o) end},
          {:outputs, :classes, fn o -> Tycho.Kino.Confusion.new(model, x, y, o) end},
          {:max_samples, :samples, fn o -> Tycho.Kino.Confusion.new(model, x, y, o) end},
          {:samples, :inputs, fn o -> Tycho.Kino.Health.new([model: model] ++ o) end},
          {:sample, :samples, fn o -> Tycho.Data.check(x, y, o) end}
        ] do
      error = assert_raise ArgumentError, fn -> widget.([{old, 1}]) end
      assert error.message =~ "#{inspect(old)} (it is #{inspect(new)} now)"
    end
  end

  test "tensors from lists, and rows that must match" do
    assert Args.tensor!([[1, 2], [3, 4]], "x") |> Nx.shape() == {2, 2}
    assert_raise ArgumentError, ~r/x must be a tensor/, fn -> Args.tensor!(%{}, "x") end
    assert_raise ArgumentError, ~r/list of numbers/, fn -> Args.tensor!([[1], [2, 3]], "x") end

    assert :ok = Args.same_rows!(Nx.iota({3, 2}), nil)

    assert_raise ArgumentError, ~r/x has 3 rows but y has 2/, fn ->
      Args.same_rows!(Nx.iota({3, 2}), Nx.iota({2}))
    end
  end

  test "evenly spaced rows keep both ends" do
    assert Args.evenly(5, 10) == [0, 1, 2, 3, 4]
    assert Args.evenly(10, 4) == [0, 3, 6, 9]
    assert Args.evenly(10, 1) == [0]

    {[x, nil], idx} = Args.sample([Nx.iota({10, 2}), nil], 3)
    assert idx == [0, 5, 9] and Nx.to_list(x[[.., 0]]) == [0, 10, 18]
  end

  test "Confusion samples rows across sorted data, so every class is there" do
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(3, activation: :softmax)
    x = Nx.iota({300, 2}, type: :f32)
    # Sorted by class: the first 100 rows are class 0.
    y = Nx.iota({300}) |> Nx.divide(100) |> Nx.floor() |> Nx.as_type(:s64)

    widget = Tycho.Kino.Confusion.new(model, x, y, samples: 30, id: :args_confusion)
    %{opts: %{labels: labels, indices: indices}} = connect(widget)
    assert Enum.uniq(labels) == [0, 1, 2]
    assert length(indices) == 30 and List.last(indices) == 299
  end

  test "features/2: the names of the columns of a series" do
    x = Nx.iota({4, 3, 2})

    assert Tycho.Args.features(["a", "b"], x) |> Enum.take(3) == [
             "a (step 1)",
             "b (step 1)",
             "a (step 2)"
           ]

    given = for(i <- 1..6, do: "c#{i}")
    assert Tycho.Args.features(given, x) == given
    assert Tycho.Args.features(["a", "b"], Nx.iota({4, 2})) == ["a", "b"]
    assert Tycho.Args.features(nil, x) == nil
  end

  test "several inputs: what to do" do
    assert_raise ArgumentError, ~r/one tensor, got a map of 2 \("movie", "user"\)/, fn ->
      Tycho.Args.tensor!(%{"user" => Nx.tensor([1]), "movie" => Nx.tensor([1])}, "x")
    end
  end
end
