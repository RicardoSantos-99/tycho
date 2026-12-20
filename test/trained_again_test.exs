Code.require_file("support/broken_training.exs", __DIR__)

defmodule Tycho.TrainedAgainTest do
  # A cell evaluated again trains again, under the same name: what the widgets show is the
  # new training, as if there had been no other.
  use ExUnit.Case, async: false

  import Kino.Test

  alias Tycho.BrokenTraining
  alias Tycho.Kino.{Compare, Curves}

  setup :configure_livebook_bridge

  defp start(run, epochs, more \\ %{}),
    do: Tycho.emit(%{}, Map.merge(%{type: :start, run: run, epochs: epochs}, more))

  defp steps(run, e, loss, more \\ %{}) do
    for s <- 1..2 do
      meta = Map.merge(%{type: :step, run: run, step: 2 * e + s, epoch: e}, more)
      Tycho.emit(%{"loss" => loss}, meta)
    end
  end

  defp scaled(%Nx.Tensor{} = t, by), do: Nx.multiply(t, by)
  defp scaled(params, by), do: Map.new(params, fn {k, v} -> {k, scaled(v, by)} end)

  # Widgets and their relays, idle: an epoch is not skipped for being too early.
  defp settle(widgets) do
    for _ <- 1..3 do
      Process.sleep(30)
      for %{pid: pid} <- widgets, do: :sys.get_state(pid, 60_000)
    end
  end

  # The keys of the epochs count on (a late answer for an old one is told apart).
  defp shown(%Nx.Tensor{} = t), do: Nx.to_flat_list(t)
  defp shown(%_{} = s), do: inspect(s)

  defp shown(%{} = map),
    do: for({k, v} <- map, k not in [:key, :started_at, :t, :at], into: %{}, do: {k, shown(v)})

  defp shown(list) when is_list(list), do: Enum.map(list, &shown/1)
  defp shown(tuple) when is_tuple(tuple), do: tuple |> Tuple.to_list() |> shown()
  defp shown(other), do: other

  # What a page that opens now gets: a chart has its notes in a frame under it.
  defp page(%Kino.Layout{items: items}), do: Enum.map(items, &page/1)
  defp page(%Kino.Frame{} = frame), do: Kino.Frame.get_items(frame)
  defp page(widget), do: connect(widget, nil, 30_000)

  # Some work in a process of their own.
  defp same?(widget, new, tries \\ 40) do
    [a, b] = for w <- [widget, new], do: w |> page() |> shown()

    cond do
      a == b ->
        true

      tries == 0 ->
        false

      true ->
        Process.sleep(100)
        same?(widget, new, tries - 1)
    end
  end

  test "every widget that follows a training starts over" do
    models = BrokenTraining.models()
    # Progress and Performance have clocks (and tests of their own); the charts are below.
    skip = [:curves, :compare, :progress, :performance]

    for {m, kinds} <- models |> BrokenTraining.widgets() |> Enum.group_by(&elem(&1, 1)) do
      kinds = for {kind, _, new} <- kinds, kind not in skip, do: {kind, new}
      first = for {kind, new} <- kinds, do: {kind, new.(id: {:first, kind}, run: "again")}

      train = fn widgets, seed, epochs ->
        params = BrokenTraining.params(models[m], seed)
        start("again", epochs, %{params: params})

        for e <- 0..(epochs - 1) do
          steps("again", e, seed / (e + 1))
          p = scaled(params, 1 + 0.1 * e)
          numbers = %{"loss" => seed / (e + 1), "validation_loss" => seed / (e + 2)}
          meta = %{type: :epoch, run: "again", epoch: e, params: p, gradients: p}
          Tycho.emit(numbers, meta)
          settle(Keyword.values(widgets))
        end

        Tycho.emit(%{}, %{type: :done, run: "again", epoch: epochs - 1})
      end

      train.(first, 3, 4)
      second = for {kind, new} <- kinds, do: {kind, new.(id: {:second, kind}, run: "again")}
      train.(first ++ second, 7, 2)

      for {kind, widget} <- first do
        new = second[kind]
        Tycho.stop({:first, kind})
        Tycho.stop({:second, kind})
        assert same?(widget, new), "#{kind} keeps the old training"
      end
    end
  end

  # A chart of Compare is drawn again in its frame when a run comes or goes.
  defp points(chart, dataset \\ nil)

  defp points(%Kino.Frame{} = frame, dataset),
    do: frame |> Kino.Frame.get_items() |> hd() |> points(dataset)

  defp points(chart, dataset) do
    data = connect(chart)
    datasets = for d <- data.datasets, do: if(is_tuple(d), do: Tuple.to_list(d), else: d)
    Enum.find_value(datasets, [], fn [name, rows] -> name == dataset && rows end)
  end

  test "Compare: the run that starts again, and not the others" do
    %Kino.Layout{items: [loss, _table]} = Compare.new(id: :again, metrics: ["loss"], window: 50)

    for {run, lr, level} <- [{"a", 0.1, 1.0}, {"b", 0.2, 2.0}] do
      start(run, 1)
      steps(run, 0, level, %{hyperparams: %{lr: lr}})
      meta = %{type: :epoch, run: run, epoch: 0, hyperparams: %{lr: lr}}
      Tycho.emit(%{"validation_loss" => level}, meta)
    end

    start("a", 1)
    Process.sleep(50)
    assert loss |> points() |> Enum.map(& &1.run) |> Enum.uniq() == ["b"]
    steps("a", 0, 5.0, %{hyperparams: %{lr: 0.3}})
    Process.sleep(50)
    raw = for p <- points(loss), do: {p.run, p.step, p.raw, p.hyper}

    assert Enum.sort(raw) == [
             {"a", 1, 5.0, "lr: 0.3"},
             {"a", 2, 5.0, "lr: 0.3"},
             {"b", 1, 2.0, "lr: 0.2"},
             {"b", 2, 2.0, "lr: 0.2"},
             {"b", 2, 2.0, "lr: 0.2"}
           ]

    # One that goes on from an epoch keeps its curve.
    start("a", 3, %{epoch: 1})
    steps("a", 1, 4.0)
    Process.sleep(50)
    assert for(%{run: "a"} = p <- points(loss), do: p.step) == [1, 2, 3, 4]
    Tycho.stop(:again)
  end

  test "Curves" do
    %Kino.Layout{items: [by_step, _frame, _notes]} = Curves.new(id: :again, run: "a")
    start("a", 3)
    for e <- 0..2, do: steps("a", e, 1.0)
    start("a", 1)
    steps("a", 0, 5.0)
    Process.sleep(50)
    assert for(p <- points(by_step), do: {p.step, p.value}) == [{1, 5.0}, {2, 5.0}]
    Tycho.stop(:again)
  end
end
