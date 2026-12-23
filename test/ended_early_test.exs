defmodule Tycho.Kino.EndedEarlyTest do
  # A training that ends before the end of its first epoch leaves the widgets that draw
  # epochs with nothing to draw: they say so, in place of waiting for that epoch.
  use ExUnit.Case, async: false
  import Kino.Test

  alias Tycho.Kino

  setup :configure_livebook_bridge

  @text "short ended before the end of its first epoch."

  defp classifier, do: Axon.input("x", shape: {nil, 2}) |> Axon.dense(2, activation: :softmax)

  defp data(n) do
    {x, _} = Nx.Random.uniform(Nx.Random.key(7), shape: {n, 2})
    {x, Nx.iota({n}) |> Nx.remainder(2)}
  end

  defp widgets do
    {x, y} = data(40)
    model = classifier()
    regressor = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1)

    [
      {"histograms", fn id -> Kino.Histograms.new(id: id) end},
      {"gradient flow", fn id -> Kino.GradientFlow.new(id: id) end},
      {"confusion", fn id -> Kino.Confusion.new(model, x, y, id: id) end},
      {"decision", fn id -> Kino.Decision.new(model, x, y, id: id) end},
      {"examples", fn id -> Kino.Examples.new(model, x, y, samples: 10, id: id) end},
      {"calibration", fn id -> Kino.Calibration.new(model, x, y, id: id) end},
      {"threshold", fn id -> Kino.Threshold.new(model, x, y, id: id) end},
      {"slices", fn id -> Kino.Slices.new(model, x, y, id: id) end},
      {"regression", fn id -> Kino.Regression.new(regressor, x, Nx.as_type(y, :f32), id: id) end},
      {"forecast", fn id -> Kino.Forecast.new(regressor, x, y, id: id) end},
      {"labels", fn id -> Kino.Labels.new(model, x, Nx.greater(x, 0.4), id: id) end},
      {"anomaly", fn id -> Kino.Anomaly.new(model, x, id: id) end}
    ]
  end

  test "a training that ends before its first epoch is said to, until another starts" do
    for {{name, new}, i} <- Enum.with_index(widgets()) do
      id = :"ended_early_#{i}"
      widget = new.(id)
      assert connect(widget)[:ended] == nil, name

      Tycho.emit(%{}, %{type: :start, run: "short", epochs: 3})
      Tycho.emit(%{}, %{type: :done, run: "short", status: :stopped, epoch: 0})
      assert_broadcast_event(widget, "ended", @text, 2000)
      assert connect(widget).ended == @text, name

      # The next training takes it back.
      Tycho.emit(%{}, %{type: :start, run: "next", epochs: 3})
      Process.sleep(50)
      assert connect(widget).ended == nil, name
      Tycho.stop(id)
    end
  end

  test "one whose epochs came without weights is said to have sent none" do
    for {{name, new}, i} <- Enum.with_index(widgets()) do
      id = :"ended_bare_#{i}"
      widget = new.(id)
      connect(widget)
      Tycho.emit(%{}, %{type: :start, run: "bare", epochs: 1})
      Tycho.emit(%{"loss" => 0.5}, %{type: :epoch, run: "bare", epoch: 0})
      Tycho.emit(%{}, %{type: :done, run: "bare", status: :completed, epoch: 0})
      assert_broadcast_event(widget, "ended", text, 2000)
      assert text =~ ~r/^bare ended, and sent no weights, so there is nothing to draw/, name
      assert text =~ "see params: of Tycho.Axon.attach/2", name
      assert connect(widget).ended == text, name
      Tycho.stop(id)
    end
  end

  test "Examples with no model, after a training that predicts a number" do
    widget = Kino.Examples.new(run: "bare", id: :ended_examples)
    connect(widget)
    Tycho.emit(%{}, %{type: :start, run: "bare", epochs: 1})
    Tycho.emit(%{"loss" => 0.5}, %{type: :epoch, run: "bare", epoch: 0})
    Tycho.emit(%{}, %{type: :done, run: "bare", status: :completed, epoch: 0})
    assert_broadcast_event(widget, "ended", text, 2000)

    assert text ==
             "bare ended, and sent no examples, nor the predictions of a classifier: " <>
               "there is nothing to draw of its epochs."

    Tycho.stop(:ended_examples)
  end

  test "one that ended after an epoch is not said to" do
    {x, y} = data(40)
    widget = Kino.Confusion.new(classifier(), x, y, id: :ended_late)
    connect(widget)

    params = %{
      "dense_0" => %{
        "kernel" => Nx.tensor([[1.0, -1.0], [0.0, 0.0]]),
        "bias" => Nx.tensor([0.0, 0.0])
      }
    }

    Tycho.emit(%{}, %{type: :start, run: "short", epochs: 3})
    Tycho.emit(%{}, %{type: :epoch, run: "short", epoch: 0, params: params})
    assert_broadcast_event(widget, "snapshot", %{epoch: 0}, 2000)
    Tycho.emit(%{}, %{type: :done, run: "short", status: :stopped, epoch: 1})
    Process.sleep(100)
    assert connect(widget).ended == nil
    Tycho.stop(:ended_late)
  end
end
