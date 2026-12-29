defmodule Tycho.HealthTest do
  use ExUnit.Case, async: true
  alias Tycho.Health

  defp steps(state, values, from \\ 1) do
    values
    |> Enum.with_index(from)
    |> Enum.reduce(state, fn {v, i}, s ->
      Health.observe(s, %{"loss" => v}, %{type: :step, step: i, epoch: 0})
    end)
  end

  defp epochs(state, rows) do
    Enum.reduce(rows, state, fn {e, m}, s -> Health.observe(s, m, %{type: :epoch, epoch: e}) end)
  end

  defp ids(state), do: state |> Health.alerts() |> Enum.filter(& &1.active) |> Enum.map(& &1.id)

  test "the weights of some epochs may not come: the change is told by epoch" do
    k = fn v -> %{"dense_0" => %{"kernel" => Nx.tensor([[v]])}} end

    see = fn s, epoch, params ->
      Health.observe(s, %{}, %{type: :epoch, epoch: epoch, params: params})
    end

    first = see.(Health.new(), 0, k.(1.0))

    # 1 to 4 in one epoch is 75% of what it is; in three, 25% each.
    assert "big_updates" in ids(see.(first, 1, k.(4.0)))
    away = first |> see.(1, nil) |> see.(2, nil) |> see.(3, k.(4.0))
    refute "big_updates" in ids(away)
  end

  test "an epoch without the weights does not clear what is said of them" do
    norm = %{
      "norm_0" => %{
        "mean" => Nx.tensor([0.0, 0.0]),
        "var" => Nx.tensor([1.0, 1.0]),
        "gamma" => Nx.tensor([1.3, 0.8]),
        "beta" => Nx.tensor([0.1, 0.2])
      }
    }

    s = Health.observe(Health.new(), %{}, %{type: :epoch, epoch: 0, params: norm})
    assert "stuck_averages" in ids(s)
    s = Health.observe(s, %{}, %{type: :epoch, epoch: 1, params: nil})
    assert "stuck_averages" in ids(s)
  end

  describe "a training that goes on from where another stopped" do
    defp epochs(h, rows, from) do
      for {{t, v}, i} <- Enum.with_index(rows), reduce: h do
        h ->
          m = %{"loss" => t, "validation_loss" => v}
          Tycho.Health.observe(h, m, %{type: :epoch, epoch: from + i})
      end
    end

    defp active(h), do: for(a <- Tycho.Health.alerts(h), a.active, do: a)

    test "is measured against its real start" do
      flat = for i <- 1..8, do: {0.27 - i / 1.0e4, 0.3}

      h =
        Tycho.Health.new()
        |> Tycho.Health.observe(%{"loss" => 2.9}, %{
          type: :step,
          epoch: 0,
          step: 1,
          first_loss: 2.9
        })
        |> epochs([{1.0, 1.0}, {0.4, 0.5}, {0.28, 0.3}], 0)
        |> Tycho.Health.goes_on(%{type: :start, epoch: 3})
        |> epochs(flat, 3)

      refute Enum.any?(active(h), &(&1.title =~ "started"))
      assert [%{id: "plateau", level: "info"}] = active(h)

      # Nothing seen of what came before: nothing is said of the start.
      h = Tycho.Health.new() |> Tycho.Health.goes_on(%{type: :start, epoch: 3})

      h =
        h
        |> Tycho.Health.observe(%{"loss" => 0.25}, %{
          type: :step,
          epoch: 3,
          step: 9,
          first_loss: 0.2
        })
        |> epochs(flat, 3)

      assert [%{id: "plateau", level: "info"}] = active(h)
    end

    test "keeps the best epoch, and says when it does not know of those before" do
      rows = [{1.0, 1.0}, {0.8, 0.7}, {0.6, 0.8}, {0.5, 0.9}, {0.4, 0.95}, {0.3, 1.0}]
      more = [{0.25, 1.05}, {0.2, 1.1}, {0.15, 1.15}, {0.1, 1.2}, {0.08, 1.3}]

      # Without a break, though it starts again: it is still overfitting.
      h = Tycho.Health.new() |> epochs(rows, 0)
      assert [%{id: "overfitting", since: since}] = active(h)
      h = Tycho.Health.goes_on(h, %{epoch: 6}) |> epochs(more, 6)
      assert [%{id: "overfitting", since: ^since, detail: detail}] = active(h)
      assert detail =~ "best at epoch 2 (0.7000)"

      # From an earlier epoch, those after it are gone.
      h = Tycho.Health.new() |> epochs(rows, 0) |> Tycho.Health.goes_on(%{epoch: 2})
      assert active(h) == []
      assert Enum.map(h.epochs, &elem(&1, 0)) == [0, 1]

      h = Tycho.Health.new() |> Tycho.Health.goes_on(%{epoch: 6}) |> epochs(more, 6)
      assert [%{id: "overfitting", detail: detail}] = active(h)
      assert detail =~ "best at epoch 7 (1.0500; nothing is known here of those before epoch 7)"
    end

    test "overfitting is not over because the training loss can no longer be read" do
      rows = [{1.0, 1.0}, {0.8, 0.7}, {0.6, 0.8}, {0.5, 0.9}, {0.4, 0.95}, {0.3, 1.0}]
      h = epochs(Tycho.Health.new(), rows, 0)
      unread = %{type: :epoch, epoch: 6, unread: %{"loss" => %{under: 1.0e-5}}}
      later = &Tycho.Health.observe(h, %{"validation_loss" => &1}, unread)
      assert "overfitting" in Enum.map(active(later.(1.1)), & &1.id)
      refute "overfitting" in Enum.map(active(later.(0.7)), & &1.id)
    end

    test "a handful of validation rows is not told as overfitting" do
      rows = [{1.0, 1.0}, {0.8, 0.7}, {0.6, 0.8}, {0.5, 0.9}, {0.4, 0.95}, {0.3, 1.0}]

      h =
        for {{t, v}, e} <- Enum.with_index(rows), reduce: Tycho.Health.new() do
          h ->
            m = %{"loss" => t, "validation_loss" => v}
            Tycho.Health.observe(h, m, %{type: :epoch, epoch: e, validation_parts: []})
        end

      assert [%{id: "validation_up", level: "info", detail: detail}] = active(h)
      assert detail =~ "The validation rows are too few to tell"
    end

    test "a training loss that went up on the way did not keep falling" do
      says = fn rows ->
        Tycho.Health.new() |> epochs(rows, 0) |> active() |> Enum.find(&(&1.id == "overfitting"))
      end

      rows = [{1.0, 1.0}, {0.8, 0.7}, {0.6, 0.8}, {0.5, 0.9}, {0.4, 0.95}, {0.3, 1.0}]
      assert says.(rows).detail =~ "while the training loss kept falling (0.8"

      rows = List.replace_at(rows, 4, {0.7, 0.95})
      assert says.(rows).detail =~ "while the training loss is lower than it was then (0.8"
    end

    test "the diagnosis too, of the same run only" do
      start = &%{type: :start, run: &1, epoch: &2}
      rows = [{1.0, 1.0}, {0.8, 0.7}, {0.6, 0.8}, {0.5, 0.9}, {0.4, 0.95}, {0.3, 1.0}]

      d =
        for {{t, v}, i} <- Enum.with_index(rows),
            reduce: Tycho.Diagnosis.observe(Tycho.Diagnosis.new(), %{}, start.("a", nil)) do
          d ->
            m = %{"loss" => t, "validation_loss" => v}
            Tycho.Diagnosis.observe(d, m, %{type: :epoch, epoch: i, run: "a"})
        end

      ids = fn d -> for f <- Tycho.Diagnosis.findings(d), f.active, do: f.id end
      assert ids.(d) == ["overfitting"]
      assert d |> Tycho.Diagnosis.observe(%{}, start.("a", 6)) |> ids.() == ["overfitting"]
      assert d |> Tycho.Diagnosis.observe(%{}, start.("b", 6)) |> ids.() == []
      assert d |> Tycho.Diagnosis.observe(%{}, start.("a", nil)) |> ids.() == []
    end
  end

  test "what nothing sent lets it see is told" do
    h = Tycho.Health.new()
    assert Tycho.Health.not_looked(h) == []
    h = Tycho.Health.observe(h, %{"loss" => 0.5}, %{type: :epoch, epoch: 0})

    assert [
             "overfitting (no validation loss came)",
             "gradients that explode or vanish (no gradients came)",
             "dead neurons" <> _
           ] = Tycho.Health.not_looked(h)

    h =
      Tycho.Health.observe(h, %{"loss" => 0.4, "validation_loss" => 0.5}, %{
        type: :epoch,
        epoch: 1
      })

    refute Enum.any?(Tycho.Health.not_looked(h), &(&1 =~ "overfitting"))
  end

  test "a healthy decreasing loss raises nothing" do
    s = Health.new() |> steps(for i <- 1..100, do: 1.0 / i + 0.01 * :math.sin(i))
    assert ids(s) == []
  end

  test "NaN is critical and says where it started" do
    s =
      Health.new()
      |> steps([0.7, 0.6])
      |> Health.observe(%{"loss" => :nan}, %{type: :step, step: 3})

    assert [%{id: "nan", level: "critical", since: "step 3"}] = Health.alerts(s)

    # An epoch later, it is still where it started.
    s = Health.observe(s, %{"loss" => :nan}, %{type: :epoch, epoch: 0})
    assert [%{id: "nan", since: "step 3", last: "step 3", count: 1}] = Health.alerts(s)
  end

  test "NaN in a training that only reports epochs" do
    s = Health.new() |> epochs([{0, %{"loss" => 0.7}}, {1, %{"loss" => :infinity}}])
    assert [%{id: "nan", level: "critical", since: "epoch 2", title: title}] = Health.alerts(s)
    assert title == "loss became NaN or infinite"
    # Out of nowhere, it is the data that is looked at first; after a climb, the rate.
    assert hd(Health.alerts(s)).hint =~ "Check the data"
    sudden = Health.new() |> steps([0.7, 0.6, 0.5, :nan])
    assert [%{detail: "It was 0.5000 just before. " <> _, hint: hint}] = Health.alerts(sudden)
    assert hint =~ "look at the data first"
    climbed = Health.new() |> steps([0.7, 0.9, 2.5, :infinity])
    assert [%{detail: "It had climbed to 2.5000" <> _, hint: hint}] = Health.alerts(climbed)
    assert hint =~ "Lower the learning rate"
  end

  test "a metric that is NaN is not the end of the training" do
    # A precision of 0/0 in the first epochs, and the loss goes down.
    s =
      Health.new()
      |> Health.observe(%{"loss" => 0.7, "precision" => :nan}, %{type: :step, step: 1})

    assert [%{id: "nan_metric", level: "info", title: "precision is NaN or infinite"}] =
             Health.alerts(s)

    s = Health.observe(s, %{"loss" => 0.6, "precision" => 0.5}, %{type: :step, step: 2})
    assert ids(s) == []

    # The validation loss is worth a look, and stays said until it comes again as a number.
    s = Health.new() |> epochs([{0, %{"loss" => 1.0, "validation_loss" => :nan}}])
    assert [%{id: "nan_metric", level: "warning", active: true}] = Health.alerts(s)
    assert ids(steps(s, [0.9, 0.8])) == ["nan_metric"]
    assert ids(epochs(s, [{1, %{"loss" => 0.9, "validation_loss" => 0.95}}])) == []

    # With a loss that is NaN, the rest is too, and it is said once.
    s = Health.new() |> epochs([{0, %{"loss" => :nan, "validation_loss" => :nan}}])
    assert ids(s) == ["nan"]
    # The two losses of a GAN have other names.
    s = Health.new() |> Health.observe(%{"d_loss" => :nan}, %{type: :step, step: 1})
    assert ids(s) == ["nan"]
  end

  test "a metric is not said to be NaN beside a loss that is a number, once the loss is not" do
    s = Health.new() |> epochs([{0, %{"loss" => 1.0, "validation_loss" => :infinity}}])

    assert [%{id: "nan_metric", detail: "The training loss is still a number."}] =
             Health.alerts(s)

    s = epochs(s, [{1, %{"loss" => :infinity, "validation_loss" => :infinity}}])
    assert [%{id: "nan"}] = Health.alerts(s)
    # The loss comes back, and the metric does not.
    s = epochs(s, [{2, %{"loss" => 0.9, "validation_loss" => :infinity}}])
    assert ids(s) == ["nan_metric"]
  end

  test "a loss that stays NaN over weights that are numbers" do
    k = &%{"d" => %{"kernel" => Nx.tensor([[&1, 1.0]]), "bias" => Nx.tensor([&2])}}

    epoch = fn s, e, params ->
      Health.observe(s, %{"loss" => :nan}, %{type: :epoch, epoch: e, params: params})
    end

    nan = &Enum.find(Health.alerts(&1), fn a -> a.id == "nan" end).detail

    # The bad update was left out, and the mean of the loss is NaN for good.
    s = Health.new() |> steps([0.7, 0.6, :nan])
    assert nan.(s) =~ "a training does not recover from that"
    s = epoch.(s, 0, k.(0.5, 0.1))

    assert nan.(s) =~
             ~r/^It was 0\.6000 just before\. The weights are still numbers at epoch 1, so/

    refute nan.(s) =~ "does not recover"
    # The steps in between know nothing newer.
    assert nan.(steps(s, [:nan], 4)) =~ "still numbers at epoch 1"
    assert nan.(epoch.(s, 1, k.(0.4, 0.1))) =~ "still numbers at epoch 2"

    # One bias is enough.
    s = epoch.(s, 2, k.(0.4, :nan))
    assert nan.(s) =~ "a training does not recover from that"

    # A loss that came back and broke again: of the weights since then nothing is known.
    s = Health.new() |> steps([0.7, :nan]) |> epoch.(0, k.(0.5, 0.1)) |> steps([0.6, :nan], 4)
    assert nan.(s) =~ "a training does not recover from that"
  end

  test "one batch whose loss is infinite, and the training goes on" do
    s = Health.new() |> steps([0.7, :infinity])
    assert ids(s) == ["nan"]
    assert ids(steps(s, [0.6, 0.5], 3)) == []
  end

  test "three high readings are a divergence, also when the last is enormous" do
    s = Health.new()
    s = Health.observe(s, %{"loss" => 0.5}, %{type: :step, epoch: 0, step: 1, first_loss: 0.5})
    s = steps(s, [0.8, 1.6, 5.1, 8.5, 5.3, 17.6, 36.4], 2)
    assert ids(s) == []
    assert "diverging" in ids(steps(s, [73.2], 9))
  end

  test "divergence, then recovery leaves the alert inactive" do
    s = Health.new() |> steps([1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 8.0])
    # One high batch is not a divergence.
    assert ids(s) == []
    s = steps(s, [9.0, 12.0], 8)
    assert "diverging" in ids(s)
    s = steps(s, [0.9], 10)
    refute "diverging" in ids(s)
    assert [%{id: "diverging", active: false, since: "step 9 (epoch 1)"}] = Health.alerts(s)
    # It stays said for as long as the loss stays up there.
    up = Health.new() |> steps(List.duplicate(1.0, 5) ++ List.duplicate(8.0, 100))
    assert "diverging" in ids(up)
  end

  test "a learning rate that blows the loss up before the first reading" do
    run = fn losses, meta ->
      losses
      |> Enum.with_index(1)
      |> Enum.reduce(Health.new(), fn {v, i}, s ->
        Health.observe(s, %{"loss" => v}, Map.merge(%{type: :step, step: 10 * i}, meta))
      end)
    end

    # The mean of the first ten steps is already enormous: nothing to compare it with.
    assert ids(run.([8.0e3, 90.0, 20.0, 8.0, 6.0], %{})) == []
    s = run.([8.0e3, 90.0, 20.0, 8.0, 6.0], %{first_loss: 5.1})

    assert [%{id: "diverging", since: "step 10", active: false, detail: detail}] =
             Health.alerts(s)

    assert detail ==
             "It was 8.00e+03 at step 10, more than 100× the 5.1000 it started at, and is 90.0000 now."

    # One batch with a wrong number in it, and the network came out of it.
    assert Health.alerts(run.([1.1, 900.0, 0.9, 0.8, 0.7], %{first_loss: 1.2})) == []
    assert [%{since: "step 20"}] = Health.alerts(run.([1.1, 900.0, 2.0], %{first_loss: 1.2}))
    assert "diverging" in ids(run.([1.0e14, 1.0e14], %{first_loss: 5.1}))

    # An easy first batch, where a few rows hold most of the loss: 23,000 is one of them, and
    # after it the loss is where it was.
    amounts = [900.0, 1500.0, 1200.0, 2100.0, 1400.0, 1700.0, 1300.0]
    assert Health.alerts(run.(amounts ++ [2.3e4, 1600.0, 1100.0], %{first_loss: 86.0})) == []
    assert "diverging" in ids(run.(amounts ++ [2.3e4, 4.1e4], %{first_loss: 86.0}))

    # What is left of the network says what did it, and not "try ReLU".
    grads = %{
      "dense_0" => %{"kernel" => Nx.tensor([[0.0]])},
      "dense_1" => %{"kernel" => Nx.tensor([[0.5]])}
    }

    s =
      Enum.reduce(0..6, s, fn e, s ->
        meta = %{type: :epoch, epoch: e, gradients: grads}
        Health.observe(s, %{"loss" => 5.2}, meta)
      end)

    hints = for a <- Health.alerts(s), a.active, into: %{}, do: {a.id, {a.level, a.hint}}
    assert {"warning", "The loss had blown up at step 10, probably " <> _} = hints["vanishing"]
    assert {"warning", "It had blown up at step 10, probably " <> _} = hints["plateau"]
  end

  test "a loss that fell and jumps back, as with the rows sorted by class" do
    s = Health.observe(Health.new(), %{}, %{type: :start, epochs: 8})

    # Of each class it learns all there is, and starts the next one from above.
    epoch = [0.4, 0.05, 0.01, 0.01, 0.01, 6.0, 1.0, 0.2, 5.0, 3.0, 2.0]

    s =
      Enum.reduce(0..7, s, fn e, s ->
        s =
          for {l, i} <- Enum.with_index(epoch, 1), reduce: s do
            s ->
              meta = %{type: :step, step: e * 110 + i * 10, epoch: e, first_loss: 1.1}
              Health.observe(s, %{"loss" => l}, meta)
          end

        dead = %{"dense_0" => %{"kernel" => Nx.tensor([[0.0]])}}
        Health.observe(s, %{"loss" => 1.6}, %{type: :epoch, epoch: e, gradients: dead})
      end)

    alerts = for a <- Health.alerts(s), a.active, into: %{}, do: {a.id, a}

    # A lower learning rate does not cure it, and the network still learns: neither is said
    # before the rows were seen to be shuffled.
    for id <- ["diverging", "plateau", "vanishing"] do
      assert "The loss had gone well below where it started, and jumped back. See first that " <>
               "the rows are shuffled" <> _ = alerts[id].hint
    end

    refute Enum.any?(alerts, fn {_, a} -> a.detail <> a.hint =~ "no longer learn" end)
    assert alerts["vanishing"].detail =~ "on the rows it is measured on"
  end

  test "losses that go below zero" do
    :rand.seed(:exsss, {1, 2, 3})
    curve = fn from, to -> &(to + (from - to) * :math.exp(-&1 / 80)) end

    run = fn smooth ->
      f = &(smooth.(&1) + 0.08 * :rand.normal())

      Enum.reduce(0..11, Health.new(), fn e, s ->
        s = steps(s, for(i <- 0..49, do: f.(50 * e + i)), 50 * e)
        at = 50 * (e + 1)

        epochs(s, [{e, %{"loss" => f.(at), "validation_loss" => smooth.(at)}}])
      end)
    end

    # The log-likelihood of a density, and minus a similarity.
    for {from, to} <- [{1.4, -2.5}, {-0.5, -3.0}, {0.0, -0.95}], s = run.(curve.(from, to)) do
      assert Enum.reject(Health.alerts(s), &(&1.id == "plateau")) == []
    end

    # Up there, it is diverging all the same.
    s = Health.new() |> steps([-0.5, -0.6, -0.7, -0.9, -1.0, -1.1, 5.0, 9.0, 14.0])
    assert [%{id: "diverging", detail: detail}] = Health.alerts(s)
    assert detail =~ "it started at -0.7000 and has been as low as -1.1000"

    worse = for {e, v} <- Enum.with_index([0.5, -1.0, -2.0, -1.6, -1.2, -0.9]), do: {v, e}

    s =
      Health.new()
      |> epochs(for {e, v} <- worse, do: {e, %{"loss" => 0.5 - e, "validation_loss" => v}})

    assert [%{id: "overfitting", detail: detail}] = Health.alerts(s)
    assert detail =~ "best at epoch 3 (-2.0000) and is -0.9000 now, while"
  end

  test "repeated spikes and a noisy flat loss" do
    calm = List.duplicate([0.50, 0.52, 0.49, 0.51], 8) |> List.flatten()
    s = Health.new() |> steps(calm ++ [3.0] ++ calm ++ [3.0] ++ calm ++ [3.0])
    assert "spikes" in ids(s)
    # Three in a long training are not "again and again", and they are forgotten.
    long = List.duplicate(calm, 10) |> List.flatten()
    rare = long ++ [3.0] ++ long ++ [3.0] ++ long ++ [3.0] ++ calm
    assert Health.alerts(Health.new() |> steps(rare)) == []
    refute "spikes" in ids(steps(s, long ++ long, 100))
    # A loss that jumps and stays is at another level.
    moved = Health.new() |> steps(calm ++ List.duplicate(1.4, 60))
    refute "spikes" in ids(moved)

    noisy = for i <- 1..80, do: if(rem(i, 2) == 0, do: 0.3, else: 1.0)
    assert "noisy" in ids(Health.new() |> steps(noisy))

    # Learned: with almost nothing left of the loss, what is left always bounces.
    learned = for i <- 1..80, do: 0.01 * if(rem(i, 2) == 0, do: 0.3, else: 1.0)
    assert ids(Health.new() |> steps(List.duplicate(0.7, 10) ++ learned)) == []
    low = for e <- 0..9, do: {e, %{"loss" => if(e < 3, do: 0.7, else: 0.008 + rem(e, 2) * 0.015)}}
    assert ids(Health.new() |> epochs(low)) == []
  end

  test "weights that multiply while the loss falls are learning" do
    k = fn v -> %{"embedding_0" => %{"kernel" => Nx.tensor([[v, v], [v, v]])}} end

    run = fn losses ->
      losses
      |> Enum.with_index()
      |> Enum.reduce(Health.new(), fn {loss, e}, s ->
        Health.observe(s, %{"loss" => loss}, %{type: :epoch, epoch: e, params: k.(0.1 * 3 ** e)})
      end)
      |> ids()
    end

    refute "big_updates" in run.([0.7, 0.5, 0.4])
    assert "big_updates" in run.([0.7, 0.7, 0.71])
  end

  test "plateau and overfitting by epoch" do
    flat = for e <- 0..7, do: {e, %{"loss" => 0.4}}
    assert [%{id: "plateau", level: "info"}] = Health.alerts(Health.new() |> epochs(flat))
    # Where it started, it has learned nothing.
    s = Health.new() |> steps([0.41, 0.4, 0.4]) |> epochs(flat)
    assert [%{id: "plateau", level: "warning", title: title}] = Health.alerts(s)
    assert title == "The training loss is still where it started"

    rows =
      for {e, t, v} <- [
            {0, 0.6, 0.6},
            {1, 0.5, 0.5},
            {2, 0.45, 0.55},
            {3, 0.4, 0.6},
            {4, 0.35, 0.7}
          ],
          do: {e, %{"loss" => t, "validation_loss" => v}}

    s = Health.new() |> epochs(rows)
    assert [%{id: "overfitting", since: "epoch 5", detail: detail}] = Health.alerts(s)
    assert detail =~ "best at epoch 2"
    assert hd(Health.alerts(s)).hint =~ "look at the validation accuracy first"

    # The loss climbs with the answers still improving: stopping would throw them away.
    with_accuracy = fn values ->
      for({{e, m}, a} <- Enum.zip(rows, values), do: {e, Map.put(m, "validation_accuracy", a)})
      |> then(&epochs(Health.new(), &1))
      |> Health.alerts()
      |> hd()
    end

    better = with_accuracy.([0.6, 0.7, 0.74, 0.77, 0.78])
    assert better.detail =~ "was 70.0% at epoch 2 and is 78.0% now"
    assert better.hint =~ "do not stop there"
    assert with_accuracy.([0.6, 0.7, 0.7, 0.69, 0.68]).hint =~ "Stop earlier"
  end

  test "a validation far worse from the first epoch is something else than overfitting" do
    run = fn rows, meta ->
      rows
      |> Enum.with_index(meta[:from] || 0)
      |> Enum.reduce(Health.new(), fn {{t, v}, e}, s ->
        meta = Map.merge(%{type: :epoch, epoch: e}, Map.drop(meta, [:from]))
        Health.observe(s, %{"loss" => t, "validation_loss" => v}, meta)
      end)
    end

    lstm = [{0.23, 1.22}, {0.08, 1.11}, {0.062, 0.98}, {0.056, 0.96}]
    s = run.(lstm, %{language: "python"})
    assert [%{id: "apart", level: "warning", active: true} = a] = Health.alerts(s)
    assert a.since == "epoch 3" and a.detail =~ "5.3 times that of training"
    assert a.hint =~ "model.eval()"
    assert [%{hint: hint}] = Health.alerts(run.(lstm, %{}))
    assert hint =~ ":inference mode"

    # It takes three epochs, the first of them included.
    assert ids(run.(Enum.take(lstm, 2), %{})) == []
    assert ids(run.(lstm, %{from: 4})) == []
    assert ids(run.([{0.9, 1.0}, {0.4, 0.7}, {0.2, 0.6}, {0.1, 0.55}], %{})) == []

    # A few rows, of losses that go from one end to the other, may be hard ones by chance.
    parts = [0.0, 0.0, 0.0, 9.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert ids(run.(lstm, %{validation_parts: parts})) == []
    assert ids(run.(lstm, %{validation_parts: List.duplicate(0.98, 10)})) == ["apart"]

    # And it goes when the validation comes down to it.
    assert ids(run.(lstm ++ [{0.05, 0.06}], %{})) == []
  end

  test "a validation loss that rises no more than its rows explain is not overfitting" do
    # Ten parts of the validation rows, at the best epoch and now.
    run = fn now ->
      rows = [{0.9, 0.9}, {0.7, 0.5}, {0.6, 0.52}, {0.5, 0.52}, {0.4, 0.55}]

      rows
      |> Enum.with_index()
      |> Enum.reduce(Health.new(), fn {{t, v}, e}, s ->
        parts = if e == 4, do: now, else: List.duplicate(v, 10)

        Health.observe(s, %{"loss" => t, "validation_loss" => v}, %{
          type: :epoch,
          epoch: e,
          validation_parts: parts
        })
      end)
      |> Health.alerts()
    end

    # A little worse in all of them: it is the network.
    assert [%{id: "overfitting", level: "warning", hint: hint}] =
             run.([0.55, 0.56, 0.54, 0.55, 0.57, 0.53, 0.55, 0.54, 0.56, 0.55])

    refute hint =~ "validation rows or less"

    # Much worse in one and the same in the others: it is that part.
    assert [%{id: "validation_up", level: "info", title: title, detail: detail}] =
             run.([1.0 | List.duplicate(0.5, 9)])

    assert title == "The validation loss went up, perhaps by chance"
    assert detail =~ "best at epoch 2 (0.5000) and is 0.5500 now (+10%)"
    # Percents while they say something, and then how many times.
    rows = Enum.with_index([{0.9, 0.9}, {0.7, 0.5}, {0.6, 4.0e9}, {0.5, 4.0e9}, {0.4, 4.0e9}])

    [%{detail: detail}] =
      Health.new()
      |> epochs(for {{t, v}, e} <- rows, do: {e, %{"loss" => t, "validation_loss" => v}})
      |> Health.alerts()

    assert detail =~ ~r/now \(8\S* times it\)/

    # Without the parts of one epoch there is nothing to compare: the rise of 2% decides.
    assert [%{id: "overfitting"}] = run.(nil)
    assert [%{id: "overfitting"}] = run.([0.55, 0.55])
    assert [%{id: "overfitting"}] = run.([:nan | List.duplicate(0.55, 9)])
  end

  test "a loop that sends only its epochs" do
    run = fn losses ->
      Health.new()
      |> epochs(for {l, e} <- Enum.with_index(losses), do: {e, %{"loss" => l}})
    end

    assert [%{id: "diverging", since: "epoch 3", detail: detail}] =
             Health.alerts(run.([1.0, 0.8, 900.0]))

    assert detail == "It is 900.0000, more than 100× the 1.0000 it started at."
    assert ids(run.([1.0, 0.8, 7.0])) == []
    assert ids(run.([1.0, 0.8, 7.0, 8.0])) == ["diverging"]
    assert ids(run.([1.0, 0.8, 7.0, 8.0, 0.9])) == []
    # It is up, and not only flat.
    assert [
             %{
               id: "plateau",
               title: "The training loss went up",
               hint: "Usually a learning rate" <> _
             }
           ] =
             Health.alerts(run.([1.0, 1.1, 1.2, 1.4, 1.7, 2.0]))

    # Nothing said of where it was.
    s = Health.new() |> Health.observe(%{"loss" => :nan}, %{type: :epoch})
    assert [%{since: "an epoch"}] = Health.alerts(s)
    s = Health.new() |> Health.observe(%{"loss" => :nan}, %{type: :step})
    assert [%{since: "a step"}] = Health.alerts(s)
  end

  test "a first batch far below all the others is no start to compare with" do
    s = Health.observe(Health.new(), %{"loss" => 29.0}, %{type: :step, first_loss: 29.0})
    rows = [1580.0, 1571.0, 1566.0, 1560.0, 1556.0, 1552.0, 1549.0, 1547.0]
    s = epochs(s, for({t, e} <- Enum.with_index(rows), do: {e, %{"loss" => t}}))
    assert [%{id: "plateau", title: title, detail: detail, hint: hint}] = Health.alerts(s)
    assert title == "The training loss stopped after the first epoch"
    assert detail =~ "it was 1.58e+03 in the first one" or detail =~ "it was 1580"
    assert hint =~ "may be a training that has converged"
  end

  test "a training that its first steps undid has not converged, nor does it overfit" do
    # The first epoch is the mean of steps that had blown up: coming down from there is not
    # to learn, and where it stops is where it had started.
    run = fn first, rows ->
      s = Health.observe(Health.new(), %{"loss" => first}, %{type: :step, first_loss: first})
      epochs(s, for({{t, v}, e} <- Enum.with_index(rows), do: {e, losses(t, v)}))
    end

    dead = [{1.252, 1.044}, {1.082, 1.1}, {1.116, 1.11}] ++ List.duplicate({1.108, 1.117}, 5)
    assert [%{id: "plateau", level: "warning"} = a] = Health.alerts(run.(1.087, dead))
    assert a.title == "The training loss is hardly lower than at the start"
    assert a.detail =~ "It came down only from the 1.2520 of the first epoch"
    refute a.hint =~ "simply have converged"

    # One that bounces does not keep on falling either.
    bounces = [{20.9, 14.0}, {16.6, 12.0}, {13.9, 7.3}, {9.0, 9.0}, {13.1, 11.0}, {12.2, 10.4}]
    assert ids(run.(121.0, bounces)) == []

    # Nor does one that blew up in the first epoch, came down in the second and died there.
    died = [
      {5.63, 0.4271},
      {0.5088, 0.4404},
      {0.4364, 0.4415},
      {0.4565, 0.4443},
      {0.4388, 0.4459},
      {0.4392, 0.4472},
      {0.4395, 0.4480},
      {0.4397, 0.4486}
    ]

    refute "overfitting" in ids(run.(0.58, died))

    # A few easy rows can have a validation loss of exactly 0, which nothing is so many % above.
    zero = [{0.5, 0.4}, {0.2, 0.0}, {0.1, 0.1}, {0.05, 0.2}, {0.01, 0.3}, {0.005, 0.4}]
    assert ["overfitting"] = ids(run.(0.7, zero))

    # And one that learns the rows by heart from its first epoch on does overfit.
    learns = for e <- 0..6, do: {0.6 * 0.7 ** e, 0.5 + 0.05 * e}
    assert ids(run.(0.7, learns)) == ["overfitting"]
  end

  defp losses(train, validation), do: %{"loss" => train, "validation_loss" => validation}

  test "a loss that jumps says from where, and that the rows may be sorted" do
    s = Health.observe(Health.new(), %{"loss" => 0.69}, %{type: :step, first_loss: 0.69})
    s = steps(s, [0.4, 0.39, 0.3, 0.3] ++ List.duplicate(0.05, 20) ++ [2.2, 2.3, 2.4])

    assert [%{detail: detail, hint: hint}] =
             for(%{id: "diverging"} = a <- Health.alerts(s), do: a)

    assert detail =~ "of its first readings"
    assert hint =~ "the rows are shuffled"
  end

  test "a plateau is told by the lowest of five epochs" do
    run = fn losses ->
      for({l, e} <- Enum.with_index(losses), do: {e, %{"loss" => l}})
      |> then(&epochs(Health.new(), &1))
      |> Health.alerts()
    end

    # One epoch above its neighbors, in a loss that falls.
    assert run.([1.0, 0.8, 0.7, 0.6, 0.55, 0.5, 0.71]) == []

    assert [%{id: "plateau", active: true, detail: detail}] =
             run.([1.0, 0.5] ++ List.duplicate(0.51, 5))

    assert detail ==
             "The lowest of the last 5 epochs is 0.5100, and before them it had been at 0.5000."

    # Too slow to be seen against the first batches, which had harder rows.
    s = Health.new() |> steps([1.2, 1.15, 1.2, 1.1, 1.2])
    slow = for e <- 0..6, do: {e, %{"loss" => 1.0 - 0.006 * e}}
    assert [%{id: "plateau", level: "warning", title: title}] = Health.alerts(epochs(s, slow))
    assert title == "The training loss hardly moves"
    # Most of it was learned before the first epoch was over.
    s = Health.new() |> steps([2.3, 2.2, 2.3, 2.1, 2.3])
    assert ids(epochs(s, slow)) == []
  end

  test "a loss by another name is not taken for health" do
    s = Health.new() |> Health.observe(%{"nll" => 1.0}, %{type: :step, step: 1})
    assert Health.alerts(s) == []

    s = Enum.reduce(2..25, s, &Health.observe(&2, %{"nll" => 1.0}, %{type: :step, step: &1}))
    assert [%{id: "no_loss", level: "info", detail: detail, hint: hint}] = Health.alerts(s)
    assert detail == ~s|No measurement is called "loss" (there is nll).|
    assert hint =~ ~s|loss: "nll"|

    named = Health.new(loss: "nll") |> Health.observe(%{"nll" => 1.0}, %{type: :epoch, epoch: 0})
    assert Health.alerts(named) == []
    # Nothing here is a loss.
    s = Health.new() |> Health.observe(%{"fitness" => 1.0}, %{type: :epoch, epoch: 0})
    assert Health.alerts(s) == []

    # And if that one is NaN, it may well be the loss.
    s = Health.new() |> Health.observe(%{"nll" => :nan}, %{type: :step, step: 1})
    assert [%{id: "nan_metric", level: "warning", hint: hint}] = Health.alerts(s)
    assert hint =~ ~s|loss: "nll"|
  end

  test "several losses and none by its name: no one of them is put forward as the loss" do
    gan = %{"d_loss" => 0.6, "g_loss" => 2.0, "d_real" => 0.8}
    s = Health.new() |> Health.observe(gan, %{type: :epoch, epoch: 0})
    assert [%{id: "no_loss", level: "info", title: title} = alert] = Health.alerts(s)
    assert title == "The losses are only checked for NaN"
    assert alert.detail =~ "there are d_loss, g_loss"
    hint = alert.hint
    # Networks trained against each other: a loss that rises is not a problem there.
    assert hint =~ "GAN" and hint =~ "leave it" and hint =~ "Tycho.Kino.Samples"

    s = Health.new() |> Health.observe(%{gan | "g_loss" => :nan}, %{type: :step, step: 1})
    assert [%{id: "nan", level: "critical"}] = Health.alerts(s)
  end

  test "measurements that are no numbers" do
    s = Health.new()
    nan = Nx.tensor(:nan)

    s = Health.observe(s, %{"loss" => Nx.tensor(0.5), "note" => "x"}, %{type: :step, step: 1})
    s = Health.observe(s, %{"loss" => 0.4, "ok" => true, "best" => nil}, %{type: :step, step: 2})
    assert Health.alerts(s) == []
    assert ids(Health.observe(s, %{"loss" => nan}, %{type: :step, step: 3})) == ["nan"]
  end

  test "weights kept another way have no layers, and stop nothing" do
    k = Nx.tensor([[1.0, 2.0]])

    for params <- [{k, k}, %{"w" => k}, %{layer: {k, k}}, k, []] do
      meta = %{type: :epoch, epoch: 0, params: params, gradients: params}
      assert Health.alerts(Health.observe(Health.new(), %{"loss" => 1.0}, meta)) == []
    end
  end

  test "an alert that comes back is there since it came back" do
    up = [8.0, 8.0, 8.0]
    s = Health.new() |> steps([1.0, 1.0, 1.0, 1.0, 1.0] ++ up ++ [0.9] ++ up)

    assert [%{id: "diverging", active: true, since: "step 12 (epoch 1)", count: 1}] =
             Health.alerts(s)
  end

  test "a loss that can no longer be read is said, and nothing old is said of it" do
    unread = fn s, type, n, limit ->
      meta =
        Map.put(
          %{type: type, unread: %{"loss" => limit}},
          if(type == :step, do: :step, else: :epoch),
          n
        )

      Health.observe(s, if(type == :epoch, do: %{"validation_loss" => 0.4}, else: %{}), meta)
    end

    # One batch with a wrong number, and from there the loss is lost in the rounding.
    s = Health.new() |> steps([1.1, 0.7, 0.4, 1.0e7]) |> unread.(:step, 5, 55.0)

    assert [%{id: "unread_loss", level: "warning", active: true} = a] = Health.alerts(s)
    assert a.since == "step 5" and a.title == "The training loss can no longer be read"

    assert a.detail =~
             "it is below 55.0. It started at 1.1000 and was 1.00e+07 at step 4 (epoch 1)"

    # Nobody has given rows of validation yet.
    assert a.hint =~ "give rows to validation:" and a.hint =~ "Tycho.Data.check/3"

    # The epoch knows more than the steps after it.
    s = s |> unread.(:epoch, 0, 14.0) |> unread.(:step, 6, 50.0)
    assert [%{detail: detail, hint: hint, count: 3}] = Health.alerts(s)
    assert detail =~ "it is below 14.0." and hint =~ "the validation loss says how"

    # It is read again by the steps, and the next epoch says so too.
    s = Health.observe(s, %{"loss" => 30.0}, %{type: :step, step: 7})
    assert "unread_loss" in ids(s)
    s = Health.observe(s, %{"loss" => 30.0}, %{type: :epoch, epoch: 1})
    refute "unread_loss" in ids(s)
  end

  test "a loss that is no longer read is not diverging nor where it started" do
    rows = for e <- 0..6, do: {e, %{"loss" => if(e == 0, do: 60.0, else: 61.0)}}
    s = Health.new() |> epochs(rows)
    assert ids(s) == ["plateau"]
    s = Health.observe(s, %{}, %{type: :epoch, epoch: 7, unread: %{"loss" => 13.0}})
    assert ids(s) == ["unread_loss"]
    # (In a very long training there is no huge loss to point at.)
    assert [%{detail: detail} | _] = Health.alerts(s)
    assert detail =~ "After so many steps, what comes now is lost"

    s = Health.new() |> steps([1.0, 1.0, 1.0, 1.0, 1.0, 9.0, 9.0, 9.0])
    assert ids(s) == ["diverging"]
    s = Health.observe(s, %{}, %{type: :step, step: 9, unread: %{"loss" => 2.0}})
    assert ids(s) == ["unread_loss"]
  end

  test "options and inputs that would check nothing" do
    topo = Tycho.Topology.new(3, [{2, :relu}, {1, :linear}])
    assert_raise ArgumentError, ~r/did you mean :model/, fn -> Health.new(modle: topo) end

    assert_raise ArgumentError, ~r/takes rows of 3 values, got a tensor of shape \{5, 2\}/, fn ->
      Health.new(model: topo, inputs: Nx.iota({5, 2}))
    end

    assert %{samples: %Nx.Tensor{shape: {2, 3}}} =
             Health.new(model: topo, inputs: [[1, 2, 3], [4, 5, 6]])

    assert %{samples: %Nx.Tensor{shape: {2, 3}}} =
             Health.new(model: topo, inputs: %{"x" => Nx.iota({2, 3})})

    # On a handful of rows, half of a healthy layer can be silent.
    params = %{
      "dense_0" => %{"kernel" => Nx.broadcast(-1.0, {3, 2}), "bias" => Nx.tensor([0.0, 0.0])},
      "dense_1" => %{"kernel" => Nx.broadcast(1.0, {2, 1}), "bias" => Nx.tensor([0.0])}
    }

    dead = fn rows ->
      Health.new(model: topo, inputs: Nx.broadcast(1.0, {rows, 3}))
      |> Health.observe(%{}, %{type: :epoch, epoch: 0, params: params})
      |> Health.alerts()
    end

    assert [%{id: "some_dead", level: "info", detail: detail}] = dead.(5)
    assert detail =~ "dense_0 2/2 (100%) output zero on all the 5 rows of inputs. Those are few"
    assert [%{id: "dead", level: "warning"}] = dead.(20)
  end

  test "the panel only takes alerts that exist for halt_on:" do
    assert_raise ArgumentError, ~r/no alert called "nam"/, fn ->
      Tycho.Kino.Health.new(halt_on: [:nan, :nam], id: :health_typo)
    end

    # The list is the one of the rules: each is raised somewhere, and in the table.
    code = File.read!("lib/tycho/health.ex")
    raised = for [_, id] <- Regex.scan(~r/raise_alert\(\s*(?:state,\s*)?"(\w+)"/, code), do: id
    told = for [_, id] <- Regex.scan(~r/^  \| `(\w+)`/m, code), do: id
    assert Enum.sort(Enum.uniq(raised)) == Enum.sort(Health.ids())
    assert Enum.sort(told) == Enum.sort(Health.ids())
  end

  test "gradients, weights and dead neurons" do
    topo = Tycho.Topology.new(1, [{2, :relu}, {1, :sigmoid}])

    k = fn w ->
      %{
        "dense_0" => %{"kernel" => Nx.tensor([w]), "bias" => Nx.tensor([0.0, 0.0])},
        "dense_1" => %{"kernel" => Nx.tensor([[1.0], [1.0]]), "bias" => Nx.tensor([0.0])}
      }
    end

    s = Health.new(model: topo, inputs: Nx.add(Nx.iota({20, 1}), 1))

    s =
      Health.observe(s, %{}, %{
        type: :epoch,
        epoch: 0,
        params: k.([-1.0, -1.0]),
        gradients: k.([1.0e-9, 1.0e-9])
      })

    assert "dead" in ids(s)
    assert "vanishing" in ids(s)

    s =
      Health.observe(s, %{}, %{
        type: :epoch,
        epoch: 1,
        params: k.([5.0, 5.0]),
        gradients: k.([1.0e4, 1.0])
      })

    assert "exploding" in ids(s)
    assert "big_updates" in ids(s)
    refute "dead" in ids(s)

    # Back from weights that blew up: in times, and not in percents of many digits.
    far = Health.observe(s, %{}, %{type: :epoch, epoch: 2, params: k.([5.0e9, 5.0e9])})
    back = Health.observe(far, %{}, %{type: :epoch, epoch: 3, params: k.([5.0, 5.0])})
    detail = Enum.find(Health.alerts(back), &(&1.id == "big_updates")).detail
    assert detail =~ ~r/changed by .*times their size/
    refute detail =~ ~r/\d{6}/

    s =
      Health.observe(s, %{}, %{
        type: :epoch,
        epoch: 2,
        params: k.([:nan, 1.0]) |> put_in(["dense_0", "kernel"], Nx.tensor([[:nan, 1.0]]))
      })

    assert "nan_weights" in ids(s)
    # sorted: critical first
    assert hd(Health.alerts(s)).level == "critical"

    # Taken back to a checkpoint: they are numbers again.
    s = Health.observe(s, %{}, %{type: :epoch, epoch: 3, params: k.([0.1, 0.2])})
    refute "nan_weights" in ids(s)
  end

  test "dead neurons: a note from a quarter of a layer, a warning from half, or where told" do
    topo = Tycho.Topology.new(1, [{6, :relu}, {1, :sigmoid}])

    # Neurons that only fire for inputs above their threshold.
    dead = fn s, epoch, count ->
      thresholds = for i <- 1..6, do: if(i <= count, do: -100.0, else: 0.0)

      params = %{
        "dense_0" => %{"kernel" => Nx.broadcast(1.0, {1, 6}), "bias" => Nx.tensor(thresholds)},
        "dense_1" => %{"kernel" => Nx.broadcast(1.0, {6, 1}), "bias" => Nx.tensor([0.0])}
      }

      Health.observe(s, %{}, %{type: :epoch, epoch: epoch, params: params})
    end

    few = Nx.iota({90, 1}, type: :f32)
    active = fn s -> for(a <- Health.alerts(s), a.active, do: {a.id, a.level}) end
    s = Health.new(model: topo, inputs: few)

    assert s |> dead.(0, 1) |> active.() == []

    # A third of the layer: it was silent.
    s = dead.(s, 1, 2)
    assert active.(s) == [{"some_dead", "info"}]
    assert [%{detail: detail, since: "epoch 2"}] = Health.alerts(s)
    assert detail =~ "dense_0 2/6 (33%) output zero on every one of the 90 rows"

    s = dead.(s, 2, 3)
    assert active.(s) == [{"dead", "warning"}]
    s = dead.(s, 3, 0)
    assert active.(s) == [] and length(Health.alerts(s)) == 2

    # A limit of one's own moves both.
    s = Health.new(model: topo, inputs: few, dead: 0.3)
    assert s |> dead.(0, 2) |> active.() == [{"dead", "warning"}]
    assert s |> dead.(0, 1) |> active.() == [{"some_dead", "info"}]
    s = Health.new(model: topo, inputs: few, dead: 1)
    assert s |> dead.(0, 5) |> active.() == [{"some_dead", "info"}]

    # On more rows they are alive: the count is as good as the rows it looked at.
    s = Health.new(model: topo, inputs: Nx.iota({2000, 1}, type: :f32))
    assert s |> dead.(0, 6) |> active.() == []

    for wrong <- [0, 1.5, :half],
        do:
          assert_raise(ArgumentError, ~r/dead: must be a share/, fn -> Health.new(dead: wrong) end)
  end

  describe "dead neurons of any network" do
    # Channels of a convolution, whose ReLU comes after a normalization, and a table.
    defp looks do
      see =
        Axon.input("photo", shape: {nil, 4, 4, 1})
        |> Axon.conv(4, kernel_size: 1, name: "see")
        |> Axon.batch_norm(name: "even")
        |> Axon.relu()
        |> Axon.flatten()

      facts = Axon.input("table", shape: {nil, 2}) |> Axon.dense(4, name: "facts") |> Axon.relu()
      Axon.concatenate(see, facts) |> Axon.dense(1, name: "last", activation: :sigmoid)
    end

    defp rows(n) do
      {photo, key} = Nx.Random.uniform(Nx.Random.key(1), shape: {n, 4, 4, 1})
      {table, _} = Nx.Random.uniform(key, shape: {n, 2})
      %{"photo" => photo, "table" => table}
    end

    # `count` channels, and `facts` neurons, that never pass zero.
    defp shut(model, x, count, facts \\ 0) do
      {init, _} = Axon.build(model, seed: 0)
      state = init.(Tycho.Predict.template(x), Axon.ModelState.empty())
      bias = fn n -> Nx.tensor(for i <- 1..4, do: if(i <= n, do: -50.0, else: 5.0)) end

      state.data
      |> put_in(["even", "beta"], bias.(count))
      |> put_in(["facts", "bias"], bias.(facts))
    end

    defp seen(s, params, epoch \\ 0) do
      s = Health.observe(s, %{}, %{type: :epoch, epoch: epoch, params: params})
      {s, for(a <- Health.alerts(s), a.active, a.id =~ "dead", do: {a.id, a.detail})}
    end

    test "channels of a convolution, after its normalization, with several inputs" do
      x = rows(30)
      model = looks()
      s = Health.new(model: model, inputs: x)

      assert {s, []} = seen(s, shut(model, x, 0))
      assert {s, [{"some_dead", detail}]} = seen(s, shut(model, x, 1), 1)
      assert detail =~ "see 1/4 (25%) output zero on every one of the 30 rows of inputs, and"
      assert {s, [{"dead", detail}]} = seen(s, shut(model, x, 3, 2), 2)
      assert detail =~ "see 3/4 (75%), facts 2/4 (50%) output zero"
      assert {_, []} = seen(s, shut(model, x, 0), 3)
    end

    test "inputs that the model does not take are said, and other weights are left alone" do
      x = rows(30)
      model = looks()

      assert_raise ArgumentError, ~r/inputs: .* has no "table"/, fn ->
        Health.new(model: model, inputs: Map.delete(x, "table"))
      end

      assert {_, []} =
               seen(Health.new(model: model, inputs: x), %{"a" => %{"kernel" => Nx.eye(2)}})

      # No ReLU, or no layers to look into: nothing is computed.
      smooth =
        Axon.input("x", shape: {nil, 2}) |> Axon.dense(2) |> Axon.layer_norm() |> Axon.gelu()

      assert %{relus: nil} = Health.new(model: smooth, inputs: x["table"])
      assert %{relus: nil} = Health.new(model: fn _, x -> x end, inputs: x["table"])
      assert %{relus: nil} = Health.new(model: model)
    end

    test "of a large network, some of the rows, and the layers that lost the most" do
      # 40 x 40 x 64 values a row: 976 rows are 100 million.
      wide =
        Axon.input("x", shape: {nil, 40, 40, 1})
        |> Axon.conv(64, kernel_size: 1, name: "wide", activation: :relu)

      s = Health.new(model: wide, inputs: Nx.broadcast(1.0, {1200, 40, 40, 1}))
      assert Nx.axis_size(s.samples, 0) == 976 and s.rows == 1200

      few = [%{values: 5_000_000}]
      assert Tycho.Activations.enough(few, 5000) == 100
      assert Tycho.Activations.enough(few, 40) == 40

      deep =
        for i <- 1..7, reduce: Axon.input("x", shape: {nil, 2}) do
          x -> Axon.dense(x, 4, name: "d#{i}", activation: :relu)
        end

      deep = Axon.add(deep, Axon.input("y", shape: {nil, 4}))
      x = %{"x" => Nx.broadcast(1.0, {30, 2}), "y" => Nx.broadcast(1.0, {30, 4})}
      {init, _} = Axon.build(deep, seed: 0)
      params = init.(Tycho.Predict.template(x), Axon.ModelState.empty()).data
      params = Map.new(params, fn {n, p} -> {n, %{p | "bias" => Nx.broadcast(-99.0, {4})}} end)
      s = Health.new(model: deep, inputs: x)
      assert {_, [{"dead", detail}]} = seen(%{s | rows: 90}, params)
      assert detail =~ "d4 4/4 (100%) and 3 more layers output zero"
      assert detail =~ "30 rows of inputs (evenly spaced, of the 90 given), and no longer"
    end
  end

  test "a gradient that vanishes with the loss is no fault of the layers" do
    seen = fn last ->
      Enum.reduce([1.0, 0.1, last], Health.new(), fn loss, s ->
        e = length(s.epochs)
        g = %{"d" => %{"kernel" => Nx.tensor([[if(loss == last, do: 1.0e-9, else: 0.1)]])}}
        Health.observe(s, %{"loss" => loss}, %{type: :epoch, epoch: e, gradients: g})
      end)
      |> Health.alerts()
      |> Enum.find(&(&1.id == "vanishing"))
    end

    assert %{level: "info", hint: "Nearly all of the loss" <> _} = seen.(1.0e-9)
    assert %{level: "warning", hint: "Common with saturated" <> _} = seen.(0.5)
  end

  test "vanishing relative to the layer that gets the most gradient" do
    grads = fn first ->
      %{
        "dense_0" => %{"kernel" => Nx.tensor([[first]])},
        "dense_1" => %{"kernel" => Nx.tensor([[0.1]])},
        "dense_2" => %{"kernel" => Nx.tensor([[0.5]])}
      }
    end

    s = Health.observe(Health.new(), %{}, %{type: :epoch, epoch: 0, gradients: grads.(2.0e-6)})
    alert = s |> Health.alerts() |> Enum.find(&(&1.id == "vanishing"))

    assert alert.detail =~
             "In dense_0 the gradient norm is over 10,000 times smaller than in dense_2"

    s = Health.observe(Health.new(), %{}, %{type: :epoch, epoch: 0, gradients: grads.(1.0e-3)})
    refute "vanishing" in ids(s)
  end

  test "with many layers, alerts name blocks" do
    params =
      for i <- 0..11, part <- ~w(query output), into: %{} do
        {"encoder.blocks.#{i}.#{part}", %{"kernel" => Nx.tensor([[1.0, 2.0]])}}
      end

    grads = Map.new(params, fn {n, _} -> {n, %{"kernel" => Nx.tensor([[1.0e-9, 0.0]])}} end)

    s =
      Health.observe(Health.new(), %{}, %{
        type: :epoch,
        epoch: 0,
        params: params,
        gradients: grads
      })

    alert = s |> Health.alerts() |> Enum.find(&(&1.id == "vanishing"))

    assert alert.detail =~ "encoder.blocks.0 (2 layers), encoder.blocks.1 (2 layers)"
    assert alert.detail =~ "and 6 more"

    s = Health.observe(Health.new(group: false), %{}, %{type: :epoch, epoch: 0, gradients: grads})
    alert = s |> Health.alerts() |> Enum.find(&(&1.id == "vanishing"))
    assert alert.detail =~ "encoder.blocks.0.output, encoder.blocks.0.query"
  end

  test "a gradient is exploding for its loss, and against the largest at first" do
    run = fn rows ->
      rows
      |> Enum.with_index()
      |> Enum.reduce(Health.new(), fn {{loss, a, b}, e}, s ->
        grads = %{
          "dense_0" => %{"kernel" => Nx.tensor([[a]])},
          "dense_1" => %{"kernel" => Nx.tensor([[b]])}
        }

        Health.observe(s, %{"loss" => loss}, %{type: :epoch, epoch: e, gradients: grads})
      end)
      |> ids()
    end

    # A target in the thousands.
    refute "exploding" in run.([{4.0e6, 5.0e4, 2.0e4}, {1.0e6, 3.0e4, 1.0e4}])
    # The first layer of a deep network, when it starts to learn.
    refute "exploding" in run.([{2.6, 1.0e-6, 0.5}, {2.5, 1.0e-2, 0.5}])
    assert "exploding" in run.([{2.6, 0.5, 0.5}, {2.5, 60.0, 0.5}])
    assert "exploding" in run.([{2.6, 5.0e3, 0.5}])
    # Rows learned by heart: from almost nothing to 0.76, and the loss never stops falling.
    refute "exploding" in run.([{1.386, 1.0e-3, 5.0e-3}, {0.9, 0.2, 0.1}, {0.6, 0.76, 0.2}])
    # The same, with a loss that goes up a little on its way.
    refute "exploding" in run.([{1.386, 1.0e-3, 5.0e-3}, {0.5, 0.2, 0.1}, {0.6, 0.76, 0.2}])
    # And one that went back to where it began.
    assert "exploding" in run.([{1.386, 1.0e-3, 5.0e-3}, {0.5, 0.2, 0.1}, {1.3, 1.4, 0.2}])
  end

  test "layers frozen on purpose are as they should be" do
    p = %{
      "body" => %{"kernel" => Nx.tensor([[1.0]])},
      "head" => %{"kernel" => Nx.tensor([[1.0]])}
    }

    g = %{
      "body" => %{"kernel" => Nx.tensor([[0.0]])},
      "head" => %{"kernel" => Nx.tensor([[0.4]])}
    }

    run = fn extra ->
      Enum.reduce(0..4, Health.new(), fn e, s ->
        p = put_in(p, ["head", "kernel"], Nx.tensor([[1.0 + 0.1 * e]]))
        meta = Map.merge(%{type: :epoch, epoch: e, params: p, gradients: g}, extra)
        Health.observe(s, %{"loss" => 1.0 / (e + 1)}, meta)
      end)
      |> ids()
    end

    assert run.(%{}) == ["vanishing", "frozen"]
    assert run.(%{frozen: ["body"]}) == []
  end

  test "layers that stopped with no gradient get one advice, and not two that disagree" do
    hint = fn gradient ->
      Enum.reduce(0..4, Health.new(), fn e, s ->
        meta = %{
          type: :epoch,
          epoch: e,
          params: %{"a" => %{"kernel" => Nx.tensor([[1.0]])}},
          gradients: %{"a" => %{"kernel" => Nx.tensor([[gradient]])}}
        }

        Health.observe(s, %{"loss" => 1.0}, meta)
      end)
      |> Health.alerts()
      |> Enum.find(&(&1.id == "frozen"))
      |> Map.fetch!(:hint)
    end

    assert hint.(0.0) == "Their gradients vanished: what to do is in that alert."
    assert hint.(0.4) =~ "the learning rate may be too low"
  end

  test "frozen layers" do
    p = %{"d" => %{"kernel" => Nx.tensor([[1.0]])}}

    s =
      Enum.reduce(0..4, Health.new(), fn e, s ->
        Health.observe(s, %{}, %{type: :epoch, epoch: e, params: p})
      end)

    assert "frozen" in ids(s)
  end

  describe "where the first NaN was born, from Python" do
    defp told(events) do
      events
      |> Enum.reduce(Health.new(), fn {type, m, meta}, s ->
        Health.observe(s, m, Map.merge(%{type: type, epoch: 0, language: "python"}, meta))
      end)
      |> Health.alerts()
      |> Enum.find(&(&1.id == "nan"))
    end

    defp first(step, source, value),
      do: %{step: step, first_nan: %{step: step, source: source, value: value}}

    test "the gradient, or the loss" do
      a = told([{:step, %{"loss" => :nan}, first(7, "gradient", 4.17)}])
      assert a.level == "critical" and a.title == "loss became NaN or infinite"
      assert a.detail =~ "in the gradient of step 7, whose loss was still a number (4.1700)"
      assert a.hint =~ "float16" and a.hint =~ "set_detect_anomaly"

      # The mean of the epoch, later, says no less.
      assert told([
               {:step, %{"loss" => :nan}, first(7, "gradient", 4.17)},
               {:step, %{"loss" => :nan}, %{step: 10}},
               {:epoch, %{"loss" => :nan}, %{}}
             ]).detail == a.detail

      a = told([{:step, %{"loss" => :nan}, first(7, "loss", nil)}])
      assert a.detail =~ "the loss of step 7, and none was seen in a gradient before it. Weights"
      assert a.hint =~ "the batch of that step first"

      a = told([{:step, %{"loss" => :nan}, first(2, nil, 0.7)}])
      assert a.detail =~ "seen at step 2, after a loss of 0.7000" and a.hint =~ "bfloat16"
    end

    test "a loss that climbed is the learning rate's" do
      steps = for i <- 1..12, do: {:step, %{"loss" => 1.0 * i}, %{step: i}}
      a = told(steps ++ [{:step, %{"loss" => :nan}, first(13, "gradient", 90.0)}])
      assert a.detail =~ "(90.0000). It had climbed from" and a.hint =~ "Lower the learning rate"
    end

    test "a trainer that leaves the NaN out of its loss" do
      seen = [{:step, %{}, first(3, "step", nil)}, {:step, %{"loss" => 0.7}, %{step: 5}}]
      a = told(seen)
      assert a.active and a.title == "The gradient became NaN or infinite"
      assert a.detail =~ "at step 3, in its loss or in its gradient"

      layers = fn w -> %{layers: [%{name: "a", gradient: 0.1, weight: w, update: 0.1}]} end
      assert told(seen ++ [{:epoch, %{"loss" => 0.7}, layers.(:nan)}]).active
      refute told(seen ++ [{:epoch, %{"loss" => 0.7}, layers.(1.0)}]).active
    end

    test "another one after a loss that was a number again is told as it came" do
      events = [
        {:step, %{"loss" => :nan}, first(1, "gradient", 1.0)},
        {:step, %{"loss" => 1.0}, %{step: 10}},
        {:step, %{"loss" => :nan}, %{step: 20}}
      ]

      refute told(Enum.take(events, 2)).active
      refute told(events).detail =~ "step 1"
    end
  end

  test "layers measured in Python raise what their weights and gradients would" do
    layer = fn name, g, w, u -> %{name: name, gradient: g, weight: w, update: u} end

    seen = fn epochs ->
      epochs
      |> Enum.with_index()
      |> Enum.reduce(Health.new(), fn {{loss, layers}, e}, s ->
        meta = %{type: :epoch, epoch: e, layers: layers, language: "python"}
        Health.observe(s, %{"loss" => loss}, meta)
      end)
      |> Health.alerts()
      |> Map.new(&{&1.id, &1})
    end

    ok = layer.("a", 0.1, 1.0, 0.1)
    assert seen.([{1.0, [ok]}, {0.5, [ok]}, {0.3, [ok]}]) == %{}

    assert %{"vanishing" => %{detail: detail}} =
             seen.([{1.0, [layer.("b", 1.0e-9, 1.0, 0.1), ok]}])

    assert detail =~ "In b the gradient norm"

    assert %{"exploding" => a} = seen.([{1.0, [ok]}, {1.0, [layer.("a", 5.0e4, 1.0, 0.1)]}])
    assert a.hint =~ "torch.nn.utils.clip_grad_norm_"

    assert %{"nan_weights" => %{detail: "In a."}} = seen.([{1.0, [layer.("a", nil, :nan, :nan)]}])

    moved = [layer.("a", 0.1, 1.0, 0.8)]
    assert %{"big_updates" => _} = seen.([{1.0, moved}, {1.0, moved}])
    # The many steps of a first epoch, from small random weights, with no loss to compare.
    refute "big_updates" in Map.keys(seen.([{1.0, moved}]))
    # The mean only leaves the first steps behind: the validation stands still.
    both = fn t, v -> {:epoch, %{"loss" => t, "validation_loss" => v}, moved} end

    after_two = fn pairs ->
      pairs
      |> Enum.with_index()
      |> Enum.reduce(Health.new(), fn {{:epoch, m, layers}, e}, s ->
        Health.observe(s, m, %{type: :epoch, epoch: e, layers: layers, language: "python"})
      end)
      |> ids()
    end

    assert "big_updates" in after_two.([both.(3.18, 3.0), both.(3.07, 2.996)])
    refute "big_updates" in after_two.([both.(3.18, 3.0), both.(3.07, 2.9)])
    # It moves a lot and learns.
    refute "big_updates" in Map.keys(seen.([{1.0, [ok]}, {0.5, [layer.("a", 0.1, 1.0, 0.8)]}]))

    still = {1.0, [layer.("a", 0.1, 1.0, 0.0)]}
    assert %{"frozen" => _} = seen.([still, still, still])

    # A loss that was NaN once, with weights that are still numbers.
    assert %{"nan" => %{detail: detail}} = seen.([{:nan, [ok]}])
    assert detail =~ "still numbers at epoch 1"
  end

  test "what it advises a training in Python names nothing of Elixir" do
    source = File.read!("lib/tycho/health.ex")
    # What only Axon's own events raise.
    only = ~r/unroll: :static|the branch with the batch norm/

    hints =
      for [_, text] <- Regex.scan(~r/"((?:[^"\\]|\\.)*)"/, source),
          text =~ ~r/[a-z] \(?(Tycho|Axon|Polaris)\./ and text =~ ~r/^[A-Z ]/ and
            not (text =~ only),
          do: String.replace(text, "\\\"", "\"")

    assert length(hints) > 8

    for hint <- hints,
        do: refute(Tycho.Python.advice(hint, "python") =~ ~r/(Tycho|Axon|Polaris)\.[A-Z]/, hint)

    assert Tycho.Python.advice("Axon.Loop", nil) == "Axon.Loop"
  end

  test "answers hardly better than always saying the most common class" do
    base = %{rows: 40_000, accuracy: 1 - 60 / 40_000}

    run = fn wrongs ->
      wrongs
      |> Enum.with_index()
      |> Enum.reduce(Health.new(), fn {wrong, e}, s ->
        m = %{"loss" => 0.01 / (e + 1), "validation_accuracy" => 1 - wrong / 40_000}
        Health.observe(s, m, %{type: :epoch, epoch: e, baseline: base})
      end)
    end

    # Every training starts there: nothing before the third epoch.
    assert ids(run.([60, 60])) == []
    assert [%{id: "one_class", level: "warning"} = a] = Health.alerts(run.([60, 55, 52]))
    assert a.detail =~ "wrong 52 times in 40000 (accuracy 99.87%)"
    assert a.detail =~ "would be 60 times (99.85%)"
    assert a.title =~ "hardly better" and not (a.detail =~ "chance")

    # Of 100 classes as common as one another, 20% right is 20 times what one answer gets.
    many = fn right ->
      for e <- 0..2, reduce: Health.new() do
        s ->
          m = %{"loss" => 2.5, "validation_accuracy" => right / 5000}
          Health.observe(s, m, %{type: :epoch, epoch: e, baseline: %{rows: 5000, accuracy: 0.01}})
      end
      |> ids()
    end

    assert many.(1000) == [] and many.(100) == []
    assert many.(60) == ["one_class"]

    # Two mistakes more in 78 are not worse, and twenty are.
    few = fn wrong ->
      for e <- 0..2, reduce: Health.new() do
        s ->
          m = %{"loss" => 0.5, "validation_accuracy" => 1 - wrong / 78}

          Health.observe(s, m, %{type: :epoch, epoch: e, baseline: %{rows: 78, accuracy: 61 / 78}})
      end
      |> Health.alerts()
      |> Enum.find(&(&1.id == "one_class"))
    end

    assert few.(19).title =~ "are no better than" and few.(37).title =~ "are worse than"
    assert few.(19).detail =~ "On so few rows, 8 more or fewer can be chance."

    # Over once it finds them, and then forgotten.
    assert Health.alerts(run.([60, 55, 52, 20])) == []
    # NaN outputs answer the first class, whatever the row: that is no answer. With the
    # validation loss that says it, or with weights that do.
    for {loss, weight} <- [{:nan, 1.0}, {6.3, :nan}] do
      s =
        Enum.reduce(0..4, Health.new(), fn e, s ->
          bad? = e > 1
          m = %{"loss" => if(bad?, do: :nan, else: 0.1), "validation_accuracy" => 0.2}
          m = Map.put(m, "validation_loss", if(bad?, do: loss, else: 0.1))
          p = %{"d" => %{"kernel" => Nx.tensor([[if(bad?, do: weight, else: 1.0)]])}}
          base = %{rows: 120, accuracy: 0.5}
          Health.observe(s, m, %{type: :epoch, epoch: e, baseline: base, params: p})
        end)

      refute "one_class" in Enum.map(Health.alerts(s), & &1.id)
    end

    # Four classes as common as one another: none is rare, and the training rows are known.
    hint = fn trained ->
      m = %{"loss" => 0.1, "accuracy" => trained, "validation_accuracy" => 0.25}
      base = %{rows: 1500, accuracy: 0.257}

      0..3
      |> Enum.reduce(Health.new(), fn e, s ->
        Health.observe(s, m, %{type: :epoch, epoch: e, baseline: base})
      end)
      |> Health.alerts()
      |> Enum.find(&(&1.id == "one_class"))
      |> Map.fetch!(:hint)
    end

    assert hint.(0.995) =~ "On the training rows it is right 99.5% of the time"
    assert hint.(0.995) =~ "each row goes with its own answer"
    assert hint.(0.3) =~ "rare classes"

    # Without the share of the most common class, nothing to compare with.
    s =
      Health.new()
      |> epochs(for e <- 0..4, do: {e, %{"loss" => 0.1, "validation_accuracy" => 0.5}})

    refute "one_class" in ids(s)
  end

  test "a recurrent layer with the gradient of its last step" do
    meta = %{
      type: :epoch,
      epoch: 0,
      last_step_only: %{layers: ["lstm_0", "lstm_1"], nx: "0.13.1"}
    }

    assert [a] = Health.new() |> Health.observe(%{"loss" => 0.5}, meta) |> Health.alerts()
    assert a.id == "last_step_only" and a.level == "critical"
    assert a.title == "lstm_0, lstm_1 learn from the last step alone"
    assert a.detail =~ "Nx 0.13.1" and a.hint =~ "unroll: :static"
  end

  test "a training that lowers another loss than the one it was given" do
    meta = %{type: :epoch, epoch: 0, other_loss: %{inside: 24443.9, outside: 4.5645}}
    assert [a] = Health.new() |> Health.observe(%{"loss" => 24443.9}, meta) |> Health.alerts()
    assert a.id == "other_loss" and a.level == "critical"
    assert a.detail =~ "2.44e+04 in the step of the training and 4.5645 outside it"
    assert a.hint =~ "from_logits: true"
  end
end

defmodule Tycho.Kino.HealthTest do
  use ExUnit.Case, async: false
  import Kino.Test

  setup :configure_livebook_bridge

  test "a training stopped in the middle of an epoch: the page has the last count" do
    w = Tycho.Kino.Health.new(id: :health_count, run: "mid")
    connect(w)
    Tycho.emit(%{}, %{type: :start, run: "mid"})
    for n <- 1..3, do: Tycho.emit(%{"loss" => 1.0 / n}, %{type: :step, step: n, run: "mid"})
    assert_broadcast_event(w, "state", %{checks: 1})
    Tycho.emit(%{}, %{type: :done, run: "mid", status: :halted})
    assert_broadcast_event(w, "state", %{checks: 3})
    Tycho.stop(:health_count)
  end

  test "a recording of three trainings replayed: it says which one it shows" do
    path =
      Path.join(System.tmp_dir!(), "health_three_#{System.unique_integer([:positive])}.tycho")

    rec = Tycho.record(path, until: :stop, git: false)

    for {run, losses} <- [{"a", [1.0, 0.8]}, {"b", [1.0, :nan]}, {"c", [1.0, 0.9]}] do
      Tycho.emit(%{}, %{type: :start, run: run, epochs: 2})

      for {loss, e} <- Enum.with_index(losses),
          do: Tycho.emit(%{"loss" => loss}, %{type: :epoch, run: run, epoch: e})

      Tycho.emit(%{}, %{type: :done, run: run, status: :completed})
    end

    Tycho.Recorder.stop(rec)

    # The middle one became NaN: not in the last one, which the widget shows.
    w = Tycho.Kino.Health.new(id: :health_three)
    connect(w)
    Tycho.replay(path)
    :sys.get_state(w.pid)
    got = connect(w)
    assert got.run == "c" and got.alerts == []

    assert got.shown ==
             "Shows c, the latest training: a and b before it are not shown here (run: picks one)."

    File.rm(path)
    Tycho.stop(:health_three)
  end

  test "the widget stops the run on the alerts in halt_on" do
    w = Tycho.Kino.Health.new(id: :test_health, halt_on: [:nan], run: "h")
    Tycho.Control.reset("h")
    Tycho.emit(%{"loss" => 0.5}, %{type: :step, step: 1, run: "h"})
    Tycho.emit(%{"loss" => :nan}, %{type: :step, step: 2, run: "h"})
    :sys.get_state(w.pid)
    assert Tycho.Control.status("h") == :stop
    Tycho.Control.reset("h")
    Tycho.stop(:test_health)
  end
end
