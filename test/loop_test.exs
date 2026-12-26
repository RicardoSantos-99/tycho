Code.require_file("support/alone.exs", __DIR__)

defmodule Tycho.LoopTest do
  use ExUnit.Case, async: false

  import ExUnit.CaptureLog
  import Kino.Test

  alias Tycho.{Checkpoint, Control, Fork, Loop, WhatIf}

  @moduletag :tmp_dir
  setup :configure_livebook_bridge

  # A linear regression by hand: one weight per input, a step per row, in a shuffled order.
  # Nothing of it is in Nx but the weights shown.
  {rows, _} =
    Enum.map_reduce(1..40, :rand.seed_s(:exsss, {1, 2, 3}), fn _, rand ->
      {a, rand} = :rand.normal_s(rand)
      {b, rand} = :rand.normal_s(rand)
      {noise, rand} = :rand.normal_s(rand)
      {{[a, b], 2 * a - b + 0.3 * noise}, rand}
    end)

  @rows rows
  defp rows, do: @rows

  defp epoch(rows, opts \\ []) do
    fn state, run ->
      if ms = opts[:slow], do: Process.sleep(ms)
      lr = run.hyperparams.learning_rate

      w =
        for {x, y} <- Enum.shuffle(rows), reduce: state.w do
          w ->
            error = dot(w, x) - y
            Enum.zip_with(w, x, fn w, x -> w - lr * error * x end)
        end

      {%{state | w: w, seen: state.seen + 1}, %{loss: loss(rows, w)}}
    end
  end

  defp dot(w, x), do: Enum.zip_reduce(w, x, 0.0, fn a, b, s -> s + a * b end)
  defp loss(rows, w), do: Enum.sum(for {x, y} <- rows, do: (dot(w, x) - y) ** 2) / length(rows)

  defp loop(run, opts \\ []) do
    {train, opts} = Keyword.pop_lazy(opts, :train, fn -> epoch(rows()) end)
    opts = Keyword.merge([run: run, epochs: 6, hyperparams: [learning_rate: 0.01]], opts)
    Loop.new(train, %{w: [0.0, 0.0], seen: 0}, opts)
  end

  defp listen(opts \\ []) do
    test = self()
    id = {:loop_test, make_ref()}
    Tycho.listen(id, fn m, meta -> send(test, {meta.type, meta.run, m, meta}) end, opts)
    on_exit(fn -> Tycho.stop(id) end)
  end

  defp observed(health) do
    receive do
      {:seen, m, meta} -> health |> Tycho.Health.observe(m, meta) |> observed()
    after
      0 -> health
    end
  end

  defp events(run) do
    receive do
      {type, ^run, m, meta} -> [{type, m, meta} | events(run)]
    after
      0 -> []
    end
  end

  describe "run/2" do
    test "trains every epoch, says so, and returns the state" do
      listen(run: "plain")
      params = fn s -> %{"dense_0" => %{"kernel" => Nx.tensor(s.w)}} end
      state = Loop.run(loop("plain", params: params, modes: [regret: :min], epochs: 3))

      assert state.seen == 3
      assert [start, e0, e1, e2, done] = events("plain")

      assert {:start, _, %{epochs: 3, epoch: 0, step: 0, learning_rate: 0.01} = meta} = start
      assert meta.hyperparams == %{learning_rate: 0.01}
      assert meta.modes == %{"regret" => :min}
      assert meta.params["dense_0"]["kernel"] == Nx.tensor([0.0, 0.0])
      refute Map.has_key?(meta, :forked_from)

      for {{:epoch, m, meta}, i} <- Enum.with_index([e0, e1, e2]) do
        assert meta.epoch == i and is_float(m["loss"]) and Map.keys(m) == ["loss"]
      end

      assert {:epoch, %{"loss" => last}, meta} = e2
      assert last == loss(rows(), state.w)
      assert meta.params["dense_0"]["kernel"] == Nx.tensor(state.w)
      assert {:done, %{}, %{status: :completed, epoch: 2}} = done
    end

    test "with a seed it repeats, and leaves the :rand of the process as it was" do
      :rand.seed(:exsss, {7, 7, 7})
      before = :rand.export_seed()
      a = Loop.run(loop("s", seed: 1))
      assert :rand.export_seed() == before
      assert Loop.run(loop("s", seed: 1)) == a
      refute Loop.run(loop("s", seed: 2)) == a

      # Without one it draws from the process, as the function would on its own.
      :rand.seed(:exsss, {7, 7, 7})
      b = Loop.run(loop("s"))
      refute :rand.export_seed() == before
      :rand.seed(:exsss, {7, 7, 7})
      assert Loop.run(loop("s")) == b

      Process.delete(:rand_seed)
      Loop.run(loop("s", seed: 1))
      assert :rand.export_seed() == :undefined
    after
      Process.delete(:rand_seed)
    end

    test "scalar tensors are measurements; what is not a number is refused" do
      listen(run: "t")

      train = fn s, _ ->
        {s, %{"loss" => Nx.tensor(0.5), one: Nx.tensor([2]), nan: Nx.Constants.nan()}}
      end

      Loop.run(loop("t", train: train, epochs: 1))
      assert [_, {:epoch, m, _}, _] = events("t")
      assert m == %{"loss" => 0.5, "one" => 2, "nan" => :nan}

      for {metrics, message} <- [
            {%{"loss" => Nx.tensor([1, 2])}, ~r/the metric "loss" is not a number: \{2\}/},
            {%{"loss" => nil}, ~r/the metric "loss" is not a number: nil/},
            {:oops, ~r/must return \{state, metrics\}/},
            # A list of numbers was a training of no metrics; two "loss", one of them.
            {[1.0, {:loss, 2.0}], ~r/metrics are a map or keyword list.*got: 1.0/},
            {%{:loss => 1.0, "loss" => 2.0}, ~r/two metrics are named "loss"/}
          ] do
        assert_raise ArgumentError, message, fn ->
          Loop.run(loop("t", train: fn s, _ -> {s, metrics} end, epochs: 1))
        end
      end
    end

    test "weights that are not by layer stay out of the events" do
      t = Nx.tensor([1.0])
      state = Axon.ModelState.new(%{"d" => %{"kernel" => t}})
      listen(run: "shape")

      for {weights, shown} <- [
            {t, :none},
            {%{"d" => t}, :none},
            {%{d: %{"kernel" => t}}, :none},
            {[t], :none},
            {%{"d" => %{"kernel" => t}}, %{"d" => %{"kernel" => t}}},
            {state, %{"d" => %{"kernel" => t}}}
          ] do
        Loop.run(loop("shape", params: fn _ -> weights end, epochs: 1))
        [{:start, _, start}, {:epoch, _, epoch} | _] = events("shape")
        assert Map.get(start, :params, :none) == shown and Map.get(epoch, :params, :none) == shown
      end
    end

    test "gradients: goes with each epoch, by layer; what is not by layer is refused" do
      listen(run: "g")
      grads = fn s -> %{"dense_0" => %{"kernel" => Nx.tensor(s.w)}} end
      state = Loop.run(loop("g", gradients: grads, epochs: 2))
      assert [{:start, _, start}, {:epoch, _, _}, {:epoch, _, last}, _] = events("g")
      refute Map.has_key?(start, :gradients)
      assert last.gradients == %{"dense_0" => %{"kernel" => Nx.tensor(state.w)}}

      # None to give at some epoch, as with those kept in the state by a step.
      Loop.run(loop("g", gradients: fn s -> if s.seen > 1, do: grads.(s) end, epochs: 2))
      assert [_, {:epoch, _, first}, {:epoch, _, second}, _] = events("g")
      refute Map.has_key?(first, :gradients)
      assert is_map(second.gradients)

      for bad <- [Nx.tensor([1.0]), %{d: %{"kernel" => Nx.tensor([1.0])}}, 0.5] do
        assert_raise ArgumentError, ~r/gradients: must give the gradients by layer/, fn ->
          Loop.run(loop("g", gradients: fn _ -> bad end, epochs: 1))
        end
      end

      assert_raise ArgumentError, ~r/gradients: must be fn state/, fn ->
        loop("g", gradients: {1, 2})
      end
    end

    test "Health finds vanishing gradients in them" do
      t = &Nx.broadcast(&1, {2, 2})
      grads = %{"dense_0" => %{"kernel" => t.(1.0e-6)}, "dense_1" => %{"kernel" => t.(1.0)}}
      test = self()
      Tycho.listen(:loop_health, fn m, meta -> send(test, {:seen, m, meta}) end, run: "v")
      Loop.run(loop("v", gradients: fn _ -> grads end))
      Tycho.stop(:loop_health)

      state = observed(Tycho.Health.new())
      assert %{detail: detail} = Enum.find(Tycho.Health.alerts(state), &(&1.id == "vanishing"))
      assert detail =~ "dense_0"
    end

    test "the validation loss of each row: its mean, and the ten parts Health compares" do
      listen(run: "rows")
      run = &Loop.run(loop("rows", train: fn s, _ -> {s, %{validation_loss: &1}} end, epochs: 1))

      sent = fn losses ->
        run.(losses)
        [_, {:epoch, m, meta}, _] = events("rows")
        {m["validation_loss"], meta[:validation_parts]}
      end

      # 57 rows: the last 7 are in the mean and in no part, as with Tycho.Axon.
      losses = Enum.map(0..56, &(&1 * 1.0))
      parts = for i <- 0..9, do: i + 20.0
      assert sent.(losses) == {28.0, parts}
      assert sent.(Nx.tensor(losses)) == {28.0, parts}
      assert sent.(Nx.tensor(losses) |> Nx.reshape({57, 1})) == {28.0, parts}

      # Too few rows to say anything, one number, and a loss that broke.
      assert sent.(Enum.take(losses, 19)) == {9.0, []}
      assert sent.(Enum.take(losses, 20)) == {9.5, for(i <- 0..9, do: i + 5.0)}
      assert sent.(0.25) == {0.25, nil}
      assert sent.(Nx.tensor([0.25])) == {0.25, nil}
      assert sent.([:nan | losses]) == {:nan, nil}
      assert sent.([:infinity | losses]) == {:infinity, nil}

      for {bad, message} <- [
            {Nx.iota({6, 4}),
             ~r/"validation_loss".*one number, or the loss of each row.*\{6, 4\}/},
            {[], ~r/"validation_loss"/},
            {[1.0, :oops], ~r/"validation_loss"/}
          ] do
        assert_raise ArgumentError, message, fn -> run.(bad) end
      end
    end

    test "Health says when a classifier always gives the most common class" do
      # 90 of 100 rows are of class 0.
      labels = for i <- 0..99, do: if(rem(i, 10) == 0, do: 1, else: 0)
      train = &fn s, _ -> {s, %{"loss" => 0.3, "validation_accuracy" => &1}} end
      test = self()

      alerts = fn labels, accuracy ->
        Tycho.listen(:loop_health, fn m, meta -> send(test, {:seen, m, meta}) end, run: "k")
        Loop.run(loop("k", train: train.(accuracy), epochs: 4, validation_labels: labels))
        Tycho.stop(:loop_health)
        Tycho.Health.new() |> observed() |> Tycho.Health.alerts() |> Enum.map(& &1.id)
      end

      column = Nx.tensor(labels) |> Nx.new_axis(1)

      for given <- [labels, Nx.tensor(labels), column, Nx.equal(column, Nx.tensor([[0, 1]]))] do
        assert "one_class" in alerts.(given, 0.9)
        refute "one_class" in alerts.(given, 0.99)
      end

      refute "one_class" in alerts.(nil, 0.9)

      for bad <- [Nx.tensor([0.5, 1.2]), [], :labels, Nx.tensor([-1, 2])] do
        assert_raise ArgumentError, ~r/validation_labels: must be classes/, fn ->
          loop("k", validation_labels: bad)
        end
      end
    end

    test "a rise by chance is told from overfitting, with the rows" do
      # Better on average at epoch 2 than at 6, but in no more parts than chance gives.
      health = fn rows ->
        train = fn s, run ->
          noise = fn i ->
            if rem(i, 10) < 5, do: 1.0 + 0.2 * run.epoch, else: 1.03 - 0.19 * run.epoch
          end

          losses = for i <- 0..99, do: if(run.epoch == 0, do: 1.0, else: noise.(i))
          mean = Enum.sum(losses) / 100

          {s,
           %{
             "loss" => 1.0 / (run.epoch + 1),
             "validation_loss" => if(rows, do: losses, else: mean)
           }}
        end

        test = self()
        Tycho.listen(:loop_health, fn m, meta -> send(test, {:seen, m, meta}) end, run: "c")
        Loop.run(loop("c", train: train, epochs: 5))
        Tycho.stop(:loop_health)
        Tycho.Health.new() |> observed() |> Tycho.Health.alerts() |> Enum.map(& &1.id)
      end

      assert "overfitting" in health.(false)
      ids = health.(true)
      assert "validation_up" in ids
      refute "overfitting" in ids
    end

    test "a training that fails says so, and the error goes on" do
      listen(run: "f")

      train = fn s, run ->
        if run.epoch == 2, do: raise("broken")
        {s, %{"loss" => 1.0}}
      end

      assert_raise RuntimeError, "broken", fn -> Loop.run(loop("f", train: train)) end
      assert [_, _, _, {:done, _, %{status: :failed, epoch: 2}}] = events("f")
    end

    test "what it is given is checked" do
      train = fn s, _ -> {s, %{}} end

      for {args, message} <- [
            {[nil, 0, [run: "x", epochs: 1]], ~r/needs a function/},
            {[fn s -> s end, 0, [run: "x", epochs: 1]], ~r/fn state, run ->/},
            {[train, 0, [epochs: 1]], ~r/needs run:/},
            {[train, 0, [run: "x"]], ~r/needs epochs:/},
            {[train, 0, [run: "x", epochs: 0]], ~r/needs epochs:/},
            {[train, 0, [run: "x", epochs: 1, every: 0]], ~r/every:/},
            {[train, 0, [run: "x", epochs: 1, seed: 1.5]], ~r/seed:/},
            {[train, 0, [run: "x", epochs: 1, params: :w]], ~r/params: must be/},
            {[train, 0, [run: "x", epochs: 1, on_change: & &1]], ~r/on_change: must be/},
            {[train, 0, [run: "x", epochs: 1, modes: [a: :up]]], ~r/modes:/},
            {[train, 0, [run: "x", epochs: 1, record: 3]], ~r/record:/},
            {[train, 0, [run: "x", epochs: 1, lr: 3]], ~r/lr/},
            {[train, 0, [run: "", epochs: 1]], ~r/needs run:/},
            # Settings named with strings could never be changed by a branch.
            {[train, 0, [run: "x", epochs: 1, hyperparams: %{"lr" => 1}]], ~r/named with atoms/},
            {[train, 0, [run: "x", epochs: 1, hyperparams: 3]], ~r/named with atoms/},
            {[train, 0, [run: "x", epochs: 1, hyperparams: [1, 2]]], ~r/named with atoms/}
          ] do
        assert_raise ArgumentError, message, fn -> apply(Loop, :new, args) end
      end

      # step/2 and key/1 take the run the function was given, and step/2 a map of metrics.
      assert_raise ArgumentError, ~r/step\/2: the first argument is the run/, fn ->
        Loop.step(%{}, %{"loss" => 1.0})
      end

      assert_raise ArgumentError, ~r/key\/1: the first argument is the run/, fn ->
        Loop.key(%{epoch: 0})
      end

      stepping = fn s, run ->
        Loop.step(run, 1.0)
        {s, %{}}
      end

      assert_raise ArgumentError, ~r/step\/2: metrics are a map or keyword list/, fn ->
        Loop.run(loop("t", train: stepping, epochs: 1, every: 1))
      end
    end
  end

  describe "steps" do
    defp stepping do
      fn state, run ->
        Enum.reduce_while(1..10, {state, %{"loss" => 0.0}}, fn i, {state, m} ->
          state = %{state | seen: state.seen + 1}

          case Loop.step(run, fn -> %{"loss" => Nx.tensor(i)} end) do
            :continue -> {:cont, {state, m}}
            :stop -> {:halt, {state, m}}
          end
        end)
      end
    end

    test "one of every so many goes out, and they are counted along the training" do
      listen(run: "n")
      Loop.run(loop("n", train: stepping(), every: 4, epochs: 2))
      steps = for {:step, m, meta} <- events("n"), do: {meta.epoch, meta.step, m["loss"]}
      assert steps == [{0, 4, 4}, {0, 8, 8}, {1, 12, 2}, {1, 16, 6}, {1, 20, 10}]
    end

    # The same regression in Nx, in batches of 10, one target 40 times too large: row 3 of the
    # batch at `at` of each epoch.
    defp spiky(run, opts, taken) do
      {xs, ys} = Enum.unzip(for {x, y} <- Enum.concat(List.duplicate(rows(), 10)), do: {x, [y]})
      {xs, ys} = {Nx.tensor(xs), Nx.tensor(ys)}
      ys = Nx.indexed_put(ys, Nx.tensor([[253, 0]]), Nx.tensor([80.0]))
      batches = Enum.zip(Nx.to_batched(xs, 10), Nx.to_batched(ys, 10))

      train = fn w, run ->
        w =
          for {x, y} = batch <- batches, reduce: w do
            w ->
              error = Nx.subtract(Nx.dot(x, w["w"]), y)
              loss = error |> Nx.pow(2) |> Nx.mean()
              Loop.step(run, fn -> %{"loss" => loss} end, taken.(batch, w))
              %{"w" => Nx.subtract(w["w"], Nx.multiply(0.002, Nx.dot(Nx.transpose(x), error)))}
          end

        {w, %{"loss" => 1.0}}
      end

      opts = Keyword.merge([run: run, epochs: 2, every: 7], opts)
      Loop.run(Loop.new(train, %{"w" => Nx.broadcast(0.0, {2, 1})}, opts))
    end

    test "flight: a step whose loss jumps, and the examples that made it" do
      collector = Tycho.Flight.collect(run: "spiky", id: :loop_flight)
      listen(run: "spiky")
      spiky("spiky", [flight: [keep: 1]], fn batch, w -> [batch: batch, params: w] end)

      # Seen at every step, though one of 7 goes out.
      assert [first, second] = Tycho.Flight.spikes(collector)
      assert %{step: 26, epoch: 0, flight: %{index: 25}} = first
      assert %{step: 66, epoch: 1, flight: nil} = second
      seen = events("spiky")
      assert Enum.count(seen, &(elem(&1, 0) == :step)) == 11
      assert Enum.any?(seen, fn {type, _, meta} -> type == :findings and meta.epoch == 1 end)

      mse = fn y, p -> Nx.mean(Nx.pow(Nx.subtract(y, p), 2)) end
      r = Tycho.Flight.explain(first, fn w, x -> Nx.dot(x, w["w"]) end, mse)

      assert %{n: 10, batch: 25, carry: %{k: 1}, examples: [%{row: 3, target: 80.0} = top | _]} =
               r

      assert_in_delta r.examples |> Enum.map(& &1.share) |> Enum.sum(), 1.0, 1.0e-3

      # By hand: the gradient of an example is its error times its input.
      {x, y} = first.flight.batch
      g = Nx.multiply(x, Nx.subtract(Nx.dot(x, first.flight.model_state.data["w"]), y))
      all = Nx.sum(g, axes: [0])
      share = Nx.divide(Nx.dot(g[3], all), Nx.dot(all, all)) |> Nx.to_number()
      assert_in_delta top.share, share, 1.0e-4

      # The panel does the same, and the weights of a model of Axon are read as its own.
      w = Tycho.Kino.Flight.new(run: "none", model: fn w, x -> Nx.dot(x, w["w"]) end, loss: mse)
      connect(w)
      Kino.JS.Live.cast(w, {:spike, first})

      assert_broadcast_event(
        w,
        "update",
        %{spikes: [%{explain: %{state: "done", examples: [%{row: 3} | _]}}]},
        5000
      )

      layer = %{
        "d" => %{"kernel" => first.flight.model_state.data["w"], "bias" => Nx.tensor([0.0])}
      }

      axon = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1, name: "d")
      spike = put_in(first.flight.model_state, %{data: layer})
      r = Tycho.Flight.explain(spike, axon, :mean_squared_error)
      assert [%{row: 3} | _] = r.examples
      Tycho.stop(:loop_flight)
      Tycho.stop(:tycho_flight)
    end

    test "flight: without its batch or weights it is told and not taken apart; what it refuses" do
      collector = Tycho.Flight.collect(id: :loop_flight)
      spiky("bare", [flight: true], fn _batch, _w -> [] end)
      spiky("half", [flight: true, epochs: 1], fn batch, _w -> [batch: batch] end)
      spiky("off", [epochs: 1], fn batch, w -> [batch: batch, params: w] end)

      assert [%{run: "bare"} = bare, _, %{run: "half"} = half] = Tycho.Flight.spikes(collector)

      for {s, missing} <- [{bare, "batch:"}, {half, "params:"}] do
        assert %{examples: nil, text: text} = Tycho.Flight.explain(s, &Nx.dot/2, fn _, _ -> 0 end)
        assert text =~ "was not given #{missing}"
      end

      Tycho.stop(:loop_flight)
      refute Enum.any?(Process.get_keys(), &match?({Loop, _, :flight}, &1))

      for {taken, message} <- [
            {[bath: 1], ~r/did you mean :batch/},
            {[batch: Nx.iota({3})], ~r/batch: must be \{x, y\}/},
            {[params: Nx.iota({3})], ~r/params: must be a map of the weights/}
          ],
          do:
            assert_raise(ArgumentError, message, fn ->
              spiky("refused", [flight: true], fn _, _ -> taken end)
            end)

      assert_raise ArgumentError, ~r/window: must be an integer of 20 or more/, fn ->
        loop("refused", flight: [window: 3])
      end

      assert_raise ArgumentError,
                   ~r/watches the "loss" of each step, and the metrics have "mse"/,
                   fn ->
                     train = fn state, run ->
                       {state, %{"loss" => Loop.step(run, %{"mse" => 1.0})}}
                     end

                     Loop.run(loop("refused", flight: true, train: train))
                   end
    end

    # 6 steps of 20 ms, each after 10 ms for its batch, and 40 ms at the end of the epoch.
    defp timed(run, opts) do
      train = fn state, run ->
        slow = Stream.map(1..6, fn i -> Process.sleep(10) && i end)
        batches = if opts[:data], do: Loop.data(run, slow), else: slow

        Enum.each(batches, fn i ->
          Process.sleep(20)
          if opts[:steps] != false, do: Loop.step(run, %{"loss" => i})
        end)

        Process.sleep(40)
        {state, %{"loss" => 1.0}}
      end

      weights = fn s -> %{"dense_0" => %{"kernel" => Nx.tensor(s.w)}} end
      Loop.run(loop(run, train: train, every: 2, epochs: 2, params: weights, gradients: weights))
    end

    test "its time: the steps with their batches, and what comes after them" do
      listen(run: "time")
      timed("time", [])
      all = events("time")
      steps = for {:step, _, %{timing: t}} <- all, do: t
      # The first step is apart: it compiles.
      assert Enum.map(steps, & &1.steps) == [1, 2, 2, 2, 2, 2]
      assert Enum.all?(steps, &(&1.data == nil))
      assert [a, b] = for({:epoch, _, %{timing: t}} <- all, do: t)
      assert {a.steps, b.steps} == {5, 6}
      assert a.first_step == b.first_step and a.first_step >= 0.03

      assert b.data == nil and b.validation == nil
      assert_in_delta b.compute, 0.18, 0.05
      assert_in_delta b.rest, 0.04, 0.02
      assert_in_delta b.seconds, b.compute + b.overhead, 0.005
      assert b.params >= 0 and b.gradients >= 0 and b.memory > 0
    end

    test "with data/2, the wait for the batches apart from the steps" do
      listen(run: "data")
      timed("data", data: true)
      all = events("data")
      b = for({:epoch, _, %{timing: t}} <- all, do: t) |> List.last()
      assert_in_delta b.data, 0.06, 0.03
      assert_in_delta b.compute, 0.12, 0.04
      assert for({:step, _, %{timing: t}} <- all, do: t) |> Enum.all?(&(&1.data > 0.005))
    end

    test "the wait for a widget that runs the model, apart from both" do
      Tycho.Alone.alone()
      listen(run: "widgets")

      train = fn state, run ->
        for i <- 1..12 do
          Loop.data(run, fn -> Process.sleep(2) end)
          Process.sleep(4)
          # Of the last four steps, 20 ms each are of a widget.
          if i > 8,
            do: Task.await(Task.async(fn -> Tycho.Busy.run(fn -> Process.sleep(20) end) end))

          Loop.step(run, %{"loss" => 1.0})
        end

        {state, %{"loss" => 1.0}}
      end

      Loop.run(loop("widgets", train: train, every: 4, epochs: 2))
      b = for({:epoch, _, %{timing: t}} <- events("widgets"), do: t) |> List.last()
      assert_in_delta b.widgets, 0.08, 0.02
      assert_in_delta b.compute, 12 * 0.005, 0.025
      assert_in_delta b.seconds, b.compute + b.data + b.overhead + b.widgets, 0.02
    end

    test "the wait of an epoch is that of its intervals, also when most of its steps were fast" do
      Tycho.Alone.alone()
      listen(run: "pieces")

      held = fn ms ->
        Task.await(Task.async(fn -> Tycho.Busy.run(fn -> Process.sleep(ms) end) end))
      end

      # Epochs of 8 steps, and an event every 4: of the second, four held for 60 ms, and four of
      # 2 ms, faster than the free ones, which make up for them in the mean.
      train = fn state, run ->
        for i <- 1..8 do
          if state.seen == 0, do: Process.sleep(16), else: held.(if i <= 4, do: 60, else: 2)
          Loop.step(run, %{"loss" => 1.0})
        end

        {%{state | seen: state.seen + 1}, %{"loss" => 1.0}}
      end

      Loop.run(loop("pieces", train: train, every: 4, epochs: 2))
      events = events("pieces")
      [_, epoch] = for {:epoch, _, %{timing: t}} <- events, do: t
      steps = for {:step, _, %{timing: t, step: step}} <- events, step > 8, do: t
      assert length(steps) == 2
      assert_in_delta epoch.widgets, steps |> Enum.map(& &1.widgets) |> Enum.sum(), 1.0e-6
      assert epoch.widgets > 0 and epoch.busy >= 4 * 0.060 + 4 * 0.002
    end

    test "each epoch has its own wait, when an interval has several of them" do
      Tycho.Alone.alone()
      listen(run: "across")

      # Epochs of 3 steps, and an event every 10. The widget is at it in the fourth only.
      train = fn state, run ->
        for _ <- 1..3 do
          Process.sleep(4)

          if state.seen == 3,
            do: Task.await(Task.async(fn -> Tycho.Busy.run(fn -> Process.sleep(60) end) end))

          Loop.step(run, %{"loss" => 1.0})
        end

        {%{state | seen: state.seen + 1}, %{"loss" => 1.0}}
      end

      Loop.run(loop("across", train: train, every: 10, epochs: 5))
      waits = for {:epoch, _, %{timing: t}} <- events("across"), do: t.widgets
      assert [none, none, none, wait, none] = waits
      assert none == 0.0
      assert wait > 0
    end

    test "without step/2, whole epochs" do
      listen(run: "whole")
      timed("whole", steps: false)
      b = for({:epoch, _, %{timing: t}} <- events("whole"), do: t) |> List.last()
      assert b.steps == 0 and b.first_step == nil and b.rest == nil
      assert_in_delta b.seconds, 0.22, 0.05
      assert b.compute == b.seconds
    end

    test "data/2 gives what it is given, and stops where the loop does" do
      listen(run: "pull")
      test = self()

      train = fn state, run ->
        assert Loop.data(run, fn -> :made end) == :made
        assert run |> Loop.data([1, 2, 3]) |> Enum.to_list() == [1, 2, 3]
        assert run |> Loop.data(1..9) |> Enum.take(2) == [1, 2]
        assert run |> Loop.data(%{a: 1}) |> Enum.to_list() == [a: 1]

        closed = Stream.resource(fn -> 0 end, &{[&1], &1 + 1}, fn _ -> send(test, :closed) end)

        stop_at_4 = fn i, _ -> if i < 4, do: {:cont, i}, else: {:halt, i} end
        found = run |> Loop.data(closed) |> Enum.reduce_while(0, stop_at_4)
        assert found == 4
        # Pulled one at a time by another: the time of the one who reads is not the data's.
        slow = Stream.map(1..5, fn i -> Process.sleep(10) && i end)
        for {1, _} <- Stream.zip(Loop.data(run, 1..5), slow), do: :ok
        Loop.step(run)
        Loop.step(run)
        {state, %{}}
      end

      Loop.run(loop("pull", train: train, epochs: 1))
      assert_received :closed

      assert_raise ArgumentError, ~r/Tycho.Loop.data\/2: the first argument is the run/, fn ->
        Loop.data([1], [2])
      end
    end

    test "the reader of a zipped stream is not the wait for its data" do
      listen(run: "zip")

      train = fn state, run ->
        slow = Stream.map(1..5, fn i -> Process.sleep(10) && i end)

        for {_, _} <- Stream.zip(Loop.data(run, 1..5), slow) do
          Process.sleep(10)
          Loop.step(run)
        end

        {state, %{}}
      end

      Loop.run(loop("zip", train: train, epochs: 2))
      b = for({:epoch, _, %{timing: t}} <- events("zip"), do: t) |> List.last()
      assert b.data < 0.01 and b.compute > 0.09
    end

    test "what is read after the last step, as a validation, is not a wait of the steps" do
      listen(run: "val")

      train = fn state, run ->
        for _ <- Loop.data(run, 1..3), do: Process.sleep(10) && Loop.step(run)
        for _ <- Loop.data(run, Stream.map(1..3, fn _ -> Process.sleep(20) end)), do: :ok
        {state, %{}}
      end

      Loop.run(loop("val", train: train, epochs: 2, every: 1))
      all = events("val")
      b = for({:epoch, _, %{timing: t}} <- all, do: t) |> List.last()
      assert b.data < 0.005 and b.rest >= 0.06
      assert for({:step, _, %{timing: t}} <- all, do: t.data) |> Enum.all?(&(&1 < 0.005))
    end

    test "a pause is not time of a step" do
      listen(run: "held")

      spawn_link(fn ->
        Process.sleep(60)
        Control.request("held", :pause)
        Process.sleep(400)
        Control.request("held", :resume)
      end)

      train = fn state, run ->
        for _ <- 1..10, do: Process.sleep(10) && Loop.step(run)
        {state, %{}}
      end

      Loop.run(loop("held", train: train, epochs: 1))
      [t] = for({:epoch, _, %{timing: t}} <- events("held"), do: t)
      assert t.seconds < 0.3 and t.compute < 0.25
    end

    test "a Stop ends it at once, and the epoch cut short is not reported" do
      listen(run: "cut")

      Tycho.listen(:cut_at, fn _, meta ->
        if meta[:step] == 13 and meta.type == :step, do: Control.request("cut", :stop)
      end)

      state = Loop.run(loop("cut", train: stepping(), every: 1))
      Tycho.stop(:cut_at)
      assert state.seen == 13
      events = events("cut")
      assert Enum.count(events, &(elem(&1, 0) == :epoch)) == 1
      assert {:done, _, %{status: :halted, epoch: 1, step: 13}} = List.last(events)

      # What was asked of the last one is not asked of the next.
      assert Loop.run(loop("cut", train: stepping(), epochs: 2)).seen == 20
    end
  end

  describe "changes between epochs" do
    test "the learning rate, with what keeps it in the state told once" do
      listen(run: "lr")

      Tycho.listen(:lr_at, fn _, meta ->
        case {meta.type, meta[:epoch]} do
          {:epoch, 1} -> Control.change("lr", {:learning_rate, 0.5})
          {:epoch, 3} -> Control.change("lr", {:learning_rate_by, 0.1})
          _ -> :ok
        end
      end)

      train = fn state, run ->
        {[{run.epoch, run.hyperparams.learning_rate, state_lr(state)} | state], %{"loss" => 1.0}}
      end

      on_change = fn state, %{learning_rate: lr} -> [{:lr, lr} | state] end

      state =
        Loop.new(train, [lr: 0.01],
          run: "lr",
          epochs: 6,
          hyperparams: %{learning_rate: 0.01, b: 1},
          on_change: on_change
        )
        |> Loop.run()

      Tycho.stop(:lr_at)

      assert Enum.reverse(state) == [
               {:lr, 0.01},
               {0, 0.01, 0.01},
               {1, 0.01, 0.01},
               {:lr, 0.5},
               {2, 0.5, 0.5},
               {3, 0.5, 0.5},
               {:lr, 0.05},
               {4, 0.05, 0.05},
               {5, 0.05, 0.05}
             ]

      events = events("lr")

      assert [{1, 0.5, 0.01}, {3, 0.05, 0.5}] =
               for({:change, _, m} <- events, do: {m.epoch, m.value, m.previous})

      # What the events say of the settings follows.
      assert [0.01, 0.01, 0.5, 0.5, 0.05, 0.05] =
               for({:epoch, _, m} <- events, do: m.hyperparams.learning_rate)
    end

    defp state_lr(state),
      do: Enum.find_value(state, fn x -> match?({:lr, _}, x) && elem(x, 1) end)

    test "a learning rate it does not know of is not changed, and it says so" do
      listen(run: "no_lr")

      Tycho.listen(:no_lr, fn _, meta ->
        if meta.type == :epoch and meta.epoch == 0,
          do: Control.change("no_lr", {:learning_rate, 0.5})
      end)

      train = fn s, _ -> {s, %{"loss" => 1.0}} end
      Loop.run(loop("no_lr", train: train, hyperparams: %{}, epochs: 2))
      Tycho.stop(:no_lr)

      assert [%{change: :learning_rate, error: error}] =
               for({:change, _, m} <- events("no_lr"), do: m)

      assert error =~ "have no :learning_rate"
    end

    test "paused, it waits, takes what is asked meanwhile, and goes on" do
      test = self()

      Tycho.listen(:pause_at, fn _, meta ->
        if meta.type == :epoch and meta.run == "p" and meta.epoch == 1 do
          Control.request("p", :pause)
          send(test, :paused)
        end
      end)

      listen(run: "p")
      fork = Fork.start(loop("p"))
      task = Task.async(fn -> Loop.run(loop("p")) end)
      assert_receive :paused, 5_000
      Process.sleep(120)
      # A start, two epochs, and that it is held, said once.
      assert [_, _, _, {:change, _, %{change: :pause, epoch: 1}}] = events("p")
      Control.change("p", {:learning_rate, 0.2})
      assert_receive {:change, "p", _, %{value: 0.2, epoch: 1}}, 5_000

      # Branches asked while it is paused start from this very state, with this learning rate.
      [name] = Fork.fork(fork, [[name: "pb"]])
      assert %{"pb" => branch} = Fork.await(fork, 10_000)
      assert name == "pb" and branch.seen == 6
      refute Task.yield(task, 0)

      Tycho.listen(:held, fn _, m -> if m.type == :epoch, do: send(test, {:held, m[:held]}) end,
        run: "p"
      )

      Control.request("p", :resume)
      assert Task.await(task).seen == 6
      assert_receive {:held, held} when held > 0.1

      assert [%{epoch: 1}] = for({:change, _, %{change: :resume} = m} <- events("p"), do: m)
      Tycho.stop(:held)
      Tycho.stop(:pause_at)
      [_, b] = Fork.branches(fork)
      assert b.forked_at == 1
      Fork.close(fork)
    end
  end

  # The optimizer of Polaris, which keeps its learning rate in its own state: as the docs
  # show it.
  describe "an optimizer in the state" do
    defp with_adam(run, opts) do
      x = Nx.tensor(for {x, _} <- rows(), do: x)
      y = Nx.tensor(for {_, y} <- rows(), do: y)
      {init, update} = Polaris.Optimizers.adam(learning_rate: 0.05)
      w = Nx.tensor([0.0, 0.0])

      train = fn s, run ->
        {x, _} = Nx.Random.shuffle(Loop.key(run), Nx.concatenate([x, Nx.new_axis(y, 1)], axis: 1))
        {x, y} = {x[[0..31, 0..1]], x[[0..31, 2]]}

        error = fn w -> Nx.mean(Nx.pow(Nx.subtract(Nx.dot(x, w), y), 2)) end
        {loss, grad} = Nx.Defn.value_and_grad(error).(s.w)

        {updates, optimizer} = update.(grad, s.optimizer, s.w)
        {%{w: Nx.add(s.w, updates), optimizer: optimizer}, %{loss: loss}}
      end

      on_change = fn
        state, %{learning_rate: lr} ->
          %{state | optimizer: put_elem(state.optimizer, 0, %{scale: Nx.tensor(-lr)})}

        state, _ ->
          state
      end

      opts =
        [run: run, epochs: 8, hyperparams: [learning_rate: 0.05], on_change: on_change] ++ opts

      Loop.new(train, %{w: w, optimizer: init.(w)}, opts)
    end

    defp rate(state), do: -Nx.to_number(elem(state.optimizer, 0).scale)

    test "a branch takes its learning rate and keeps the moments" do
      loop = with_adam("adam", [])
      fork = Fork.start(loop)
      Fork.fork(fork, [[name: "slow", learning_rate: 1.0e-5], [name: "same"]], at: 3)
      e = WhatIf.ask(fork, [learning_rate: 0.5], at: 3, epochs: 2, seeds: 3)
      final = Loop.run(loop)
      states = Fork.await(fork, 20_000)

      assert states["same"] == final
      assert_in_delta rate(states["slow"]), 1.0e-5, 1.0e-9
      # Its steps were counted on, and it hardly moved from where it branched.
      assert Nx.to_number(elem(states["slow"].optimizer, 1).count) == 8
      assert Nx.to_number(Nx.sum(Nx.abs(Nx.subtract(states["slow"].w, final.w)))) > 0.1

      r = WhatIf.await(fork, e.id, 20_000)
      assert r.n == 3 and r.spread > 0
      for n <- e.treatment, do: assert_in_delta(rate(states[n]), 0.5, 1.0e-6)
      for n <- e.placebo, do: assert_in_delta(rate(states[n]), 0.05, 1.0e-6)
      Fork.close(fork)
    end

    test "a checkpoint goes on at the learning rate of the loop given" do
      test = self()

      Tycho.listen(:adam_keep, fn _, meta ->
        case meta do
          %{type: :epoch, epoch: 2, run: "ak"} -> Control.change("ak", :checkpoint)
          %{type: :checkpoint} -> send(test, {:kept, meta.checkpoint})
          _ -> :ok
        end
      end)

      loop = with_adam("ak", [])
      final = Loop.run(loop)
      Tycho.stop(:adam_keep)
      assert_received {:kept, snapshot}
      assert snapshot.hyperparams == %{learning_rate: 0.05}
      assert Loop.run(loop, from: snapshot) == final
      other = Loop.run(%{loop | hyperparams: %{learning_rate: 0.001}}, from: snapshot)
      assert_in_delta rate(other), 0.001, 1.0e-8
    end
  end

  describe "checkpoints" do
    test "kept on request, read from a recording, and trained on from", %{tmp_dir: dir} do
      loop = loop("c", record: dir, seed: 4, params: &%{"d" => %{"kernel" => Nx.tensor(&1.w)}})

      Tycho.listen(:keep_at, fn _, meta ->
        if meta.type == :epoch and meta.epoch == 2, do: Control.change("c", :checkpoint)
      end)

      whole = Loop.run(loop)
      Tycho.stop(:keep_at)
      Process.sleep(100)

      assert [run] = Tycho.Runs.list(dir)
      assert %{name: "c", status: :completed, hyperparams: %{learning_rate: 0.01}} = run
      assert length(run.history) == 6

      assert [%{epoch: 2, reason: :requested}] = Checkpoint.list(run.path)
      kept = Checkpoint.load(run.path, epoch: 2)
      assert Checkpoint.model_state(kept).seen == 3

      listen(run: "c")
      assert Loop.run(%{loop | record: nil}, from: kept) == whole
      assert [{:start, _, %{epoch: 3}}, {:epoch, _, %{epoch: 3}} | _] = events("c")

      # Nothing is left to train.
      assert Loop.run(%{loop | record: nil, epochs: 3}, from: kept) == kept.state.step_state
      assert events("c") == []

      assert_raise ArgumentError, ~r/must be a checkpoint of a Tycho.Loop/, fn ->
        Loop.run(loop, from: %{step_state: 1})
      end

      axon = Axon.input("x", shape: {nil, 1}) |> Axon.Loop.trainer(:mean_squared_error, :sgd)

      assert_raise ArgumentError, ~r/goes on with Tycho.Loop.run/, fn ->
        Checkpoint.resume(axon, kept)
      end
    end

    test "without a seed, it goes on from where the luck was" do
      test = self()

      Tycho.listen(:keep_rand, fn _, meta ->
        case meta do
          %{type: :epoch, epoch: 1} -> Control.change("cr", :checkpoint)
          %{type: :checkpoint} -> send(test, {:kept, meta.checkpoint})
          _ -> :ok
        end
      end)

      whole = Loop.run(loop("cr"))
      Tycho.stop(:keep_rand)
      assert_received {:kept, snapshot}
      assert Loop.run(loop("cr"), from: snapshot) == whole
    end

    defmodule Agent do
      defstruct [:w, :moments, name: "a"]
    end

    test "the tensors of a state are copied wherever they are" do
      t = Nx.tensor([1.0, 2.0])
      state = %{agent: %Agent{w: t, moments: {t, [t | t]}}, set: MapSet.new([1]), f: &is_nil/1}
      test = self()
      copied = Checkpoint.copy(state, fn t -> send(test, :copied) && t end)
      assert copied == state
      for _ <- 1..4, do: assert_received(:copied)
      refute_received :copied
    end
  end

  describe "forks" do
    test "a branch goes on from the state, with its change; one without any ends as the base",
         %{tmp_dir: dir} do
      for {opts, i} <- Enum.with_index([[], [seed: 3]]) do
        run = "b#{i}"
        listen()
        loop = loop(run, opts ++ [record: Path.join(dir, run)])
        fork = Fork.start(loop)
        names = Fork.fork(fork, [[learning_rate: 1.0e-4], [name: "#{run} same"]], at: 2)
        assert names == ["#{run} › learning_rate=0.0001", "#{run} same"]

        final = Loop.run(loop)
        states = Fork.await(fork, 10_000)
        assert states["#{run} same"] == final
        slow = states["#{run} › learning_rate=0.0001"]
        assert slow.seen == 6 and slow.w != final.w

        [base, a, b] = Fork.branches(fork)
        assert base.status == :completed and a.status == :completed
        assert Enum.map(a.history, &elem(&1, 0)) == [3, 4, 5]
        # The branch without a change has the base's very history.
        assert b.history == Enum.drop(base.history, 3)

        assert_received {:start, "b" <> _, _, %{forked_from: %{run: ^run, epoch: 2}} = meta}
        assert meta.epoch == 3 and meta.epochs == 6 and meta.step == 0

        Process.sleep(100)
        runs = Map.new(Tycho.Runs.list(Path.join(dir, run)), &{&1.name, &1})
        assert map_size(runs) == 3
        assert runs[hd(names)].hyperparams == %{learning_rate: 1.0e-4}
        assert runs[hd(names)].forked_from == %{run: run, epoch: 2}
        assert runs[run].hyperparams == %{learning_rate: 0.01}
        Fork.close(fork)
      end
    end

    test "a branch of a branch adds to its changes, and epochs: says how far" do
      loop = loop("bb", hyperparams: [learning_rate: 0.01, l2: 0.0], seed: 1)
      fork = Fork.start(loop, epochs: 3)
      Fork.fork(fork, [[name: "one", learning_rate: 0.02]], at: 1)
      test = self()

      Tycho.listen(:bb, fn _, meta ->
        if meta.type == :start and meta.run != "bb", do: send(test, {:settings, meta.hyperparams})
        # The first branch waits at the end of its first epoch until it was asked for another.
        if meta.type == :start and meta.run == "one", do: Control.request("one", :pause)
      end)

      Loop.run(loop)
      assert_receive {:settings, %{learning_rate: 0.02, l2: +0.0}}, 5_000
      assert Fork.fork(fork, [[l2: 0.1]], from: "one", at: 3) == ["one › l2=0.1"]
      Control.request("one", :resume)
      states = Fork.await(fork, 10_000)
      Tycho.stop(:bb)
      assert_received {:settings, %{learning_rate: 0.02, l2: 0.1}}
      # From epochs 1 and 3, three more each.
      assert states["one"].seen == 5 and states["one › l2=0.1"].seen == 7
      Fork.close(fork)
    end

    test "the rule keeps the best, the base too" do
      train = epoch(rows(), slow: 10)
      loop = loop("k", train: train, epochs: 80, hyperparams: [learning_rate: 1.0e-4])
      fork = Fork.start(loop, keep: [best: 1, after: 2, by: "loss"])
      [good, bad] = Fork.fork(fork, [[learning_rate: 0.01], [learning_rate: 1.0e-6]], at: 0)
      state = Loop.run(loop)
      Fork.await(fork, 10_000)
      status = Map.new(Fork.branches(fork), &{&1.name, &1.status})
      assert status == %{"k" => :halted, good => :completed, bad => :halted}
      assert state.seen < 80
      Fork.close(fork)
    end

    test "a setting the training does not have is refused, wherever it is asked" do
      loop = loop("r", hyperparams: [learning_rate: 0.1, l2: 0.0])
      fork = Fork.start(loop)
      message = ~r/r has no setting :dropout to change: its hyperparams: are :l2, :learning_rate/

      assert_raise ArgumentError, message, fn -> Fork.fork(fork, [[dropout: 0.2]]) end
      assert_raise ArgumentError, message, fn -> WhatIf.ask(fork, dropout: 0.2) end

      assert_raise ArgumentError, message, fn ->
        Tycho.Kino.WhatIf.new(fork, changes: [[dropout: 0.2]])
      end

      assert_raise ArgumentError, message, fn ->
        Tycho.Kino.Fork.new(fork, variants: [[[l2: 0.1], [dropout: 0.2]]])
      end

      assert [%{name: "r"}] = Fork.branches(fork)
      assert WhatIf.experiments(fork) == []
      Fork.close(fork)

      fork = Fork.start(loop("r", hyperparams: %{}))

      assert_raise ArgumentError, ~r/give Tycho.Loop.new\/3 the hyperparams:/, fn ->
        WhatIf.ask(fork, learning_rate: 0.2)
      end

      Fork.close(fork)
      assert_raise ArgumentError, ~r/expects a Tycho.Loop, or/, fn -> Fork.start(:loop) end
      assert_raise ArgumentError, ~r/build/, fn -> Fork.start(loop, build: 1) end
    end

    test "a run of the same name of the other kind cannot be forked as this one" do
      loop = loop("mix")
      build = fn _ -> raise "not called" end
      fork = Fork.start(run: "mix", build: build, data: [])
      [name] = Fork.fork(fork, [[learning_rate: 0.1]], at: 0)

      log =
        capture_log(fn ->
          Loop.run(loop)
          assert Fork.await(fork, 5_000) == %{name => nil}
        end)

      assert log =~
               ~s(the training "mix" is a Tycho.Loop: it needs a loop with Tycho.Axon.attach/2)

      assert %{status: :failed} = List.last(Fork.branches(fork))
      Fork.close(fork)

      fork = Fork.start(loop)
      e = WhatIf.ask(fork, [learning_rate: 0.1], at: 0)
      x = Nx.iota({8, 1}, type: :f32)
      loss = fn y, p -> Nx.mean(Nx.pow(Nx.subtract(y, p), 2)) end

      log =
        capture_log(fn ->
          Axon.input("x", shape: {nil, 1})
          |> Axon.dense(1)
          |> Axon.Loop.trainer(loss, :sgd, log: 0, seed: 0)
          |> Tycho.Axon.attach(run: "mix")
          |> Axon.Loop.run([{x, x}], Axon.ModelState.empty(), epochs: 2)

          assert %{status: :done, verdict: :unclear, n: 0} = WhatIf.await(fork, e.id, 5_000)
        end)

      assert log =~ "is not run by Tycho.Loop.run/2: it needs the Tycho.Loop given to"
      Fork.close(fork)
    end

    test "a branch whose function fails is failed, and the others go on" do
      ok = epoch(rows())

      train = fn state, run ->
        if run.hyperparams.learning_rate == 9, do: raise("too much")
        ok.(state, run)
      end

      loop = loop("ff", train: train)
      fork = Fork.start(loop)
      [bad, good] = Fork.fork(fork, [[learning_rate: 9], [learning_rate: 0.02]], at: 1)

      log =
        capture_log(fn ->
          Loop.run(loop)
          states = Fork.await(fork, 5_000)
          assert states[bad] == nil and states[good].seen == 6
          # The log of a process that failed comes from the system's own.
          Process.sleep(200)
        end)

      assert log =~ "too much"
      status = Map.new(Fork.branches(fork), &{&1.name, &1.status})
      assert status == %{"ff" => :completed, bad => :failed, good => :completed}
      Fork.close(fork)
    end

    test "a fork that is gone does not get in the way of the next training" do
      fork = Fork.start(loop("gone"))
      ref = Process.monitor(fork)
      Process.exit(fork, :kill)
      assert_receive {:DOWN, ^ref, _, _, _}
      assert capture_log(fn -> Loop.run(loop("after", epochs: 1)) end) == ""
      Tycho.stop({Tycho.Fork, fork})
    end

    test "the backend and compiler of the training go with its branches" do
      test = self()

      train = fn s, run ->
        send(test, {:on, run.name, Nx.default_backend(), Nx.Defn.default_options()})
        {s, %{"loss" => 1.0}}
      end

      loop = loop("be", train: train, epochs: 2)
      fork = Fork.start(loop)
      Fork.fork(fork, [[name: "be2"]], at: 0)

      Task.async(fn ->
        Nx.Defn.default_options(compiler: Nx.Defn.Evaluator, timeout: 5)
        Loop.run(loop)
      end)
      |> Task.await()

      Fork.await(fork, 5_000)
      options = [compiler: Nx.Defn.Evaluator, timeout: 5]
      assert_received {:on, "be2", {Nx.BinaryBackend, []}, ^options}
      Fork.close(fork)
    end
  end

  describe "what if" do
    test "the two of a pair see the same luck, and each pair its own" do
      test = self()
      ok = epoch(rows())

      train = fn state, run ->
        key = Nx.to_flat_list(Loop.key(run))

        rand = :rand.export_seed()
        send(test, {:luck, run.name, run.epoch, run.seed, key, rand})
        ok.(state, run)
      end

      # A change that changes nothing: only luck could make a difference.
      loop = loop("w", train: train, hyperparams: [learning_rate: 0.02, unused: 1])
      fork = Fork.start(loop)
      e = WhatIf.ask(fork, [unused: 2], at: 2, epochs: 2, seeds: 3)
      Loop.run(loop)
      r = WhatIf.await(fork, 1, 10_000)

      assert r.status == :done and r.n == 3 and r.epoch == 2 and r.metric == "loss"
      assert r.diff == 0.0 and r.verdict == :unclear
      assert r.spread > 0

      states = Fork.model_states(fork, e.treatment ++ e.placebo)
      pairs = Enum.zip(e.treatment, e.placebo)
      for {t, p} <- pairs, do: assert(states[t] == states[p])
      assert pairs |> Enum.map(&states[elem(&1, 0)].w) |> Enum.uniq() |> length() == 3

      luck =
        for _ <- 1..12 do
          assert_received {:luck, "w ›" <> _ = name, epoch, seed, key, rand}
          {name, epoch, seed, key, rand}
        end

      for {t, p} <- pairs, e <- [3, 4] do
        of = fn n -> for {^n, ^e, s, k, r} <- luck, do: {s, k, r} end
        assert of.(t) == of.(p) and length(of.(t)) == 1
      end

      assert luck |> Enum.map(&elem(&1, 3)) |> Enum.uniq() |> length() == 6
      assert luck |> Enum.map(&elem(&1, 4)) |> Enum.uniq() |> length() == 6
      Fork.close(fork)
    end

    test "a change that helps, one that hurts, and going on with it" do
      loop =
        loop("h",
          epochs: 40,
          hyperparams: [learning_rate: 5.0e-4],
          train: epoch(rows(), slow: 25)
        )

      fork = Fork.start(loop)
      good = WhatIf.ask(fork, [learning_rate: 5.0e-3], at: 1, epochs: 2, seeds: 5)
      bad = WhatIf.ask(fork, [learning_rate: 5.0e-6], at: 1, epochs: 2, seeds: 5)
      test = self()

      Tycho.listen(:h, fn m, meta ->
        if meta.type == :findings, do: send(test, {:finding, meta, m})
      end)

      task = Task.async(fn -> Loop.run(loop) end)

      r = WhatIf.await(fork, good.id, 10_000)
      assert r.verdict == :helped and r.diff < 0 and r.hyperparams == %{learning_rate: 5.0e-4}
      assert WhatIf.await(fork, bad.id, 10_000).verdict == :hurt
      assert_receive {:finding, %{run: "h", findings: [%{id: "what_if_1"}]}, _}, 5_000

      WhatIf.continue(fork, good.id)
      Task.await(task)
      states = Fork.await(fork, 10_000)
      Tycho.stop(:h)
      assert states["h › learning_rate=0.005"].seen == 40
      Fork.close(fork)
    end

    test "the examples it changed, from the weights in the state" do
      rows = rows()
      x = Nx.tensor(for {x, _} <- rows, do: x)
      y = Nx.tensor(for {_, y} <- rows, do: [y])
      predict = fn w, x -> x |> Nx.dot(w) |> Nx.new_axis(1) end

      loop = loop("x", hyperparams: [learning_rate: 1.0e-4], params: &Nx.tensor(&1.w), epochs: 4)
      fork = Fork.start(loop)
      e = WhatIf.ask(fork, [learning_rate: 5.0e-3], at: 0, epochs: 2, seeds: 3)
      Loop.run(loop)
      WhatIf.await(fork, e.id, 10_000)
      ex = WhatIf.examples(fork, e.id, predict, x, y)
      assert ex.kind == :number and ex.n == 40
      assert ex.improved > 20 and ex.improved > 5 * ex.worsened
      Fork.close(fork)

      # Without params:, the function is given the state itself.
      loop = %{loop | params: nil}
      fork = Fork.start(loop)
      e = WhatIf.ask(fork, [learning_rate: 5.0e-3], at: 0, epochs: 2, seeds: 3)
      Loop.run(loop)
      WhatIf.await(fork, e.id, 10_000)
      of_state = fn state, x -> predict.(Nx.tensor(state.w), x) end
      assert WhatIf.examples(fork, e.id, of_state, x, y).improved == ex.improved
      Fork.close(fork)
    end

    test "the settings are those the training had when it branched" do
      Tycho.listen(:settings, fn _, meta ->
        if meta.run == "hy" and meta.type == :epoch and meta.epoch == 0,
          do: Control.change("hy", {:learning_rate, 0.5})
      end)

      loop = loop("hy", train: fn s, r -> {s, %{"loss" => r.hyperparams.learning_rate}} end)
      fork = Fork.start(loop)
      e = WhatIf.ask(fork, [learning_rate: 0.1], at: 2, epochs: 1, seeds: 2)
      Loop.run(loop)
      r = WhatIf.await(fork, e.id, 5_000)
      Tycho.stop(:settings)
      assert r.hyperparams == %{learning_rate: 0.5}
      # The placebo goes on with the learning rate the training had.
      assert List.last(r.curve).placebo.mean == 0.5 and List.last(r.curve).treatment.mean == 0.1
      Fork.close(fork)
    end

    test "a seed among the settings is the branch's" do
      test = self()

      train = fn s, run ->
        send(test, {:seed, run.name, run.hyperparams.seed})
        {s, %{"loss" => 1.0}}
      end

      loop = loop("sd", train: train, hyperparams: [seed: 42, a: 1])
      fork = Fork.start(loop)
      WhatIf.ask(fork, [a: 2], at: 0, epochs: 1, seeds: [7, 9])
      Loop.run(loop)
      WhatIf.await(fork, 1, 5_000)

      for r <- ["a=2", "placebo"], s <- [7, 9] do
        name = "sd › what if 1: #{r} · seed #{s}"
        assert_received {:seed, ^name, ^s}
      end

      assert_received {:seed, "sd", 42}
      Fork.close(fork)
    end

    test "a breakpoint asks it from the epoch of its finding" do
      loop =
        loop("bp", train: fn s, r -> {s, %{"loss" => if(r.epoch < 2, do: 1.0, else: :nan)}} end)

      fork = Fork.start(loop)

      pid =
        Tycho.Diagnosis.act(%{"nan" => [:break, {:what_if, fork, [learning_rate: 1.0e-3]}]},
          run: "bp"
        )

      listen(run: "bp")
      task = Task.async(fn -> Loop.run(loop) end)
      assert_receive {:change, "bp", _, %{change: :break}}, 5_000
      assert_receive {:change, "bp", _, %{change: :fork}}, 5_000
      r = WhatIf.await(fork, 1, 10_000)
      assert r.epoch == 2
      refute Task.yield(task, 50)
      Control.request("bp", :resume)
      Task.await(task)
      assert Process.alive?(pid)
      Tycho.stop({Tycho.Diagnosis, :act, "bp"})
      send(pid, :stop)
      Fork.close(fork)
    end
  end

  test "a search prunes it as any other training" do
    trial = fn c, run ->
      train = fn s, r -> {s, %{"loss" => c.x + 1 / (r.epoch + 1)}} end
      Loop.run(loop(run, train: train, epochs: 9, hyperparams: c))
      nil
    end

    r =
      Tycho.Search.run([x: {0.0, 10.0}], trial,
        trials: 10,
        metric: "loss",
        prune: :median
      )

    statuses = Enum.frequencies_by(r.trials, & &1.status)
    assert statuses[:completed] >= 4 and statuses[:pruned] >= 1
    for t <- r.trials, t.status == :pruned, do: assert(t.epochs < 9)
    for t <- r.trials, t.status == :completed, do: assert(t.epochs == 9)
  end

  test "asked from the widgets while it trains" do
    loop = loop("live", train: epoch(rows(), slow: 20), epochs: 1000)
    fork = Fork.start(loop)
    what_if = Tycho.Kino.WhatIf.new(fork, changes: [[learning_rate: 0.03]])
    forks = Tycho.Kino.Fork.new(fork, variants: [[[learning_rate: 0.001]]])
    connect(what_if, nil, 5_000)
    connect(forks, nil, 5_000)
    task = Task.async(fn -> Loop.run(loop) end)

    push_event(what_if, "ask", %{"change" => 0, "epochs" => 1, "seeds" => 2})
    push_event(forks, "fork", %{"set" => 0, "from" => "live"})
    # What it does not have does nothing, and the widgets go on.
    push_event(forks, "fork", %{"set" => 0, "from" => "nobody"})
    push_event(forks, "fork", %{"set" => 7, "from" => "live"})

    e = eventually(fn -> List.first(WhatIf.experiments(fork)) end)
    assert WhatIf.await(fork, e.id, 10_000).n == 2
    push_event(what_if, "continue", %{"id" => e.id})

    names = ["live › learning_rate=0.001", "live › learning_rate=0.03"]

    eventually(fn ->
      names -- Enum.map(Fork.branches(fork), & &1.name) == []
    end)

    push_event(forks, "stop", %{"name" => "live"})
    assert Task.await(task, 10_000).seen < 1000
    push_event(forks, "keep", %{"name" => List.last(names)})
    status = fn name -> Enum.find(Fork.branches(fork), &(&1.name == name)).status end
    eventually(fn -> status.(hd(names)) == :halted end)
    assert status.("live") == :halted and status.(List.last(names)) == :running
    push_event(forks, "stop", %{"name" => List.last(names)})
    states = Fork.await(fork, 20_000)
    for n <- names, do: assert(states[n].seen < 1000)
    Fork.close(fork)
  end

  defp eventually(fun, tries \\ 200) do
    cond do
      found = fun.() -> found
      tries == 0 -> flunk("it did not happen")
      true -> Process.sleep(25) && eventually(fun, tries - 1)
    end
  end

  test "two branches are compared example by example" do
    x = Nx.tensor(for {x, _} <- rows(), do: x)
    y = Nx.tensor(for {_, y} <- rows(), do: [y])
    predict = fn s, x -> x |> Nx.dot(Nx.tensor(s.w)) |> Nx.new_axis(1) end
    loop = loop("vs", hyperparams: [learning_rate: 1.0e-3], epochs: 4)
    fork = Fork.start(loop)
    Fork.fork(fork, [[name: "fast", learning_rate: 0.02]], at: 0)
    final = Loop.run(loop)
    %{"fast" => fast} = Fork.await(fork, 10_000)
    v = Tycho.Versus.models([slow: {predict, final}, fast: {predict, fast}], x, y, limit: 3)
    assert v.better == "fast" and v.diff < 0
    Fork.close(fork)
  end

  test "the widgets read its forks" do
    loop = loop("kino", epochs: 4)
    fork = Fork.start(loop)
    Fork.fork(fork, [[learning_rate: 0.1]], at: 1)
    WhatIf.ask(fork, [learning_rate: 0.1], at: 1, epochs: 1, seeds: 2)
    Loop.run(loop)
    Fork.await(fork, 10_000)

    payload =
      Tycho.Kino.Fork.payload(%{fork: fork, metric: nil, variants: [[%{learning_rate: 1}]]})

    assert payload.alive and payload.variants == ["learning_rate=1"]
    assert Enum.map(payload.branches, & &1.name) == ["kino", "kino › learning_rate=0.1"]
    assert %Kino.JS.Live{} = Tycho.Kino.WhatIf.new(fork, changes: [[learning_rate: 0.3]])
    assert %Kino.JS.Live{} = Tycho.Kino.Fork.new(fork, variants: [[[learning_rate: 0.3]]])
    Fork.close(fork)
    # Of a fork that is gone, nothing is refused: the widget says it ended.
    assert %Kino.JS.Live{} = Tycho.Kino.Fork.new(fork, variants: [[[learning_rate: 0.3]]])
  end
end
