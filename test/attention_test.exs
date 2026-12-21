defmodule Tycho.AttentionTest do
  use ExUnit.Case, async: true

  alias Tycho.Attention

  defp softmax(t), do: Nx.divide(Nx.exp(t), Nx.sum(Nx.exp(t), axes: [-1], keep_axes: true))

  defp random(shape, seed) do
    {t, _} = Nx.Random.normal(Nx.Random.key(seed), shape: shape)
    softmax(t)
  end

  test "normalizes the usual shapes to {layers, heads, q, k}" do
    per_layer = {random({2, 3, 5, 5}, 1), random({2, 3, 5, 5}, 2)}
    a = Attention.normalize(per_layer)
    assert Nx.shape(a) == {2, 3, 5, 5}
    assert a[1][2] == per_layer |> elem(1) |> then(& &1[0][2])

    # A Bumblebee output, the second row of the batch, padding cut off.
    b = Attention.normalize(%{attentions: per_layer}, example: 1, length: 3)
    assert Nx.shape(b) == {2, 3, 3, 3}
    assert b[0][0] == elem(per_layer, 0)[1][0][0..2][[.., 0..2]]

    assert Nx.shape(Attention.normalize(random({4, 4}, 3))) == {1, 1, 4, 4}
    assert Nx.shape(Attention.normalize(random({2, 4, 4}, 3))) == {1, 2, 4, 4}
    assert Nx.shape(Attention.normalize(random({3, 2, 4, 4}, 3))) == {3, 2, 4, 4}
    assert Nx.shape(Attention.normalize(random({3, 2, 4, 4}, 3), batch: true)) == {1, 2, 4, 4}

    assert Nx.shape(Attention.normalize(%{b: random({1, 2, 4, 4}, 4), a: random({2, 4, 4}, 5)})) ==
             {2, 2, 4, 4}

    assert_raise ArgumentError, ~r/out of range/, fn ->
      Attention.normalize([random({1, 2, 4, 4}, 1)], example: 3)
    end

    assert_raise ArgumentError, fn -> Attention.normalize(:nope) end

    # A Bumblebee output when output_attentions was not asked for.
    assert_raise ArgumentError, ~r/global_layer_options: \[output_attentions: true\]/, fn ->
      Attention.normalize(%{attentions: %Axon.None{}})
    end
  end

  test "rollout: rows add up to 1, and one layer of identity is the identity" do
    a = random({3, 2, 6, 6}, 7)
    r = Attention.rollout(a)
    assert Nx.shape(r) == {6, 6}
    for s <- Nx.to_flat_list(Nx.sum(r, axes: [1])), do: assert_in_delta(s, 1.0, 1.0e-5)

    eye = Nx.eye(4) |> Nx.broadcast({1, 2, 4, 4})

    assert Attention.rollout(eye)
           |> Nx.subtract(Nx.eye(4))
           |> Nx.abs()
           |> Nx.reduce_max()
           |> Nx.to_number() < 1.0e-6

    # Two layers that each attend to the previous position: two steps back, half via the residual.
    shift = Nx.tensor([[1, 0, 0], [1, 0, 0], [0, 1, 0]], type: :f32) |> Nx.broadcast({2, 1, 3, 3})
    assert Attention.rollout(shift)[2] |> Nx.to_flat_list() == [0.25, 0.5, 0.25]
  end
end

defmodule Tycho.Kino.AttentionTest do
  use ExUnit.Case, async: false
  import Kino.Test

  setup :configure_livebook_bridge

  defp decode(%{data: data, max: max}),
    do: data |> Base.decode64!() |> :binary.bin_to_list() |> Enum.map(&(&1 / 255 * max))

  test "weights you already have: every head, the means and the rollout" do
    {raw, _} = Nx.Random.uniform(Nx.Random.key(0), shape: {2, 2, 5, 5})
    a = Nx.divide(raw, Nx.sum(raw, axes: [-1], keep_axes: true))
    layers = {a[0] |> Nx.new_axis(0), a[1] |> Nx.new_axis(0)}

    widget = Tycho.Kino.Attention.new(layers, tokens: ~w(the cat sat on it))
    data = connect(widget)
    assert data.tokens == [~w(the cat sat on it)]
    assert [%{key: 0}] = data.epochs

    push_event(widget, "view", %{"example" => 0, "key" => 0})
    assert_receive {:event, "maps", %{layers: 2, heads: 2, q: 5, k: 5} = maps, _}, 2_000

    values = decode(Enum.at(Enum.at(maps.maps, 1), 0))
    expected = Nx.to_flat_list(a[1][0])
    for {v, e} <- Enum.zip(values, expected), do: assert_in_delta(v, e, 0.005)
    assert length(maps.means) == 2
    assert maps.rollout
  end

  test "padding beyond the tokens is cut off; one example per token list" do
    {raw, _} = Nx.Random.uniform(Nx.Random.key(1), shape: {2, 1, 6, 6})
    widget = Tycho.Kino.Attention.new([raw], tokens: [~w(a b c), ~w(d e f g h)])
    connect(widget)

    push_event(widget, "view", %{"example" => 1, "key" => 0})
    assert_receive {:event, "maps", %{example: 1, q: 5, k: 5, layers: 1}, _}, 2_000

    assert_raise ArgumentError, fn ->
      Tycho.Kino.Attention.new(Axon.input("x"), tokens: ~w(a))
    end
  end

  test "live: a model whose output is its attention weights, at any epoch" do
    x = Axon.input("x", shape: {nil, 4, 3})
    q = Axon.dense(x, 3, name: "q")
    k = Axon.dense(x, 3, name: "k")

    weights =
      Axon.layer(
        fn q, k, _ ->
          s = Nx.dot(q, [2], [0], k, [2], [0])
          e = Nx.exp(Nx.subtract(s, Nx.reduce_max(s, axes: [-1], keep_axes: true)))
          e |> Nx.divide(Nx.sum(e, axes: [-1], keep_axes: true)) |> Nx.new_axis(1)
        end,
        [q, k],
        name: "weights"
      )

    {init, _} = Axon.build(weights, seed: 0)
    params = init.(Nx.template({1, 4, 3}, :f32), Axon.ModelState.empty())
    {input, _} = Nx.Random.normal(Nx.Random.key(2), shape: {3, 4, 3})

    widget =
      Tycho.Kino.Attention.new(weights, input,
        tokens: [~w(a b c d), ~w(e f g h), ~w(i j k l)],
        id: :attn_live
      )

    data = connect(widget)
    assert data.live and data.epochs == []

    Tycho.emit(%{}, %{type: :start, params: params})
    assert_broadcast_event(widget, "epochs", %{reset: true, epochs: []})
    assert_broadcast_event(widget, "epochs", %{reset: false, epochs: [%{key: key}]})

    push_event(widget, "view", %{"example" => 2, "key" => key})
    assert_receive {:event, "maps", %{example: 2, layers: 1, heads: 1, q: 4} = maps, _}, 5_000

    rows = maps.maps |> hd() |> hd() |> decode() |> Enum.chunk_every(4)
    for r <- rows, do: assert_in_delta(Enum.sum(r), 1.0, 0.02)
  end
end

defmodule Tycho.AttentionChecksTest do
  use ExUnit.Case, async: true

  alias Tycho.Attention

  test "layers by name in the order of their numbers; a batch of layers; options and shapes" do
    a = Nx.broadcast(0.25, {1, 1, 4, 4})
    layers = for i <- [1, 2, 10, 11], into: %{}, do: {"layer_#{i}", Nx.multiply(a, i)}

    assert Attention.normalize(layers)[[.., 0, 0, 0]] |> Nx.to_flat_list() == [
             0.25,
             0.5,
             2.5,
             2.75
           ]

    # {layers, batch, heads, q, k}
    t = Nx.iota({2, 3, 1, 2, 2}, type: :f32)
    assert Attention.normalize(t, example: 2)[[.., 0, 0, 0]] |> Nx.to_flat_list() == [8.0, 20.0]

    assert_raise ArgumentError, ~r/out of range: the batch has 3/, fn ->
      Attention.normalize(t, example: 3)
    end

    for {opts, message} <- [
          {[example: -1], ~r/example: must be a non-negative integer/},
          {[example: 1.5], ~r/example: must be a non-negative integer/},
          {[length: 0], ~r/length: must be a positive integer/}
        ] do
      assert_raise ArgumentError, message, fn -> Attention.normalize(a, opts) end
    end

    assert_raise ArgumentError, ~r/layer 1 has \{1, 4, 4\} and layer 2 \{1, 3, 3\}/, fn ->
      Attention.normalize([a[0], Nx.broadcast(0.3, {1, 3, 3})])
    end
  end
end

defmodule Tycho.Kino.AttentionStatesTest do
  use ExUnit.Case, async: false

  import Kino.Test

  setup :configure_livebook_bridge

  alias Tycho.Kino.Attention

  # Two queries (the first positions) over four keys.
  setup do
    x = Axon.input("x", shape: {nil, 4, 3})
    q = x |> Axon.nx(& &1[[.., 0..1, ..]]) |> Axon.dense(3, name: "q")
    k = Axon.dense(x, 3, name: "k")

    model =
      Axon.layer(
        fn q, k, _ ->
          s = Nx.dot(q, [2], [0], k, [2], [0])
          e = Nx.exp(Nx.subtract(s, Nx.reduce_max(s, axes: [-1], keep_axes: true)))
          e |> Nx.divide(Nx.sum(e, axes: [-1], keep_axes: true)) |> Nx.new_axis(1)
        end,
        [q, k],
        name: "weights"
      )

    {input, _} = Nx.Random.normal(Nx.Random.key(2), shape: {3, 4, 3})
    on_exit(fn -> Tycho.stop(:attn_states) end)
    %{model: model, x: input, params: params(model, 3)}
  end

  defp params(model, width) do
    {init, _} = Axon.build(model, seed: 0)
    init.(Nx.template({1, 4, width}, :f32), Axon.ModelState.empty()).data
  end

  defp epoch(run, e, params),
    do: Tycho.emit(%{}, %{type: :epoch, run: run, epoch: e, params: params})

  defp new(c, opts \\ []), do: Attention.new(c.model, c.x, [id: :attn_states] ++ opts)

  defp page(widget) do
    Process.sleep(300)
    :sys.get_state(widget.pid, 30_000)
    connect(widget, nil, 30_000)
  end

  defp epochs(page), do: Enum.map(page.epochs, &(&1.epoch || :start))

  defp view(widget, example, key) do
    push_event(widget, "view", %{"example" => example, "key" => key})

    receive do
      {:event, "maps", r, _} -> {:ok, r}
      {:event, "error", %{message: m}, _} -> {:error, m}
    after
      5000 -> flunk("no answer")
    end
  end

  test "one training at a time, and one that goes on keeps the epochs before", c do
    widget = new(c)
    epoch("a", 0, c.params)
    page(widget)
    Task.await(Task.async(fn -> epoch("b", 0, c.params) end))
    epoch("a", 1, c.params)
    got = page(widget)
    assert epochs(got) == [0, 1]
    assert got.left =~ "b trains at the same time as a"

    Tycho.emit(%{}, %{type: :done, run: "a"})
    Tycho.emit(%{}, %{type: :start, run: "a", epoch: 2, params: c.params})
    epoch("a", 2, c.params)
    assert epochs(page(widget)) == [0, 1, 2]

    Tycho.emit(%{}, %{type: :done, run: "a"})
    Tycho.emit(%{}, %{type: :start, run: "b", params: c.params})
    got = page(widget)
    assert epochs(got) == [:start] and got.left == nil
  end

  test "no weights, and those of another model", c do
    widget = new(c)
    epoch("r", 0, nil)
    got = page(widget)
    assert got.epochs == [] and got.nothing =~ "sends no weights"

    Tycho.emit(%{}, %{type: :start, run: "w", params: params(c.model, 5)})
    got = page(widget)
    assert got.epochs == [] and got.nothing =~ "not those of the model given here"

    epoch("w", 0, c.params)
    got = page(widget)
    assert epochs(got) == [0] and got.nothing == nil
  end

  test "keys beyond the query tokens stay; what cannot be shown says why and when", c do
    widget = new(c, tokens: [~w(a b), ~w(c d), ~w(e f)], keys: [~w(k0 k1 k2 k3), ~w(l0 l1 l2)])
    epoch("r", 0, c.params)
    nan = put_in(c.params, ["q", "kernel"], Nx.multiply(c.params["q"]["kernel"], :nan))
    epoch("r", 1, nan)
    [k0, k1] = widget |> page() |> Map.get(:epochs) |> Enum.map(& &1.key)

    assert {:ok, %{q: 2, k: 4, sums: [lo, hi], negative: false}} = view(widget, 0, k0)
    assert_in_delta lo, 1.0, 1.0e-5
    assert_in_delta hi, 1.0, 1.0e-5

    # Keys cut to three: the rows no longer add up to 1.
    assert {:ok, %{q: 2, k: 3, sums: [_, hi]}} = view(widget, 1, k0)
    assert hi < 0.999

    assert {:error, "At epoch 2: the weights are not all numbers" <> _} = view(widget, 0, k1)
    assert {:error, "At epoch 1: there is no example 3"} = view(widget, 3, k0)
  end

  test "labels, rows, options and NaN said when the widget is made", c do
    a = Nx.broadcast(0.25, {1, 1, 4, 4})

    for {opts, message} <- [
          {[tokens: ~w(a b c d e)], ~r/tokens: 5 for 4 positions/},
          {[keys: ~w(a b c d e)], ~r/keys: 5 for 4 keys/},
          {[tokens: "a b c d"], ~r/tokens: must be a list of labels/},
          {[keep: 0], ~r/keep: must be a positive integer/}
        ] do
      assert_raise ArgumentError, message, fn -> Attention.new(a, opts) end
    end

    assert_raise ArgumentError, ~r/attention weights are not all numbers/, fn ->
      Attention.new(Nx.put_slice(a, [0, 0, 0, 0], Nx.tensor([[[[:nan]]]])))
    end

    assert_raise ArgumentError, ~r/tokens: 4 lists, and x has 3 rows/, fn ->
      new(c, tokens: List.duplicate(~w(a b), 4))
    end

    # Self-attention: the padding goes from the keys too.
    widget = Attention.new(a, tokens: ~w(a b c))
    connect(widget)
    assert {:ok, %{q: 3, k: 3, sums: [s, s]}} = view(widget, 0, 0)
    assert_in_delta s, 0.75, 1.0e-6
  end
end
