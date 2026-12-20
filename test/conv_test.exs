defmodule Tycho.ConvTest do
  use ExUnit.Case, async: true

  alias Tycho.{Conv, Image}

  defp model do
    Axon.input("x", shape: {nil, 8, 8, 1})
    |> Axon.conv(4, kernel_size: 3, padding: :same, activation: :relu)
    |> Axon.max_pool(kernel_size: 2)
    |> Axon.conv(3, kernel_size: 3, padding: :same)
    |> Axon.flatten()
    |> Axon.dense(2, activation: :softmax)
  end

  defp params(model) do
    {init, _} = Axon.build(model, seed: 0)
    init.(Nx.template({1, 8, 8, 1}, :f32), Axon.ModelState.empty())
  end

  test "image layouts: guessed, channels first, flat rows" do
    {x, _} = Nx.Random.uniform(Nx.Random.key(1), shape: {3, 4, 5, 1})
    img = Image.encode(x)
    assert {img.w, img.h, img.c, length(img.data)} == {5, 4, 1, 3}
    assert img.data |> hd() |> Base.decode64!() |> byte_size() == 20

    assert Image.encode(Nx.transpose(x, axes: [0, 3, 1, 2])).data == img.data
    assert Image.encode(Nx.reshape(x, {3, 4, 5})).data == img.data
    assert Image.encode(Nx.reshape(x, {3, 20}), {4, 5}).data == img.data

    # A pixel that is not a number is drawn as the lowest, and changes no other.
    for odd <- [:nan, :infinity, :neg_infinity] do
      broken = Nx.tensor([[[0.0, odd, 2.0, 4.0]]], type: :f32)
      assert [data] = Image.encode(broken).data
      assert Base.decode64!(data) == <<0, 0, 128, 255>>
      nothing = Nx.broadcast(Nx.tensor(odd, type: :f32), {1, 1, 4})
      assert Image.encode(nothing).data == [Base.encode64(<<0, 0, 0, 0>>)]
    end

    # The darkest value of all of x is 0, the brightest 255.
    all = img.data |> Enum.map(&Base.decode64!/1) |> Enum.join() |> :binary.bin_to_list()
    assert Enum.min(all) == 0 and Enum.max(all) == 255

    assert_raise ArgumentError, ~r/image: \{h, w\}/, fn -> Image.layout(Nx.iota({3, 20})) end
    assert_raise ArgumentError, ~r/needs 12/, fn -> Image.layout(Nx.iota({3, 20}), {3, 4}) end
    assert Image.option(x, false) == nil
  end

  test "filters: signed bytes, filter by filter, scaled by the largest weight" do
    # kernel {kh, kw, in, out} = {1, 2, 1, 2}: filter 0 is [1, -2], filter 1 is [0.5, 4].
    kernel = Nx.tensor([[[[1.0, 0.5]], [[-2.0, 4.0]]]])
    f = Conv.filters(kernel)
    assert {f.kh, f.kw, f.in, f.out, f.scale} == {1, 2, 1, 2, 4.0}
    <<a::signed-8, b::signed-8, c::signed-8, d::signed-8>> = Base.decode64!(f.data)
    assert [a, b, c, d] == [32, -64, 16, 127]

    assert Conv.filters(Nx.broadcast(1.0, {3, 3, 20, 70})).shown_in == 16
    assert Conv.filters(Nx.broadcast(1.0, {3, 3, 20, 70})).shown_out == 64
  end

  test "filters: channels first and groups read as channels last" do
    {kernel, _} = Nx.Random.normal(Nx.Random.key(6), shape: {3, 2, 1, 4})
    first = Nx.transpose(kernel, axes: [3, 2, 0, 1])
    f = Conv.filters(kernel, groups: 2)
    assert Conv.filters(first, layout: :first, groups: 2) == f
    assert {f.kh, f.kw, f.in, f.out, f.groups} == {3, 2, 1, 4, 2}

    # The maps too: the same network written both ways draws the same pictures.
    last =
      Axon.input("x", shape: {nil, 6, 6, 2})
      |> Axon.conv(4, kernel_size: {3, 2}, feature_group_size: 2, name: "c")

    firsts =
      Axon.input("x", shape: {nil, 2, 6, 6})
      |> Axon.conv(4, kernel_size: {3, 2}, feature_group_size: 2, channels: :first, name: "c")

    {x, _} = Nx.Random.uniform(Nx.Random.key(7), shape: {2, 6, 6, 2})
    x_first = Nx.transpose(x, axes: [0, 3, 1, 2])
    bias = Nx.tensor([0.1, -0.2, 0.0, 0.3])

    [a] = Conv.map_layers(last, x)
    [b] = Conv.map_layers(firsts, x_first)
    assert {a.layout, b.layout} == {:last, :first}
    assert Map.delete(a, :layout) == Map.delete(b, :layout)
    assert {b.h, b.w, b.channels} == {4, 5, 4}

    [ma] = Conv.maps(last, [a]).(%{"c" => %{"kernel" => kernel, "bias" => bias}}, x[1..1])
    [mb] = Conv.maps(firsts, [b]).(%{"c" => %{"kernel" => first, "bias" => bias}}, x_first[1..1])
    assert ma == mb

    assert [%{name: "c", layout: :first, in_channels: 2, input: true}] =
             Conv.convolutions(firsts, x_first)

    one_d = Axon.input("x", shape: {nil, 8, 1}) |> Axon.conv(2, kernel_size: 3)
    assert Conv.convolutions(one_d, Nx.iota({3, 8, 1}, type: :f32)) == []
  end

  test "filters: the change and the sizes come from the weights, not from the pictures" do
    {kernel, key} = Nx.Random.normal(Nx.Random.key(8), shape: {3, 3, 20, 70})
    {step, _} = Nx.Random.normal(key, shape: {3, 3, 20, 70})
    # Far smaller than a step of the pictures: hardly a byte of them moves.
    since = Nx.subtract(kernel, Nx.multiply(step, 1.0e-4))
    f = Conv.filters(kernel, since: since)
    bytes = &(&1 |> Base.decode64!() |> :binary.bin_to_list())

    moved =
      Enum.zip(bytes.(f.data), bytes.(Conv.filters(since).data))
      |> Enum.count(fn {a, b} -> a != b end)

    assert moved < 0.01 * 64 * 16 * 9

    by_filter = &Nx.transpose(&1, axes: [3, 2, 0, 1])
    diff = by_filter.(Nx.subtract(kernel, since))
    shown = diff[[0..63, 0..15]] |> Nx.flatten()
    got = f.change |> Base.decode64!() |> Nx.from_binary(:s8) |> Nx.multiply(f.change_scale / 127)

    assert Nx.to_number(Nx.reduce_max(Nx.abs(Nx.subtract(got, shown)))) <=
             f.change_scale / 254 * 1.01

    # Over every input channel of the filter, also those not drawn.
    size = fn t -> t |> Nx.reshape({70, :auto}) |> Nx.pow(2) |> Nx.sum(axes: [1]) |> Nx.sqrt() end

    close = fn got, want ->
      Enum.zip(got, Nx.to_flat_list(want[0..63]))
      |> Enum.all?(fn {g, w} -> abs(g - w) <= 1.0e-5 * w end)
    end

    assert length(f.norms) == 64 and close.(f.norms, size.(by_filter.(kernel)))
    assert close.(f.changes, size.(diff))

    plain = Conv.filters(kernel)
    refute Map.has_key?(plain, :change)
    assert plain.norms == f.norms

    assert_raise ArgumentError, ~r/max_out: must be a positive integer, got: 0/, fn ->
      Conv.filters(kernel, max_out: 0)
    end

    assert_raise ArgumentError, ~r/the weights/, fn ->
      Conv.filters(Nx.put_slice(kernel, [0, 0, 0, 0], Nx.tensor([[[[:nan]]]])))
    end
  end

  test "layers, maps and their sources" do
    model = model()
    state = params(model)
    {x, _} = Nx.Random.uniform(Nx.Random.key(2), shape: {5, 8, 8, 1})

    assert Conv.filter_layers(model) == ["conv_0", "conv_1"]
    assert Conv.filter_layers(model, state) == ["conv_0", "conv_1"]

    layers = Conv.map_layers(model, x)
    # conv_0 is shown after its activation; conv_1 has none.
    assert Enum.map(layers, &{&1.name, &1.source, &1.h, &1.channels}) ==
             [
               {"relu_0", "conv_0", 8, 4},
               {"max_pool_0", "conv_0", 4, 4},
               {"conv_1", "conv_1", 4, 3}
             ]

    [relu, _pool, conv] = Conv.maps(model, layers, max_channels: 3).(state, x[0..0])
    assert relu.shown == 3 and relu.channels == 4 and relu.lo >= 0
    assert relu.data |> Base.decode64!() |> byte_size() == 3 * 8 * 8
    # A signed map is centered on 0.
    if conv.lo < 0, do: assert(conv.lo == -conv.hi)

    # Also when every value is negative: none of them falls in the positive half.
    below =
      Axon.ModelState.update(state, %{
        "conv_1" => %{
          "kernel" => Nx.broadcast(0.0, {3, 3, 4, 3}),
          "bias" => Nx.tensor([-1.0, -0.5, -2.0])
        }
      })

    [_, _, conv] = Conv.maps(model, layers).(below, x[0..0])
    assert {conv.lo, conv.hi} == {-2.0, 2.0}
    assert conv.data |> Base.decode64!() |> :binary.bin_to_list() |> Enum.all?(&(&1 < 128))
  end
end

defmodule Tycho.Kino.ConvTest do
  use ExUnit.Case, async: false

  import Kino.Test

  setup :configure_livebook_bridge

  test "sends the filters of each epoch and the maps on request" do
    model =
      Axon.input("x", shape: {nil, 6, 6, 1})
      |> Axon.conv(2, kernel_size: 3, activation: :relu)
      |> Axon.flatten()
      |> Axon.dense(3, activation: :softmax)

    {init, _} = Axon.build(model, seed: 0)
    state = init.(Nx.template({1, 6, 6, 1}, :f32), Axon.ModelState.empty())
    {x, _} = Nx.Random.uniform(Nx.Random.key(3), shape: {20, 6, 6, 1})
    y = Nx.iota({20}) |> Nx.remainder(3)

    widget =
      Tycho.Kino.Conv.new(model, x,
        y: y,
        examples: 4,
        classes: ~w(a b c),
        id: :conv_widget_test
      )

    data = connect(widget)
    assert data.indices == [0, 6, 13, 19]
    assert data.labels == [0, 0, 1, 1]
    assert data.images.w == 6 and length(data.images.data) == 4
    assert [%{name: "relu_0", source: "conv_0", h: 4, channels: 2}] = data.maps
    assert data.snapshots == []

    Tycho.emit(%{}, %{type: :start, epoch: 0, params: state.data})
    Tycho.emit(%{}, %{type: :epoch, epoch: 0, params: state.data})

    assert_broadcast_event(widget, "snapshots", %{added: [start, first], kept: [0, 1]}, 2000)
    assert start.start and first.epoch == 0
    assert [%{name: "conv_0", kh: 3, out: 2}] = first.filters

    push_event(widget, "maps", %{"example" => 2, "key" => 1})
    assert_send_event(widget, "maps", %{example: 2, key: 1, layers: [map], probs: probs}, 2000)
    assert map.name == "relu_0" and length(probs) == 3

    data = connect(widget)
    assert length(data.snapshots) == 2

    Tycho.stop(:conv_widget_test)
  end

  test "image-shaped inputs give pictures in Examples, Confusion and Embeddings" do
    model =
      Axon.input("x", shape: {nil, 4, 4, 1})
      |> Axon.flatten()
      |> Axon.dense(3, activation: :softmax)

    {x, _} = Nx.Random.uniform(Nx.Random.key(4), shape: {9, 4, 4, 1})
    y = Nx.iota({9}) |> Nx.remainder(3)

    examples = connect(Tycho.Kino.Examples.new(model, x, y, id: :conv_examples_test))
    assert examples.images.w == 4 and length(examples.images.data) == 9

    confusion = connect(Tycho.Kino.Confusion.new(model, x, y, id: :conv_confusion_test))
    assert length(confusion.opts.images.data) == 9

    embeddings = connect(Tycho.Kino.Embeddings.new(model, x, y, id: :conv_embeddings_test))
    assert embeddings.images.h == 4

    # Flat rows: only when asked, with the layout.
    flat = Nx.reshape(x, {9, 16})
    dense = Axon.input("x", shape: {nil, 16}) |> Axon.dense(3, activation: :softmax)
    assert connect(Tycho.Kino.Examples.new(dense, flat, y, id: :conv_flat_test)).images == nil

    assert connect(Tycho.Kino.Examples.new(dense, flat, y, image: {4, 4}, id: :conv_flat_test)).images.data ==
             examples.images.data

    for id <- [:conv_examples_test, :conv_confusion_test, :conv_embeddings_test, :conv_flat_test],
        do: Tycho.stop(id)
  end

  test "refuses a model with no convolution" do
    model = Axon.input("x", shape: {nil, 4}) |> Axon.dense(2)

    assert_raise ArgumentError, ~r/no convolution/, fn ->
      Tycho.Kino.Conv.new(model, Nx.iota({3, 4}, type: :f32), image: {2, 2})
    end
  end
end

defmodule Tycho.Kino.ConvStatesTest do
  use ExUnit.Case, async: false

  import Kino.Test

  setup :configure_livebook_bridge

  alias Tycho.Kino.Conv

  setup do
    model =
      Axon.input("x", shape: {nil, 6, 6, 1})
      |> Axon.conv(2, kernel_size: 3, activation: :relu)
      |> Axon.flatten()
      |> Axon.dense(3, activation: :softmax)

    {x, _} = Nx.Random.uniform(Nx.Random.key(9), shape: {12, 6, 6, 1})
    on_exit(fn -> Tycho.stop(:conv_states) end)
    %{model: model, x: x, params: params(model, {1, 6, 6, 1})}
  end

  defp params(model, shape) do
    {init, _} = Axon.build(model, seed: 0)
    init.(Nx.template(shape, :f32), Axon.ModelState.empty()).data
  end

  defp epoch(run, e, params),
    do: Tycho.emit(%{}, %{type: :epoch, run: run, epoch: e, params: params})

  defp new(c, opts \\ []), do: Conv.new(c.model, c.x, [id: :conv_states] ++ opts)

  defp page(widget) do
    Process.sleep(300)
    :sys.get_state(widget.pid, 30_000)
    connect(widget, nil, 30_000)
  end

  defp epochs(page), do: Enum.map(page.snapshots, &if(&1.start, do: :start, else: &1.epoch))

  defp maps(widget, example, key) do
    push_event(widget, "maps", %{"example" => example, "key" => key})
    assert_send_event(widget, "maps", answer, 5000)
    answer
  end

  test "one training at a time, and one that goes on keeps the epochs before", c do
    widget = new(c)
    epoch("a", 0, c.params)
    page(widget)
    Task.await(Task.async(fn -> epoch("b", 0, c.params) end))
    epoch("a", 1, c.params)
    epoch("a", 2, c.params)
    got = page(widget)
    assert epochs(got) == [0, 1, 2]
    assert got.left =~ "b trains at the same time as a"

    Tycho.emit(%{}, %{type: :done, run: "a"})
    Tycho.emit(%{}, %{type: :start, run: "a", epoch: 2, params: c.params})
    assert_broadcast_event(widget, "reset", %{before: 2}, 2000)
    epoch("a", 2, c.params)
    epoch("a", 3, c.params)
    assert epochs(page(widget)) == [0, 1, 2, 3]

    # Another, from its start: the change is measured from its own first weights.
    Tycho.emit(%{}, %{type: :done, run: "a"})
    moved = put_in(c.params, ["conv_0", "kernel"], Nx.add(c.params["conv_0"]["kernel"], 0.5))
    Tycho.emit(%{}, %{type: :start, run: "b", params: moved})
    epoch("b", 0, moved)
    got = page(widget)
    assert epochs(got) == [:start, 0]
    assert got.left == nil
    assert [%{changes: [+0.0, +0.0]}] = List.last(got.snapshots).filters
  end

  test "no weights, and those of another model", c do
    widget = new(c)
    epoch("r", 0, nil)
    assert page(widget).nothing =~ "sends no weights"

    wide =
      Axon.input("x", shape: {nil, 6, 6, 1})
      |> Axon.conv(3, kernel_size: 3, activation: :relu)
      |> Axon.flatten()
      |> Axon.dense(3, activation: :softmax)

    epoch("r", 1, params(wide, {1, 6, 6, 1}))
    got = page(widget)
    assert got.nothing =~ "not those of the model given here: its conv_0 has a"
    assert got.snapshots == []

    epoch("r", 2, c.params)
    got = page(widget)
    assert {got.nothing, epochs(got)} == {nil, [2]}
  end

  test "weights, rows and predictions that are not numbers each say so", c do
    x = Nx.indexed_put(c.x, Nx.tensor([[11, 2, 2, 0]]), Nx.tensor([:nan]))
    widget = new(%{c | x: x}, examples: 12)
    epoch("r", 0, c.params)
    nan = &Nx.broadcast(Nx.tensor(:nan), &1)
    epoch("r", 1, put_in(c.params, ["conv_0", "kernel"], nan.({3, 3, 1, 2})))
    got = page(widget)
    assert got.error =~ "At epoch 2, the weights of conv_0 are not all numbers"
    assert epochs(got) == [0]

    epoch("r", 2, put_in(c.params, ["dense_0", "kernel"], nan.({32, 3})))
    got = page(widget)
    assert got.error == nil and epochs(got) == [0, 2]
    [_, last] = got.snapshots

    answer = maps(widget, 0, last.key)
    assert [%{name: "relu_0"}] = answer.layers
    assert answer.probs == nil
    assert answer.note =~ "At epoch 3, the probabilities are not all numbers"

    answer = maps(widget, 11, hd(got.snapshots).key)
    assert {answer.layers, answer.probs} == {[], nil}
    assert answer.note == "Row 11 of x has a NaN or an infinite: it has no maps."
    assert maps(widget, 3, hd(got.snapshots).key).note == nil
  end

  test "channels first: filters of {out, in, kh, kw}, in groups", c do
    model =
      Axon.input("x", shape: {nil, 2, 6, 6})
      |> Axon.conv(4, kernel_size: {3, 2}, channels: :first, feature_group_size: 2)
      |> Axon.flatten()
      |> Axon.dense(3, activation: :softmax)

    x = Nx.transpose(Nx.concatenate([c.x, c.x], axis: 3), axes: [0, 3, 1, 2])

    assert_raise ArgumentError, ~r/1 or 3 channels.*or image: false/, fn ->
      Conv.new(model, x, id: :conv_states)
    end

    widget = Conv.new(model, x, image: false, id: :conv_states)
    assert [%{name: "conv_0", h: 4, w: 5, channels: 4}] = page(widget).maps
    epoch("r", 0, params(model, {1, 2, 6, 6}))
    [snap] = page(widget).snapshots
    assert [%{out: 4, in: 1, kh: 3, kw: 2, groups: 2, input: true}] = snap.filters
    assert [%{h: 4, w: 5, channels: 4}] = maps(widget, 0, snap.key).layers
  end

  test "options and labels are checked when the widget is made", c do
    for {key, bad} <- [examples: 0, max_filters: 0, max_channels: -1, max_maps: 1.5, keep: 0] do
      assert_raise ArgumentError, ~r/#{key}: must be a positive integer/, fn ->
        new(c, [{key, bad}])
      end
    end

    y = Nx.iota({12}) |> Nx.remainder(3)
    assert_raise ArgumentError, ~r/a label is 4/, fn -> new(c, y: Nx.add(y, 2)) end
    assert_raise ArgumentError, ~r/class/, fn -> new(c, y: y, classes: ~w(a b)) end
    assert_raise ArgumentError, ~r/classes/, fn -> new(c, y: y, classes: "abc") end

    for {shape, x} <- [{{nil, 8, 1}, {3, 8, 1}}, {{nil, 4, 4, 4, 1}, {3, 4, 4, 4, 1}}] do
      model = Axon.input("x", shape: shape) |> Axon.conv(2, kernel_size: 3, padding: :same)

      assert_raise ArgumentError, ~r/draws 2D convolutions/, fn ->
        Conv.new(model, Nx.iota(x, type: :f32), image: false)
      end
    end
  end
end
