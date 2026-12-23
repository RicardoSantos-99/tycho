defmodule Tycho.InputsTest do
  # A model with several inputs, in the widgets that look inside its layers: what they show
  # is what they show of the same network on one tensor.
  use ExUnit.Case, async: false

  import Kino.Test

  alias Tycho.{Activations, Conv, Embeddings, Inputs}

  setup :configure_livebook_bridge

  # The taste of a user and of a film, and what is known of the film, next to each other.
  defp net(user, film, about) do
    Axon.concatenate([
      user |> Axon.embedding(6, 3, name: "person") |> Axon.flatten(),
      film |> Axon.embedding(5, 3, name: "taste") |> Axon.flatten(),
      about |> Axon.dense(4, name: "facts") |> Axon.relu(name: "facts_on")
    ])
    |> Axon.dense(5, name: "mix", activation: :tanh)
    |> Axon.dense(1, name: "rating")
  end

  defp several do
    net(
      Axon.input("user", shape: {nil, 1}),
      Axon.input("film", shape: {nil, 1}),
      Axon.input("about", shape: {nil, 3})
    )
  end

  defp together do
    all = Axon.input("all", shape: {nil, 5})
    part = fn columns, type -> Axon.nx(all, &Nx.as_type(&1[[.., columns]], type)) end
    net(part.(0..0, :s64), part.(1..1, :s64), part.(2..4, :f32))
  end

  defp rows(n) do
    {about, _} = Nx.Random.normal(Nx.Random.key(1), shape: {n, 3})
    ids = Nx.iota({n, 1})
    x = %{"user" => Nx.remainder(ids, 6), "film" => Nx.remainder(ids, 5), "about" => about}
    {x, Nx.concatenate([x["user"], x["film"], about], axis: 1)}
  end

  defp params(model, x) do
    {init, _} = Axon.build(model, seed: 0)
    init.(Tycho.Predict.template(x), Axon.ModelState.empty())
  end

  defp same!(a, b), do: assert(Nx.to_number(Nx.all_close(a, b, atol: 1.0e-6)) == 1)

  test "the layers and what they give are those of the same network on one tensor" do
    {x, all} = rows(40)
    state = params(several(), x)

    layers = Embeddings.layers(several(), x)
    names = Enum.map(layers, & &1.name)

    # (A layer of one number has nothing to project: nor do the user and the film.)
    assert ["about (input)" | inner] = names
    for name <- ~w(person taste facts_on tanh_0), do: assert(name in inner)

    given = Embeddings.activations(several(), names).(state, x)
    one = Embeddings.activations(together(), inner).(state, all)
    assert Enum.sort(Map.keys(given)) == Enum.sort(names)
    for name <- inner, do: same!(given[name], one[name])
    same!(given["about (input)"], x["about"])
  end

  test "dead and saturated units, of whatever batches" do
    {x, all} = rows(2500)
    state = params(several(), x)

    # One unit off for good, another at its end.
    state =
      Axon.ModelState.update(state, %{
        "facts" => %{state.data["facts"] | "bias" => Nx.tensor([-100.0, 0.0, 0.0, 0.0])},
        "mix" => %{state.data["mix"] | "bias" => Nx.tensor([0.0, 100.0, 0.0, 0.0, 0.0])}
      })

    {layers, measure} = Activations.graph(several(), x)
    summary = layers |> Enum.map(& &1.name) |> Enum.zip(measure.(state, x)) |> Map.new()
    assert %{units: 4, dead: [0], rows: 2500, activation: "relu"} = summary["facts"]
    assert %{units: 5, saturated: [1], activation: "tanh"} = summary["mix"]
    assert %{units: 1, activation: nil} = summary["rating"]

    {_, one} = Activations.graph(together(), all)

    for {a, b} <- Enum.zip(measure.(state, x), one.(state, all)) do
      assert {a.units, a.dead, a.saturated} == {b.units, b.dead, b.saturated}
      assert_in_delta a.lo, b.lo, 1.0e-5
      assert_in_delta a.hi, b.hi, 1.0e-5
    end

    # And those counted by hand.
    out = Embeddings.activations(several(), ["facts_on"]).(state, x)["facts_on"]
    assert_in_delta summary["facts"].hi, Nx.to_number(Nx.reduce_max(out)), 1.0e-5
  end

  test "the answers, in batches" do
    {x, all} = rows(2500)
    state = params(several(), x)

    same!(
      Tycho.Predict.run(several()).(state, x),
      Tycho.Predict.run(together()).(state, all)
    )
  end

  test "what is wrong with the map is said by name" do
    {x, all} = rows(8)
    model = several()

    for {given, says} <- [
          {Map.delete(x, "film"), ~r/takes "about", .* no "film" \(it has "about", "user"\)/},
          {%{x | "film" => x["film"][0..5]}, ~r/8 rows .*6/s},
          {%{x | "about" => x["user"]},
           ~r/"about" must have shape \{:samples, 3\}, got: \{8, 1\}/},
          {%{x | "about" => "a"}, ~r/"about" must be a tensor/},
          {all, ~r/3 inputs \(.*"user".*\): give a map/}
        ],
        name <- ["x", "inputs:"] do
      error =
        assert_raise(ArgumentError, says, fn ->
          case name do
            "x" -> Tycho.Kino.Embeddings.new(model, given, Nx.iota({8}), id: :inputs_wrong)
            _ -> Tycho.Kino.Histograms.new(model, inputs: given, id: :inputs_wrong)
          end
        end)

      assert String.starts_with?(error.message, String.trim_trailing(name, ":") <> ":")
      refute error.message =~ "::"
    end

    # One the model does not take is left out, as Axon does; that of one input is its tensor.
    assert Inputs.inputs!(Map.put(x, "date", all), model, "x") == x
    one = Axon.input("a", shape: {nil, 5}) |> Axon.dense(2)
    assert Inputs.inputs!(%{"a" => all}, one, "x") == all
    chain = Tycho.Topology.from(one)
    assert Inputs.inputs!(%{"a" => all}, chain, "x") == all

    assert_raise ArgumentError, ~r/one input, got a map of 3/, fn ->
      Inputs.inputs!(x, chain, "x")
    end

    # An input that may be missing.
    extra = Axon.input("extra", shape: {nil, 5}, optional: true)

    optional =
      Axon.layer(fn a, _b, _opts -> a end, [
        Axon.input("a", shape: {nil, 5}),
        Axon.optional(extra)
      ])

    assert Inputs.inputs!(%{"a" => all}, optional, "x") == %{"a" => all}
  end

  test "Embeddings follows the training, and names the values of a row" do
    {x, _all} = rows(30)
    state = params(several(), x)

    w =
      Tycho.Kino.Embeddings.new(several(), x, Nx.remainder(Nx.iota({30}), 2),
        samples: 10,
        text: fn row -> "user #{hd(row["user"])} of film #{hd(row["film"])}" end,
        id: :inputs_embeddings
      )

    data = connect(w)
    assert data.n == 10 and data.images == nil and data.input_width == 5
    assert data.input_names == ["about[0]", "about[1]", "about[2]", "film"]
    row = Enum.at(data.indices, 3)
    assert data.inputs |> Enum.at(3) |> List.last() == rem(row, 5)
    assert Enum.at(data.texts, 3) == "user #{rem(row, 6)} of film #{rem(row, 5)}"

    Tycho.emit(%{}, %{type: :epoch, epoch: 0, params: state.data})
    assert_broadcast_event(w, "frame", %{layers: %{"about (input)" => %{epoch: 0}}}, 3000)
    assert_broadcast_event(w, "frame", %{layers: %{"person" => %{epoch: 0}}}, 3000)
    Tycho.stop(:inputs_embeddings)
  end

  test "Histograms has the activations" do
    {x, _all} = rows(30)
    state = params(several(), x)
    w = Tycho.Kino.Histograms.new(several(), inputs: x, samples: 20, id: :inputs_histograms)
    assert %{opts: %{none: nil, n_samples: 20, n_inputs: 30}} = connect(w)
    Tycho.emit(%{}, %{type: :epoch, epoch: 0, params: state.data})
    assert_broadcast_event(w, "snapshot", %{failed: nil, layers: layers}, 3000)
    assert Enum.sort(Enum.map(layers, & &1.name)) == ~w(facts mix person rating taste)
    assert Enum.all?(layers, &(&1.activations.rows == 20))
    Tycho.stop(:inputs_histograms)

    w = Tycho.Kino.Histograms.new(several(), inputs: x, samples: :all, id: :inputs_every_row)
    assert %{opts: %{n_samples: 30, n_inputs: 30}} = connect(w)
    Tycho.stop(:inputs_every_row)
  end

  test "the Health panel looks for dead neurons" do
    {x, _all} = rows(30)
    params = params(several(), x).data
    params = put_in(params["facts"]["bias"], Nx.broadcast(-1.0e3, params["facts"]["bias"]))
    w = Tycho.Kino.Health.new(model: several(), inputs: x, id: :inputs_health)
    connect(w)
    Tycho.emit(%{}, %{type: :epoch, epoch: 0, params: params})
    assert_broadcast_event(w, "state", %{alerts: [%{id: "dead", detail: detail}]}, 3000)
    assert detail =~ "facts 4/4 (100%) output zero on every one of the 30 rows"
    Tycho.stop(:inputs_health)
  end

  describe "pictures" do
    # A photo and a map of another size, each with its convolution, and a table.
    defp eyes(first) do
      see = fn name, size ->
        Axon.input(name, shape: {nil, size, size, 1})
        |> Axon.conv(2, kernel_size: 3, activation: :relu, name: "#{name}_conv")
        |> Axon.flatten()
      end

      sizes = %{"photo" => 6, "chart" => 5}
      [a, b] = for name <- [first | Map.keys(sizes) -- [first]], do: see.(name, sizes[name])

      Axon.concatenate([a, b, Axon.input("age", shape: {nil, 1})])
      |> Axon.dense(3, activation: :softmax)
    end

    defp seen do
      {photo, key} = Nx.Random.uniform(Nx.Random.key(2), shape: {9, 6, 6, 1})
      {chart, _} = Nx.Random.uniform(key, shape: {9, 5, 5, 1})
      %{"photo" => photo, "chart" => chart, "age" => Nx.iota({9, 1}, type: :f32)}
    end

    test "Conv: the filters, the maps and the answer; the picture is what the first one reads" do
      x = seen()

      for {first, size} <- [{"photo", 6}, {"chart", 5}] do
        model = eyes(first)
        state = params(model, x)
        y = Nx.remainder(Nx.iota({9}), 3)
        w = Tycho.Kino.Conv.new(model, x, y: y, examples: 4, id: :inputs_conv)
        data = connect(w)
        assert data.images.w == size and length(data.images.data) == 4

        assert data.maps |> Enum.map(& &1.source) |> Enum.sort() == ["chart_conv", "photo_conv"]

        Tycho.emit(%{}, %{type: :epoch, epoch: 0, params: state.data})
        assert_broadcast_event(w, "snapshots", %{added: [%{filters: [_, _]}]}, 3000)

        push_event(w, "maps", %{"example" => 2, "key" => 0})
        assert_send_event(w, "maps", %{example: 2, layers: maps, probs: probs}, 3000)

        row = Inputs.slice(x, Enum.at(data.indices, 2), 1)
        right = Axon.predict(model, state, row) |> Nx.to_flat_list()
        for {a, b} <- Enum.zip(probs, right), do: assert_in_delta(a, b, 1.0e-3)

        layers = Conv.map_layers(model, x)
        by_hand = Conv.maps(model, layers).(state, row)
        assert Enum.map(maps, & &1.data) == Enum.map(by_hand, & &1.data)
        Tycho.stop(:inputs_conv)
      end
    end

    test "Embeddings: of the first input that is images, or of the one of the layout" do
      x = seen()
      model = eyes("photo")

      show = fn x, opts ->
        w = Tycho.Kino.Embeddings.new(model, x, Nx.iota({9}), [id: :inputs_images] ++ opts)
        connect(w).images
      end

      assert show.(x, []).w == 5
      assert show.(x, image: {6, 6}).w == 6
      assert show.(x, image: false) == nil
      assert_raise ArgumentError, fn -> show.(x, image: {7, 7}) end
      Tycho.stop(:inputs_images)
    end
  end

  test "widgets given the same map, or the same name, are linked" do
    {x, all} = rows(8)
    assert Tycho.Selection.link(x, []) == Tycho.Selection.link(Map.new(x), [])
    assert Tycho.Selection.link(x, []) != Tycho.Selection.link(%{x | "user" => x["film"]}, [])
    assert Tycho.Selection.link(x, link: :a) == Tycho.Selection.link(all, link: :a)
  end
end
