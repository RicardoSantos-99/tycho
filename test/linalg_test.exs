defmodule Tycho.LinalgTest do
  use ExUnit.Case, async: true

  alias Tycho.Linalg

  test "dot equals Nx.dot, NaN included" do
    {a, _} = Nx.Random.normal(Nx.Random.key(1), shape: {7, 5})
    {b, _} = Nx.Random.normal(Nx.Random.key(2), shape: {5, 3})
    assert Nx.to_number(Nx.all_close(Linalg.dot(a, b), Nx.dot(a, b), atol: 1.0e-5)) == 1
    assert Nx.to_number(Nx.all_close(Linalg.tdot(a, a), Nx.dot(Nx.transpose(a), a))) == 1

    with_nan = Nx.put_slice(a, [0, 0], Nx.tensor([[:nan]], type: :f32))
    out = Linalg.dot(with_nan, b)
    assert out[0] |> Nx.is_nan() |> Nx.all() |> Nx.to_number() == 1
    assert Nx.to_number(Nx.all_close(out[1..6], Nx.dot(a, b)[1..6], atol: 1.0e-5)) == 1
  end

  test "norm and distance read the binaries, and leave NaN to Nx" do
    {a, _} = Nx.Random.normal(Nx.Random.key(1), shape: {40, 30})
    {b, _} = Nx.Random.normal(Nx.Random.key(2), shape: {40, 30})

    want = fn t ->
      t |> Nx.as_type(:f64) |> Nx.pow(2) |> Nx.sum() |> Nx.sqrt() |> Nx.to_number()
    end

    assert_in_delta Linalg.norm(a), want.(a), 1.0e-6
    assert_in_delta Linalg.distance(a, b), want.(Nx.subtract(Nx.as_type(a, :f64), b)), 1.0e-6
    assert_in_delta Linalg.norm(Nx.as_type(a, :f64)), want.(a), 1.0e-6
    assert Linalg.norm(Nx.tensor([3, 4])) == 5.0
    assert Linalg.norm(Nx.tensor([1.0, :nan])) == :nan
    assert Linalg.distance(Nx.tensor([1.0, :infinity]), Nx.tensor([1.0, 2.0])) == :infinity
  end

  test "a dense Axon chain predicts the same through the fast path" do
    model =
      Axon.input("x", shape: {nil, 3})
      |> Axon.dense(8, activation: :relu)
      |> Axon.dropout(rate: 0.5)
      |> Axon.dense(4)
      |> Axon.softmax()

    {init, predict} = Axon.build(model, mode: :inference, seed: 0)
    state = init.(Nx.template({1, 3}, :f32), Axon.ModelState.empty())
    {x, _} = Nx.Random.uniform(Nx.Random.key(3), shape: {50, 3})

    fast = Tycho.Predict.raw(model).(state.data, x)
    assert Nx.to_number(Nx.all_close(fast, predict.(state, x), atol: 1.0e-5)) == 1
  end

  test "PCA scores match the exact components" do
    {z, _} = Nx.Random.normal(Nx.Random.key(5), shape: {200, 3})
    {m, _} = Nx.Random.normal(Nx.Random.key(6), shape: {3, 30})
    {e, _} = Nx.Random.normal(Nx.Random.key(7), 0.0, 0.1, shape: {200, 30})
    x = z |> Nx.multiply(Nx.tensor([5.0, 3.0, 1.5])) |> Nx.dot(m) |> Nx.add(e)

    {scores, explained} = Tycho.PCA.fit(x, 3)
    c = Nx.subtract(x, Nx.mean(x, axes: [0]))
    {values, vectors} = Nx.LinAlg.eigh(Nx.dot(Nx.transpose(c), c))
    order = values |> Nx.argsort(direction: :desc) |> Nx.slice([0], [3])
    exact = values |> Nx.take(order) |> Nx.divide(c |> Nx.pow(2) |> Nx.sum()) |> Nx.to_list()

    for {got, want} <- Enum.zip(explained, exact), do: assert_in_delta(got, want, 1.0e-3)

    projections = Nx.dot(c, Nx.take(vectors, order, axis: 1))

    for k <- 0..2 do
      a = scores[[.., k]]
      b = projections[[.., k]]
      corr = Nx.dot(a, b) |> Nx.divide(Nx.multiply(Nx.LinAlg.norm(a), Nx.LinAlg.norm(b)))
      assert_in_delta abs(Nx.to_number(corr)), 1.0, 1.0e-4
    end
  end

  test "the moments of all the values" do
    assert %{min: 1.0, max: 4.0, mean: 2.5, std: std} =
             Linalg.moments(Nx.tensor([[1, 2], [3, 4.0]]))

    assert_in_delta std, :math.sqrt(1.25), 1.0e-12
    # A small spread far from zero.
    far = Linalg.moments(Nx.tensor([1.0e8, 1.0e8 + 1, 1.0e8 + 2], type: :f64))
    assert_in_delta far.std, :math.sqrt(2 / 3), 1.0e-9
    assert Linalg.moments(Nx.tensor([1.0, :nan])) == nil
  end
end
