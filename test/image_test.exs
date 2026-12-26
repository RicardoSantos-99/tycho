defmodule Tycho.ImageTest do
  use ExUnit.Case, async: true

  test "many large pictures are made smaller, each pixel the mean of a few" do
    # 2 of 60 by 57 in color: the upper half 0, and the lower one 100.
    half = Nx.tensor(for i <- 0..59, do: if(i < 30, do: 0, else: 100))
    x = half |> Nx.reshape({60, 1, 1}) |> Nx.broadcast({2, 60, 57, 3})
    whole = Tycho.Image.encode(x)
    assert {whole.h, whole.w} == {60, 57}
    assert Tycho.Image.encode(x, nil, nil, 2 * 60 * 57 * 3) == whole

    small = Tycho.Image.encode(x, nil, nil, 6_000)
    assert {small.h, small.w, small.c} == {30, 28, 3}
    bytes = small.data |> hd() |> Base.decode64!()
    of = 15 * 28 * 3
    assert bytes == :binary.copy(<<0>>, of) <> :binary.copy(<<255>>, of)

    # Never under 28 pixels, and with the channels first as well.
    assert Tycho.Image.encode(x, nil, nil, 10) == small
    assert Tycho.Image.encode(Nx.transpose(x, axes: [0, 3, 1, 2]), nil, nil, 10) == small
  end

  test "the pictures of all the rows fit a page, and small ones are left as they are" do
    x = Nx.iota({3, 28, 28}, type: :f32)
    assert Tycho.Image.of_rows(x, nil) == Tycho.Image.encode(x)
    assert Tycho.Image.of_rows(x, false) == nil
    assert Tycho.Image.of_rows(Nx.iota({3, 4}), nil) == nil
  end
end
