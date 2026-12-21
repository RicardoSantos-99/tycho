defmodule Tycho.Image do
  @moduledoc """
  Inputs as pictures: each example of `x` becomes a small image the widgets draw in the
  browser, with no dependency.

  The layout of one example is read from `x`'s shape:

    * `{n, h, w}`: grayscale. Where it is only a guess, not when one side is under 16 and
      the other more than twice as long: 24 hours of 7 measures are a series and not a
      picture (`image: true` says they are one, `image: false` that they are none);
    * `{n, h, w, c}` with `c` 1 or 3: channels last (Axon's default);
    * `{n, c, h, w}` with `c` 1 or 3: channels first (as `Scidata.MNIST` gives);
    * anything else needs `image: {h, w}` or `{h, w, c}` for rows of `h · w · c`
      values (channels last).

  Values are scaled to 0..255 with the minimum and maximum of all of `x`, so examples
  compare: a faint digit stays faint. A pixel that is NaN or infinite is drawn as the lowest.
  """

  @doc false
  # `{h, w, c, order}` for the examples of `x`, `order` being `:last` or `:first`; `image`
  # overrides the guess. Raises when the shape is not an image.
  def layout(x, image \\ nil)

  def layout(x, nil) do
    case Nx.shape(x) do
      {_, h, w} ->
        {h, w, 1, :last}

      {_, h, w, c} when c in [1, 3] ->
        {h, w, c, :last}

      {_, c, h, w} when c in [1, 3] ->
        {h, w, c, :first}

      shape ->
        raise ArgumentError,
              "cannot read #{inspect(shape)} as images (1 or 3 channels, first or last); " <>
                "pass image: {h, w} for rows of h · w values, or image: false"
    end
  end

  def layout(x, {h, w}), do: layout(x, {h, w, 1})

  def layout(x, {h, w, c}) when c in [1, 3] do
    per = x |> Nx.shape() |> Tuple.delete_at(0) |> Tuple.product()

    if per != h * w * c,
      do:
        raise(
          ArgumentError,
          "image: #{inspect({h, w, c})} needs #{h * w * c} values per example, got #{per}"
        )

    {h, w, c, :last}
  end

  def layout(_x, true),
    do: raise(ArgumentError, "image: true is only valid where the layout is guessed")

  def layout(_x, other),
    do:
      raise(
        ArgumentError,
        "image: must be {height, width}, {height, width, channels} with 1 or 3 channels, true " <>
          "or false, got: #{inspect(other)}"
      )

  @doc false
  # The layout when `x` looks like images, or nil.
  def guess(x) do
    case Nx.shape(x) do
      {_, h, w} when min(h, w) < 16 and max(h, w) > 2 * min(h, w) -> nil
      shape when tuple_size(shape) >= 3 -> layout(x)
      _ -> nil
    end
  rescue
    ArgumentError -> nil
  end

  @doc false
  # The examples of `x` as `%{w, h, c, data}`, `data` being one base64 string of
  # `h · w · c` bytes (row by row, channels last) per example.
  # `range`, `{lo, hi}`, fixes the values drawn black and white (the others are clipped).
  def encode(x, layout \\ nil, range \\ nil) do
    {h, w, c, order} =
      if is_tuple(layout) and tuple_size(layout) == 4, do: layout, else: layout(x, layout)

    n = Nx.axis_size(x, 0)
    x = x |> Nx.as_type(:f32) |> finite()

    {lo, hi} =
      range || {x |> Nx.reduce_min() |> Nx.to_number(), x |> Nx.reduce_max() |> Nx.to_number()}

    span = if hi > lo, do: hi - lo, else: 1.0

    images =
      case order do
        :first -> x |> Nx.reshape({n, c, h, w}) |> Nx.transpose(axes: [0, 2, 3, 1])
        :last -> Nx.reshape(x, {n, h, w, c})
      end

    bytes =
      images
      |> Nx.subtract(lo)
      |> Nx.multiply(255 / span)
      |> Nx.round()
      |> Nx.clip(0, 255)
      |> Nx.as_type(:u8)
      |> Nx.backend_copy(Nx.BinaryBackend)
      |> Nx.to_binary()

    size = h * w * c
    data = for i <- 0..(n - 1)//1, do: bytes |> binary_part(i * size, size) |> Base.encode64()
    %{w: w, h: h, c: c, data: data}
  end

  # What is not a number is drawn as the lowest one, and the scale is that of the others:
  # one broken pixel is for `Tycho.Data` to tell, and not a reason to draw nothing.
  defp finite(x) do
    odd = Nx.logical_or(Nx.is_nan(x), Nx.is_infinity(x))

    if odd |> Nx.any() |> Nx.to_number() == 1 do
      lowest = odd |> Nx.select(Nx.Constants.infinity(:f32), x) |> Nx.reduce_min()
      lowest = Nx.select(Nx.is_infinity(lowest), 0.0, lowest)
      Nx.select(odd, lowest, x)
    else
      x
    end
  end

  @doc false
  # The `:image` option of a widget: nil (images when x looks like images: one axis or
  # more besides the batch and the guess works), false (none), true (guess, or raise) or
  # a layout.
  def option(x, image, range \\ nil)
  def option(x, nil, range), do: if(guess(x), do: encode(x, nil, range))
  def option(_x, false, _range), do: nil
  def option(x, true, range), do: encode(x, nil, range)
  def option(x, layout, range), do: encode(x, layout, range)
end
