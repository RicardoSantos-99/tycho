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
  Of many large pictures (2,000 photos of 224 by 224), the widgets that show one for each row
  draw smaller copies, each pixel the mean of a few: the page would be sent hundreds of MB.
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
  # With `most`, the pictures are made smaller until they have that many bytes in all.
  def encode(x, layout \\ nil, range \\ nil, most \\ :infinity) do
    {h, w, c, order} =
      if is_tuple(layout) and tuple_size(layout) == 4, do: layout, else: layout(x, layout)

    n = Nx.axis_size(x, 0)
    x = x |> Tycho.Linalg.fast() |> Nx.as_type(:f32) |> finite()

    {lo, hi} =
      range || {x |> Nx.reduce_min() |> Nx.to_number(), x |> Nx.reduce_max() |> Nx.to_number()}

    span = if hi > lo, do: hi - lo, else: 1.0

    images =
      case order do
        :first -> x |> Nx.reshape({n, c, h, w}) |> Nx.transpose(axes: [0, 2, 3, 1])
        :last -> Nx.reshape(x, {n, h, w, c})
      end

    {images, h, w} = smaller(images, times_smaller(n * h * w * c, min(h, w), most))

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

  # A side is never made shorter than 28 pixels.
  defp times_smaller(size, side, most) when size > most,
    do: max(1, min(ceil(:math.sqrt(size / most)), div(side, 28)))

  defp times_smaller(_size, _side, _most), do: 1

  # Each pixel the mean of `f` by `f` of them; what is left over at the end is not drawn.
  defp smaller(images, f) do
    {n, h, w, c} = Nx.shape(images)
    {sh, sw} = {div(h, f), div(w, f)}

    if f == 1 do
      {images, h, w}
    else
      {images[[.., 0..(sh * f - 1), 0..(sw * f - 1), ..]]
       |> Nx.reshape({n, sh, f, sw, f, c})
       |> Nx.mean(axes: [2, 4]), sh, sw}
    end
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

  # Numbers read to tell a layout, in 4 to 16 of the images.
  @read 100_000

  @doc false
  # What is wrong with the way images in color were read, as a finding of a diagnosis, or nil:
  # the numbers of a file with the channels last given a shape with them first (or the other
  # way), with a reshape, where it takes a transpose. Pixels next to each other are alike in a
  # picture: the same numbers in the other order are then much smoother. Of photos read right,
  # the other order is rougher (2.1 to 2.3 times in sixteen of CIFAR-10, and never under 1.5 in
  # one alone); read wrong, 0.33 to 0.41 times. Noise has no order: 1.
  def misread(x, layout, language \\ nil)

  def misread(x, {h, w, 3, order}, language) when min(h, w) >= 8 do
    n = Nx.axis_size(x, 0)
    count = (@read / (h * w * 3)) |> floor() |> max(4) |> min(16) |> min(n)
    at = for i <- 0..(count - 1)//1, do: div(i * (n - 1), max(count - 1, 1))
    rows = x |> Nx.take(Nx.tensor(at)) |> Nx.as_type(:f32) |> finite()
    first = rows |> Nx.reshape({count, 3, h, w}) |> roughness(2)
    last = rows |> Nx.reshape({count, h, w, 3}) |> roughness(1)
    {given, other} = if order == :first, do: {first, last}, else: {last, first}

    if count >= 4 and other < 0.7 * given, do: channels({h, w}, order, given / other, language)
  end

  def misread(_x, _layout, _language), do: nil

  # How much a pixel differs from the next one, down (`axis`) and to the right.
  defp roughness(x, axis) do
    for a <- [axis, axis + 1], reduce: 0.0 do
      sum ->
        size = Nx.axis_size(x, a)

        sum +
          (Nx.slice_along_axis(x, 1, size - 1, axis: a)
           |> Nx.subtract(Nx.slice_along_axis(x, 0, size - 1, axis: a))
           |> Nx.abs()
           |> Nx.mean()
           |> Nx.to_number())
    end
  end

  defp channels({h, w}, order, times, language) do
    {is, was} = if order == :first, do: {"first", "last"}, else: {"last", "first"}

    fix =
      case {language, order} do
        # h and w: Python makes large images smaller before it sends them.
        {"python", :first} ->
          "x.reshape(-1, h, w, 3), and then .transpose(0, 3, 1, 2) of an array, or " <>
            ".permute(0, 3, 1, 2) of a tensor"

        {"python", :last} ->
          "x.reshape(-1, 3, h, w), and then .transpose(0, 2, 3, 1) of an array, or " <>
            ".permute(0, 2, 3, 1) of a tensor"

        {_, :first} ->
          "x |> Nx.reshape({:auto, #{h}, #{w}, 3}) |> Nx.transpose(axes: [0, 3, 1, 2])"

        {_, :last} ->
          "x |> Nx.reshape({:auto, 3, #{h}, #{w}}) |> Nx.transpose(axes: [0, 2, 3, 1])"
      end

    %{
      id: "channels",
      level: "critical",
      title: "The images are scrambled: their channels are read in the wrong order",
      detail:
        "The shape says that the channels come #{is}, and the numbers are in the order of images " <>
          "with the channels #{was}: read so, a pixel is #{Float.round(times, 1)} times closer to " <>
          "the ones next to it. The network sees stripes and not pictures, and still learns " <>
          "something, so nothing fails.",
      hint: "A reshape does not move the channels: #{fix}. Look at a few images afterwards."
    }
  end

  # 2,000 pictures of 64 by 64 in color.
  @page 25_000_000

  @doc false
  # The same for a picture of each row: smaller ones when they are too much for a page.
  def of_rows(x, nil), do: if(guess(x), do: encode(x, nil, nil, @page))
  def of_rows(_x, false), do: nil
  def of_rows(x, true), do: encode(x, nil, nil, @page)
  def of_rows(x, layout), do: encode(x, layout, nil, @page)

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
