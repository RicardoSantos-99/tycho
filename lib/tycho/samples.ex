defmodule Tycho.Samples do
  @moduledoc """
  What a model produces while it trains, from a training that makes the samples itself: one
  written in Python (`run.samples`), or a loop of yours. The drawings of a GAN or of a
  diffusion model, the texts of a language model, the answers to a few questions.

  > #### Experimental {: .warning}
  >
  > Its functions and options may still change in a 0.x version.

  `Tycho.Kino.Samples.new/2` makes them with the weights of each epoch, where the model is.
  Where it is not, or to have them in the recording and in its report, the training sends
  them, and the widget is made without a function:

      Tycho.Kino.Samples.new(run: "gan")

  In Python, as often as wanted:

      run.samples(generator(fixed_noise))
      run.samples([complete(model, p) for p in prompts], inputs=prompts)

  `Tycho.Health` warns when they are all alike (a GAN that draws the same picture whatever
  noise it is given, a language model that answers the same to every prompt).
  """

  alias Tycho.Image

  @who "Tycho.Samples.emit/2"
  @most 64
  # Two images are the same one when they are closer than this, in standard deviations of
  # their pixels. Of 36 digits of MNIST 33 to 36 are different, of 36 chest X-rays 31 to 34,
  # and of a GAN that collapsed 1 to 4.
  @same 0.5

  @doc """
  Sends samples as a `:samples` event: a string or a list of them, a list of `{input, output}`
  or `{input, output, expected}`, or a tensor of images, as the function of
  `Tycho.Kino.Samples.new/2` returns them. At most #{@most} are sent.

  Options:
    * `:run`, `:epoch` (counted from 0, as in the other events; `nil` before the first one)
      and `:step`;
    * `:image`: the layout of images that are flat rows, `{h, w}` or `{h, w, c}`.
  """
  def emit(samples, opts \\ []) do
    Tycho.Args.options!(opts, ~w(run epoch step image)a, @who)

    sent =
      case show(first(samples), opts[:image]) do
        %{kind: "images", images: images} = shown ->
          %{w: w, h: h, c: c, data: data} = images
          bytes = Enum.map_join(data, &Base.decode64!/1)

          %{
            images: %{shape: [length(data), h, w, c], type: "u8", data: bytes},
            range: shown.range,
            fixed: shown.fixed,
            distinct: distinct(bytes, length(data))
          }

        %{kind: "text", items: items} ->
          %{texts: items}

        %{kind: "rows", rows: rows} ->
          %{texts: Enum.map(rows, & &1.output)}
          |> put(:inputs, Enum.map(rows, & &1[:input]))
          |> put(:expected, Enum.map(rows, & &1[:expected]))
      end

    Tycho.emit(
      %{},
      %{type: :samples, run: opts[:run], epoch: opts[:epoch], samples: sent}
      |> then(&if(opts[:step], do: Map.put(&1, :step, opts[:step]), else: &1))
    )
  end

  defp first(%Nx.Tensor{} = t) do
    if Nx.rank(t) > 0, do: t[0..(min(Nx.axis_size(t, 0), @most) - 1)//1], else: t
  end

  defp first(list) when is_list(list), do: Enum.take(list, @most)
  defp first(other), do: other

  defp put(map, key, values),
    do: if(Enum.all?(values, &is_nil/1), do: map, else: Map.put(map, key, values))

  # How many of the images are not the same as one before them.
  defp distinct(bytes, n) do
    x = bytes |> Nx.from_binary(:u8) |> Nx.as_type(:f32) |> Nx.reshape({n, :auto})
    sd = x |> Nx.standard_deviation() |> Nx.to_number()
    size = Nx.axis_size(x, 1)
    products = Nx.dot(x, Nx.transpose(x))
    squares = Nx.take_diagonal(products)

    apart =
      Nx.new_axis(squares, 1)
      |> Nx.add(squares)
      |> Nx.subtract(Nx.multiply(2, products))
      |> Nx.divide(size)
      |> Nx.to_list()
      |> Enum.map(&List.to_tuple/1)
      |> List.to_tuple()

    near = @same * sd * (@same * sd)

    0..(n - 1)//1
    |> Enum.reduce([], fn i, kept ->
      if Enum.all?(kept, &(apart |> elem(i) |> elem(&1) > near)), do: [i | kept], else: kept
    end)
    |> length()
  end

  @doc """
  The samples in a recording, in the order they were made, of its last training (or of the one
  named `:run`), or of a run of `Tycho.Runs.list/2`:

    * `:run`, `:epoch` (`nil` before the first one) and `:step`;
    * `:outputs`: a list of texts, or a tensor of images, `{n, h, w, c}` of `:u8`, whose 0 and
      255 stood for the two numbers of `:range`;
    * `:inputs` and `:expected`: of texts, when they were sent.
  """
  def read(run, opts \\ [])

  def read(%Tycho.Run{} = run, opts) do
    Tycho.Args.options!(opts, [:run], "Tycho.Samples.read/2")
    run |> Tycho.Report.resolve(opts[:run]) |> Tycho.Recorder.of_run() |> last_training(nil)
  end

  def read(path, opts) when is_binary(path) do
    Tycho.Args.options!(opts, [:run], "Tycho.Samples.read/2")
    path |> Tycho.Recorder.stream() |> last_training(opts[:run] && to_string(opts[:run]))
  end

  defp last_training(events, wanted) do
    events
    |> Enum.reduce({nil, []}, fn {_, _, meta}, {run, found} ->
      name = meta[:run] && to_string(meta[:run])

      cond do
        wanted != nil and name != wanted -> {run, found}
        meta[:type] == :start -> {name, before(found, meta[:epoch])}
        meta[:type] != :samples -> {run, found}
        name != run -> {name, List.wrap(entry(meta))}
        true -> {name, List.wrap(entry(meta)) ++ found}
      end
    end)
    |> elem(1)
    |> Enum.reverse()
  end

  # Trained again, or going on from an epoch.
  defp before(found, epoch) when is_integer(epoch) and epoch > 0,
    do: Enum.reject(found, &(&1.epoch != nil and &1.epoch >= epoch))

  defp before(_found, _), do: []

  defp entry(meta) do
    base = %{run: meta[:run], epoch: meta[:epoch], step: meta[:step]}

    case shape(meta[:samples]) do
      {:images, shape, data} ->
        outputs = data |> Nx.from_binary(:u8) |> Nx.reshape(List.to_tuple(shape))
        Map.merge(base, %{outputs: outputs, range: List.to_tuple(meta.samples.range)})

      {:texts, texts} ->
        Map.merge(base, %{
          outputs: texts,
          inputs: texts(meta.samples[:inputs]),
          expected: texts(meta.samples[:expected])
        })

      nil ->
        nil
    end
  end

  defp shape(%{images: %{shape: [n, h, w, c] = shape, data: data}, range: [_, _]})
       when is_binary(data) and c in [1, 3] and n > 0 and byte_size(data) == n * h * w * c,
       do: {:images, shape, data}

  defp shape(%{texts: [_ | _] = texts}), do: {:texts, texts}
  defp shape(_), do: nil

  defp texts([_ | _] = texts), do: texts
  defp texts(_), do: nil

  @doc false
  # What the widget draws of a :samples event.
  def shown(%{samples: samples}) do
    case shape(samples) do
      {:images, [n, h, w, c], data} ->
        size = h * w * c
        data = for i <- 0..(n - 1), do: data |> binary_part(i * size, size) |> Base.encode64()

        %{
          kind: "images",
          images: %{w: w, h: h, c: c, data: data},
          range: samples.range,
          fixed: samples[:fixed]
        }

      {:texts, texts} ->
        case {texts(samples[:inputs]), texts(samples[:expected])} do
          {nil, nil} ->
            %{kind: "text", items: texts}

          {inputs, expected} ->
            texts
            |> Enum.with_index()
            |> Enum.map(fn {output, i} ->
              %{output: output}
              |> with_text(:input, inputs, i)
              |> with_text(:expected, expected, i)
            end)
            |> show()
        end

      nil ->
        %{kind: "error", message: "the samples of this event are not as run.samples sends them"}
    end
  end

  def shown(_), do: shown(%{samples: nil})

  defp with_text(row, _key, nil, _i), do: row

  defp with_text(row, key, texts, i),
    do: if(text = Enum.at(texts, i), do: Map.put(row, key, text), else: row)

  @doc false
  # `{different, all, "images" | "texts"}` of an event, or nil when they cannot tell.
  def variety(%{samples: samples}) do
    case shape(samples) do
      {:images, [n | _], _} ->
        if is_integer(samples[:distinct]), do: {samples.distinct, n, "images"}

      {:texts, texts} ->
        {texts |> Enum.map(&String.trim/1) |> Enum.uniq() |> length(), length(texts), "texts"}

      nil ->
        nil
    end
  end

  def variety(_), do: nil

  @doc false
  # How a result is shown: %{kind: "text" | "rows" | "images" | "error", ...}.
  def show(out, image \\ nil)

  def show(text, _image) when is_binary(text), do: %{kind: "text", items: [text]}

  def show(%Nx.Tensor{} = t, image) do
    case Image.option(t, image) do
      nil ->
        %{kind: "text", items: [inspect(t)]}

      _ ->
        Tycho.Args.finite!(t, "the pixels of these images")
        lo = t |> Nx.reduce_min() |> Nx.to_number()
        hi = t |> Nx.reduce_max() |> Nx.to_number()
        range = range(lo, hi, Nx.Type.integer?(Nx.type(t)))
        images = Image.option(t, image, range)
        %{kind: "images", images: images, range: [lo, hi], fixed: range && Tuple.to_list(range)}
    end
  end

  def show([_ | _] = list, image) do
    cond do
      Enum.all?(list, &is_binary/1) ->
        %{kind: "text", items: list}

      Enum.all?(list, &row?/1) ->
        rows = Enum.map(list, &row/1)
        scored = Enum.filter(rows, &Map.has_key?(&1, :ok))

        %{
          kind: "rows",
          rows: rows,
          right: if(scored != [], do: Enum.count(scored, & &1.ok)),
          scored: length(scored)
        }

      true ->
        show(inspect(list, pretty: true, limit: 50), image)
    end
  end

  def show(other, _image), do: %{kind: "text", items: [inspect(other, pretty: true, limit: 50)]}

  # A scale that stays the same from one epoch to the next, when the values allow one.
  defp range(lo, hi, _integer) when lo >= 0 and hi <= 1, do: {0, 1}
  defp range(lo, hi, _integer) when lo >= -1 and hi <= 1, do: {-1, 1}
  defp range(lo, hi, true) when lo >= 0 and hi <= 255, do: {0, 255}
  defp range(_lo, _hi, _integer), do: nil

  defp row?({_, _}), do: true
  defp row?({_, _, _}), do: true
  defp row?(%{output: _}), do: true
  defp row?(_), do: false

  defp row({input, output}), do: row(%{input: input, output: output})

  defp row({input, output, expected}),
    do: row(%{input: input, output: output, expected: expected})

  defp row(%{output: output} = m) do
    base = %{input: m[:input] && text(m[:input]), output: text(output)}

    cond do
      not Map.has_key?(m, :expected) ->
        base

      value(m.expected) == value(output) ->
        Map.merge(base, %{expected: text(m.expected), ok: true})

      # Different, though written the same (2 and "2"): as Elixir writes them.
      text(m.expected) == base.output ->
        %{base | output: inspect(output, limit: 20)}
        |> Map.merge(%{expected: inspect(m.expected, limit: 20), ok: false})

      true ->
        Map.merge(base, %{expected: text(m.expected), ok: false})
    end
  end

  # Tensors by their numbers, whatever their backend or type.
  defp value(%Nx.Tensor{} = t), do: Nx.to_list(t)
  defp value(other), do: other

  defp text(s) when is_binary(s), do: s
  defp text(%Nx.Tensor{} = t), do: t |> Nx.to_flat_list() |> inspect(limit: 20)
  defp text(other), do: inspect(other, limit: 20)
end
