defmodule Tycho.Conv do
  # Axon is optional: these calls are only made with an Axon model.
  @compile {:no_warn_undefined,
            [
              Axon,
              Polaris.Optimizers,
              {Tycho.Topology, :named_nodes, 1},
              {Tycho.Topology, :from_axon, 1},
              {Tycho.Topology, :gather, 2}
            ]}

  @moduledoc """
  What a convolutional network learns, as pictures: the filters of each convolution and
  the feature maps they produce for one example.

      convs = Tycho.Conv.convolutions(model, x)         # the 2D convolutions, in order
      Tycho.Conv.filters(params["conv_0"]["kernel"])    # one image per filter

      maps = Tycho.Conv.map_layers(model, x)            # spatial layers, in order
      fun = Tycho.Conv.maps(model, maps)
      fun.(params, example)                             # one image per channel

  `Tycho.Kino.Conv` draws both, epoch by epoch; this module is the computation.

  **Filters.** A 2D convolution's kernel is `{kh, kw, in, out}` (Axon's layout, channels
  last) or `{out, in, kh, kw}` (`channels: :first`): for each of the `out` filters, one
  `kh × kw` slice per input channel. In the first layer the input channels are the
  image's (one for grayscale), so a filter can be read as a small picture of the pattern it
  responds to: an edge, a stroke, a blob. In deeper layers each slice weighs one of the
  previous layer's maps. With groups (`feature_group_size:`, or a depthwise convolution)
  each filter sees only the channels of its group.

  **Feature maps.** The output of a spatial layer for one example: one `h × w` map per
  channel, high where that channel's filter found its pattern. A convolution followed
  only by an activation is shown after the activation, as in `Tycho.Embeddings`.
  """

  alias Tycho.{Embeddings, Topology}

  @conv_ops [:conv, :conv_transpose, :depthwise_conv]

  @doc """
  The names of the convolutions of `model`, in order; with `params`, only those whose
  kernel in `params` has rank 4 (2D convolutions).
  """
  def filter_layers(model, params \\ nil) do
    names =
      for %{op: op, name: name} <- Topology.named_nodes(model), op in @conv_ops, do: name

    if params do
      data = Tycho.Predict.model_state(params).data
      Enum.filter(names, &match?(%{"kernel" => %Nx.Tensor{shape: {_, _, _, _}}}, data[&1]))
    else
      names
    end
  end

  @doc """
  The 2D convolutions of `model` for inputs like `x`, in order: `[%{name, op, layout,
  in_channels, input}]`. `layout` is where the kernel and the maps have their channels
  (`:last`, Axon's default, or `:first`), `in_channels` how many channels the layer before
  gives, and `input` whether that layer is the model's input. Convolutions over one or
  three dimensions are left out.
  """
  def convolutions(model, x) do
    nodes = Topology.named_nodes(model)
    by_id = Map.new(nodes, &{&1.id, &1})
    convs = Enum.filter(nodes, &(&1.op in @conv_ops))

    if convs == [] do
      []
    else
      wanted =
        for c <- convs, n <- [c, by_id[hd(c.parents)]], uniq: true, do: {n.id, n.id}

      {gathered, collect} = Topology.gather(model, wanted)
      shapes = gathered |> Axon.get_output_shape(Tycho.Predict.template(x)) |> collect.()

      for %{name: name} = c <- convs, match?(%Nx.Tensor{shape: {_, _, _, _}}, shapes[c.id]) do
        parent = by_id[hd(c.parents)]
        layout = layout(c, by_id)
        in_shape = Nx.shape(shapes[parent.id])
        in_channels = if layout == :first, do: elem(in_shape, 1), else: elem(in_shape, 3)

        %{
          name: name,
          op: c.op,
          layout: layout,
          in_channels: in_channels,
          input: parent.op == :input
        }
      end
    end
  end

  @doc false
  # Of several inputs, the name of the one that `layer` reads: what it goes up to.
  def reads(model, layer) do
    nodes = Topology.named_nodes(model)
    by_id = Map.new(nodes, &{&1.id, &1})
    nodes |> Enum.find(&(&1.op != :input and &1.name == layer)) |> up(by_id)
  end

  defp up(%{op: :input, name: name}, _by_id), do: name
  defp up(%{parents: [parent | _]}, by_id), do: up(by_id[parent], by_id)
  defp up(_, _by_id), do: nil

  @doc """
  The filters of a 2D kernel as `%{kh, kw, in, out, groups, shown_in, shown_out, scale,
  data, norms}`: `data` is base64 of signed bytes in the order filter, input channel, row,
  column, each byte being `value / scale · 127` with `scale` the largest absolute weight
  shown, and `norms` the size (L2 norm) of each filter shown, over all its weights.

  Options:
    * `:layout`: `:last` (`{kh, kw, in, out}`, the default) or `:first` (`{out, in, kh, kw}`);
    * `:groups`: in how many groups the input channels are split (1; as many as the input
      has channels for a depthwise convolution): filter `j` sees the channels of group
      `div(j, div(out, groups))`;
    * `:max_out`, `:max_in`: at most that many filters (64) and input channels (16) are kept;
    * `:since`: an earlier kernel of the same layer: then also `change`, `change_scale` and
      `changes`, the same for what training added since (computed from the weights, not
      from the bytes, so a change smaller than a byte's step is still seen).
  """
  def filters(kernel, opts \\ []) do
    layout = Keyword.get(opts, :layout, :last)
    k = kernel |> Tycho.Args.finite!("the weights") |> Nx.as_type(:f32) |> by_filter(layout)
    {cout, cin, kh, kw} = Nx.shape(k)
    shown_in = min(cin, positive!(opts, :max_in, 16))
    shown_out = min(cout, positive!(opts, :max_out, 64))
    {scale, data} = k |> shown(shown_out, shown_in) |> encode()

    base = %{
      kh: kh,
      kw: kw,
      in: cin,
      out: cout,
      groups: Keyword.get(opts, :groups, 1),
      shown_in: shown_in,
      shown_out: shown_out,
      scale: scale,
      data: data,
      norms: norms(k, shown_out)
    }

    with %Nx.Tensor{} = since <- opts[:since],
         s = since |> Nx.as_type(:f32) |> by_filter(layout),
         true <- Nx.shape(s) == Nx.shape(k) do
      d = Nx.subtract(k, s)
      {change_scale, change} = d |> shown(shown_out, shown_in) |> encode()
      Map.merge(base, %{change: change, change_scale: change_scale, changes: norms(d, shown_out)})
    else
      _ -> base
    end
  end

  defp by_filter(k, :first), do: k
  defp by_filter(k, _last), do: Nx.transpose(k, axes: [3, 2, 0, 1])

  defp shown(k, out, cin) do
    {_, _, kh, kw} = Nx.shape(k)
    Nx.slice(k, [0, 0, 0, 0], [out, cin, kh, kw])
  end

  defp norms(k, out) do
    k
    |> Nx.slice_along_axis(0, out, axis: 0)
    |> Nx.pow(2)
    |> Nx.sum(axes: [1, 2, 3])
    |> Nx.sqrt()
    |> Nx.to_flat_list()
  end

  defp encode(k) do
    k = Nx.backend_transfer(k, Nx.BinaryBackend)
    scale = k |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
    scale = if scale > 0, do: scale, else: 1.0

    data =
      k
      |> Nx.multiply(127 / scale)
      |> Nx.round()
      |> Nx.clip(-127, 127)
      |> Nx.as_type(:s8)
      |> Nx.to_binary()
      |> Base.encode64()

    {scale, data}
  end

  defp positive!(opts, key, default) do
    case Keyword.get(opts, key, default) do
      n when is_integer(n) and n > 0 -> n
      other -> raise ArgumentError, "#{key}: must be a positive integer, got: #{inspect(other)}"
    end
  end

  @doc """
  The spatial layers of `model` worth showing as maps, in order: `[%{name, op, h, w,
  channels, layout, source}]`, `source` being the convolution whose filters made the
  channels (`nil` when there is none before it) and `layout` where the channels are
  (`:last` or `:first`, from the convolutions and poolings before). `x` gives the input
  shape.
  """
  def map_layers(model, x) do
    all = Topology.named_nodes(model)
    by_id = Map.new(all, &{&1.id, &1})
    # (A layer may have the name of an input.)
    nodes = for n <- all, n.op != :input, into: %{}, do: {n.name, n}

    for %{name: name, op: op, dims: [a, b, c]} <- Embeddings.layers(model, x), op != :input do
      layout = layout(nodes[name], by_id)
      {h, w, channels} = if layout == :first, do: {b, c, a}, else: {a, b, c}

      %{
        name: name,
        op: op,
        h: h,
        w: w,
        channels: channels,
        layout: layout,
        source: source(nodes[name], by_id)
      }
    end
  end

  # Walks up single-parent layers to the convolution that made these channels.
  defp source(nil, _), do: nil
  defp source(%{op: op, name: name}, _) when op in @conv_ops, do: name
  defp source(%{op: :input}, _), do: nil
  defp source(%{parents: [parent]}, by_id), do: source(by_id[parent], by_id)
  defp source(_, _), do: nil

  # Where a layer has its channels: as the nearest layer before it that says (a
  # convolution, a pooling), Axon's channels last otherwise.
  defp layout(nil, _), do: :last

  defp layout(%{opts: opts} = node, by_id) do
    case Keyword.get(opts || [], :channels) do
      layout when layout in [:first, :last] -> layout
      _ -> parent_layout(node, by_id)
    end
  end

  defp parent_layout(%{parents: [parent | _]}, by_id), do: layout(by_id[parent], by_id)
  defp parent_layout(_, _), do: :last

  @doc """
  `fn params, example -> [%{name, h, w, channels, shown, lo, hi, data}] end` for the
  layers from `map_layers/2`: `data` is base64 of bytes, channel by channel, each map row
  by row, `0..255` spanning `lo..hi` (the range of that layer for this example). At most
  `max_channels` channels per layer (default 64). `example` is one example with the
  batch axis (`{1, ...}`).
  """
  def maps(model, layers, opts \\ []) do
    max = positive!(opts, :max_channels, 64)
    outputs = Embeddings.outputs(model, Enum.map(layers, & &1.name))

    fn params, example ->
      out = outputs.(params, example)
      Enum.map(layers, &encode_map(&1, out[&1.name], max))
    end
  end

  defp encode_map(layer, t, max) do
    Tycho.Args.finite!(t, "the outputs of #{layer.name}")
    %{h: h, w: w, channels: c} = layer
    shown = min(c, max)

    t =
      t
      |> Nx.backend_copy(Nx.BinaryBackend)
      |> Nx.as_type(:f32)
      |> by_channel(Map.get(layer, :layout, :last), {h, w, c})
      |> Nx.slice([0, 0, 0], [shown, h, w])

    lo = t |> Nx.reduce_min() |> Nx.to_number()
    hi = t |> Nx.reduce_max() |> Nx.to_number()
    # Signed values are drawn around 0, so 0 must sit in the middle, also when every value
    # of the map is negative: the widget paints the upper half as positive.
    {lo, hi} = if lo < 0, do: {-max(-lo, hi), max(-lo, hi)}, else: {lo, hi}
    span = if hi > lo, do: hi - lo, else: 1.0

    data =
      t
      |> Nx.subtract(lo)
      |> Nx.multiply(255 / span)
      |> Nx.round()
      |> Nx.clip(0, 255)
      |> Nx.as_type(:u8)
      |> Nx.to_binary()
      |> Base.encode64()

    %{name: layer.name, h: h, w: w, channels: c, shown: shown, lo: lo, hi: hi, data: data}
  end

  defp by_channel(t, :first, {h, w, c}), do: Nx.reshape(t, {c, h, w})

  defp by_channel(t, _last, {h, w, c}),
    do: t |> Nx.reshape({h, w, c}) |> Nx.transpose(axes: [2, 0, 1])
end
