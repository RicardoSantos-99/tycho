defmodule Tycho.Attention do
  @moduledoc """
  Attention weights in one shape, `{layers, heads, queries, keys}`, whatever produced
  them, and the *rollout* across layers.

  > #### Experimental {: .warning}
  >
  > Its functions and options may still change in a 0.x version.

      # Bumblebee
      outputs = Axon.predict(model, params, inputs, global_layer_options: [output_attentions: true])
      Tycho.Attention.normalize(outputs, example: 1)       # the second row of the batch

      Tycho.Attention.normalize(weights)                   # one tensor per layer, or one for all
      Tycho.Attention.rollout(attentions)                  # {queries, keys}
      Tycho.Attention.tokens(tokenizer, inputs)            # labels, special tokens included

  `normalize/2` accepts:

    * a tuple, list or map of tensors, one per layer (Bumblebee's
      `outputs.attentions`, an `Axon.container/1` of your own layers): each
      `{batch, heads, q, k}` or `{heads, q, k}`. Maps are taken in the order of their
      keys, numbers in them by value (`layer_2` before `layer_10`);
    * a map with an `:attentions` key (a whole Bumblebee output);
    * one tensor: `{layers, heads, q, k}`, `{heads, q, k}` or `{q, k}`; with `batch: true`
      a rank-4 tensor is `{batch, heads, q, k}` (one layer).

  Options: `:example`: the row to take when there is a batch axis (default 0);
  `:batch`: see above; `:length`: keep only the first `length` queries and keys (the
  real tokens, without the padding).
  """

  @doc "Attentions as an f32 tensor `{layers, heads, queries, keys}` (see the moduledoc)."
  def normalize(attentions, opts \\ [])

  def normalize(%{attentions: a}, opts), do: normalize(a, opts)

  def normalize(%{__struct__: Axon.None}, _opts) do
    raise ArgumentError,
          "the model returned no attention weights. Bumblebee models only output them " <>
            "when asked: Axon.predict(model, params, inputs, global_layer_options: [output_attentions: true])"
  end

  def normalize(%Nx.Tensor{} = t, opts) do
    check_opts!(opts)

    t =
      case Nx.rank(t) do
        2 -> Nx.reshape(t, {1, 1, Nx.axis_size(t, 0), Nx.axis_size(t, 1)})
        3 -> Nx.new_axis(t, 0)
        4 -> if opts[:batch], do: t |> row(opts) |> Nx.new_axis(0), else: t
        5 -> t |> Nx.transpose(axes: [1, 0, 2, 3, 4]) |> row(opts)
        r -> raise ArgumentError, "attentions of rank #{r}: expected 2 to 5 axes"
      end

    finish(t, opts)
  end

  def normalize(layers, opts) when is_tuple(layers), do: normalize(Tuple.to_list(layers), opts)

  def normalize(layers, opts) when is_map(layers) and not is_struct(layers) do
    layers |> Enum.sort_by(&natural(elem(&1, 0))) |> Enum.map(&elem(&1, 1)) |> normalize(opts)
  end

  def normalize([_ | _] = layers, opts) do
    check_opts!(opts)

    layers
    |> Enum.map(fn
      %Nx.Tensor{} = t when tuple_size(t.shape) == 4 ->
        row(t, opts)

      %Nx.Tensor{} = t when tuple_size(t.shape) == 3 ->
        t

      other ->
        raise ArgumentError,
              "each layer's attentions must be {batch, heads, q, k} or {heads, q, k}, got: #{inspect(other)}"
    end)
    |> same_shape!()
    |> Nx.stack()
    |> finish(opts)
  end

  def normalize(other, _opts),
    do:
      raise(
        ArgumentError,
        "expected attention weights (a tensor, or one per layer), got: #{inspect(other)}"
      )

  defp row(t, opts) do
    i = Keyword.get(opts, :example, 0)
    n = Nx.axis_size(t, 0)
    if i >= n, do: raise(ArgumentError, "example #{i} out of range: the batch has #{n}")
    t[i]
  end

  defp check_opts!(opts) do
    Tycho.Args.options!(opts, [:batch, :example, :length], "Tycho.Attention.normalize/2")

    case Keyword.get(opts, :example, 0) do
      i when is_integer(i) and i >= 0 -> :ok
      i -> raise ArgumentError, "example: must be a non-negative integer, got: #{inspect(i)}"
    end

    case opts[:length] do
      n when is_nil(n) or (is_integer(n) and n > 0) -> :ok
      n -> raise ArgumentError, "length: must be a positive integer, got: #{inspect(n)}"
    end
  end

  defp same_shape!([first | _] = layers) do
    case Enum.find_index(layers, &(Nx.shape(&1) != Nx.shape(first))) do
      nil ->
        layers

      i ->
        raise ArgumentError,
              "the layers' attentions differ in shape: layer 1 has #{inspect(Nx.shape(first))} " <>
                "and layer #{i + 1} #{inspect(Nx.shape(Enum.at(layers, i)))}"
    end
  end

  # layer_2 before layer_10.
  defp natural(key) do
    ~r/\d+|\D+/
    |> Regex.scan(to_string(key))
    |> Enum.map(fn [part] ->
      case Integer.parse(part) do
        {n, ""} -> {0, n, part}
        _ -> {1, 0, part}
      end
    end)
  end

  defp finish(t, opts) do
    t = Nx.as_type(t, :f32)

    case opts[:length] do
      nil ->
        t

      n ->
        q = min(n, Nx.axis_size(t, 2))
        k = min(n, Nx.axis_size(t, 3))
        t[[.., .., 0..(q - 1)//1, 0..(k - 1)//1]]
    end
  end

  @doc """
  The tokens of each row of Bumblebee inputs, as the tokenizer names them (special
  tokens such as `[CLS]` included), without the padding: labels for
  `Tycho.Kino.Attention`.

      inputs = Bumblebee.apply_tokenizer(tokenizer, ["the cat sat", "hello"])
      Tycho.Attention.tokens(tokenizer, inputs)
      #=> [["[CLS]", "the", "cat", "sat", "[SEP]"], ["[CLS]", "hello", "[SEP]"]]
  """
  def tokens(tokenizer, %{"input_ids" => ids} = inputs) do
    lengths =
      case inputs do
        %{"attention_mask" => mask} -> mask |> Nx.sum(axes: [1]) |> Nx.to_flat_list()
        _ -> List.duplicate(Nx.axis_size(ids, 1), Nx.axis_size(ids, 0))
      end

    ids
    |> Nx.to_list()
    |> Enum.zip_with(lengths, fn row, n ->
      row
      |> Enum.take(n)
      # Bumblebee is not a dependency: called at runtime.
      |> Enum.map(&apply(Bumblebee.Tokenizer, :id_to_token, [tokenizer, &1]))
    end)
  end

  @doc """
  Attention rollout (Abnar & Zuidema, 2020): how much each query position draws on each
  input position through all the layers, `{queries, keys}`.

  Each layer's heads are averaged, the residual connection is added as half the
  identity (`0.5·A + 0.5·I`), rows are normalized, and the layers are multiplied from
  the first. Needs square attentions (self-attention).
  """
  def rollout(%Nx.Tensor{} = attentions) do
    {_layers, _heads, q, k} = Nx.shape(attentions)
    if q != k, do: raise(ArgumentError, "rollout needs self-attention (as many queries as keys)")
    eye = Nx.eye(q, type: :f32)

    attentions
    |> Nx.mean(axes: [1])
    |> Nx.to_batched(1)
    |> Enum.reduce(eye, fn a, acc ->
      a = a |> Nx.squeeze(axes: [0]) |> Nx.multiply(0.5) |> Nx.add(Nx.multiply(eye, 0.5))
      a = Nx.divide(a, Nx.sum(a, axes: [1], keep_axes: true))
      Nx.dot(a, acc)
    end)
  end
end
