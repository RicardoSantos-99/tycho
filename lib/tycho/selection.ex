defmodule Tycho.Selection do
  @moduledoc """
  Links widgets that show the same data: an example picked in one is picked in the
  others.

  > #### Experimental {: .warning}
  >
  > Its functions and options may still change in a 0.x version.

  Click a point in `Tycho.Kino.Embeddings`, an example in a cell of
  `Tycho.Kino.Confusion` or a row of `Tycho.Kino.Examples`, and the other widgets
  built on the same `x` follow: the Examples widget opens that example, Confusion
  highlights it in its cell, Embeddings circles its point, and
  `Tycho.Kino.Attribution` explains it (adding it to its examples if it was not one
  of them).

  Nothing to set up: widgets given the same tensor are linked. Each widget takes a
  sample of `x` (evenly spaced rows, or the first ones); an example is passed between
  them by its row in the original `x`, so it is found wherever it was sampled, and a
  widget that did not sample it says so.

  Two widgets are linked when the tensors they were given look the same (same shape,
  same type, same first rows). To link widgets given different tensors that hold the
  same rows in the same order (one on EXLA, one copied), or to keep apart widgets on
  the same data, pass `link:` to them: widgets with the same `link:` name are linked,
  `link: false` links a widget to nothing.

  Under the hood, a selection is a `:telemetry` event, `[:tycho, :select]`, with
  `%{link: link, row: row, source: pid}` as metadata; anything can listen to it, or
  emit it with `publish/3`.
  """

  require Tycho.Inputs

  @event [:tycho, :select]
  @fingerprint_rows 64

  @doc "The telemetry event of a selection."
  def event, do: @event

  @doc """
  The link of a widget given `x`, from its `:link` option: `nil` for `link: false`, the
  name given, or (by default) a fingerprint of `x`.
  """
  def link(x, opts) do
    Tycho.Args.options!(opts, [:link], "Tycho.Selection.link/2")

    case Keyword.get(opts, :link, :auto) do
      false -> nil
      nil -> nil
      :auto -> {:data, fingerprint(x)}
      name -> {:name, name}
    end
  end

  # Shape, type and the first rows: cheap on any backend, and enough to tell datasets
  # apart in practice.
  defp fingerprint(x) when Tycho.Inputs.several(x),
    do: :erlang.phash2(for {name, t} <- x, do: {name, fingerprint(t)})

  defp fingerprint(%Nx.Tensor{} = x) do
    width = x |> Nx.shape() |> Tuple.delete_at(0) |> Tuple.product()
    rows = min(Nx.axis_size(x, 0), @fingerprint_rows)
    :erlang.phash2({Nx.shape(x), Nx.type(x), Nx.to_binary(x, limit: max(rows * width, 1))})
  end

  @doc """
  Sends selections on `link` to the calling process, as `{:tycho_select, row}`
  messages (except the ones it published itself). Does nothing when `link` is `nil`.
  The subscription ends with the process.
  """
  def subscribe(nil), do: :ok

  def subscribe(link) do
    pid = self()
    :telemetry.detach({__MODULE__, pid})
    :ok = :telemetry.attach({__MODULE__, pid}, @event, &__MODULE__.__deliver__/4, {pid, link})
  end

  @doc "Selects `row` (of the original data) in every widget on `link`."
  def publish(link, row, source \\ self())
  def publish(nil, _row, _source), do: :ok

  def publish(link, row, source) when is_integer(row),
    do: :telemetry.execute(@event, %{}, %{link: link, row: row, source: source})

  @doc false
  def __deliver__(_event, _measurements, %{link: link, row: row, source: source}, {pid, link}) do
    cond do
      pid == source -> :ok
      Process.alive?(pid) -> send(pid, {:tycho_select, row})
      true -> :telemetry.detach({__MODULE__, pid})
    end
  end

  def __deliver__(_event, _measurements, _meta, _config), do: :ok
end
