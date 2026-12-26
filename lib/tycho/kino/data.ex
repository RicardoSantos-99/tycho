if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Data do
    @moduledoc """
    A look at the data before training (`Tycho.Data.check/3`): what deserves
    attention first, then the classes, the features (or pixels and the mean image of
    each class), duplicates and leakage, outliers and, with a test set, how it differs
    from the training set.

        Tycho.Kino.Data.new(x, y, test: {x_test, y_test}, features: names)

    The check runs in the background: the widget says so until it is done.

    With a numeric target (regression), a Target tab: its distribution in train and
    test, its statistics, the rows far from the others, a cap, and each feature's
    correlation with it. With several labels a row, a Labels tab: the rows that have each one,
    in train and test, and what one feature alone says about it.

    Options: those of `Tycho.Data.check/3` (`:test`, `:features`, `:classes`,
    `:image`, `:text`, `:test_text`, `:group`, `:test_group`, `:near`, `:tokens`,
    `:samples`, `:task`).
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "data.js"

    alias Tycho.{Data, DataLabels, Image}

    @doc "See the moduledoc."
    def new(x, y \\ nil, opts \\ []) do
      # Checked here, so a mistake shows in the cell rather than inside the widget.
      {x, y, opts} = Data.args!(x, y, opts)
      process = Tycho.Fork.process()
      Kino.JS.Live.new(__MODULE__, %{x: x, y: y, opts: opts, process: process})
    end

    @impl true
    def init(%{x: x, y: y, opts: opts, process: process}, ctx) do
      {pid, ref} =
        spawn_monitor(fn ->
          Tycho.Fork.settle(process)

          view =
            try do
              x |> Data.check(y, opts) |> view(x, y, opts)
            rescue
              e -> %{status: "error", message: Exception.message(e)}
            end

          exit({:shutdown, {:report, view}})
        end)

      {:ok, assign(ctx, view: %{status: "checking"}, worker: {pid, ref})}
    end

    @impl true
    def handle_connect(ctx), do: {:ok, ctx.assigns.view, ctx}

    @impl true
    def handle_info({:DOWN, ref, :process, _pid, reason}, %{assigns: %{worker: {_, ref}}} = ctx) do
      view =
        case reason do
          {:shutdown, {:report, view}} -> view
          other -> %{status: "error", message: "the check stopped: #{inspect(other)}"}
        end

      ctx = assign(ctx, view: view, worker: nil)
      broadcast_event(ctx, "report", view)
      {:noreply, ctx}
    end

    def handle_info(_msg, ctx), do: {:noreply, ctx}

    defp view(r, x, y, opts) do
      {x_test, y_test} =
        case opts[:test] do
          {xt, yt} -> {xt, yt}
          %Nx.Tensor{} = xt -> {xt, nil}
          nil -> {nil, nil}
        end

      each = r.classes || (r.labels && r.labels.each)
      names = each && Map.new(each, &{&1.class, &1.name})
      names = if r.labels, do: {:several, names}, else: names

      train_rows =
        Enum.map(r.outliers, & &1.row) ++
          List.flatten(r.duplicates.conflicting_examples) ++
          (r.duplicates.examples |> Enum.take(8) |> List.flatten()) ++
          List.flatten(if(m = r.duplicates.merged, do: m.examples, else: [])) ++
          if(r.leakage, do: Enum.map(r.leakage.pairs, &Enum.at(&1, 1)), else: [])

      test_rows = if r.leakage, do: Enum.map(r.leakage.pairs, &hd/1), else: []
      near = if r.near, do: Enum.take(r.near.pairs, 30) ++ r.near.alike, else: []
      {seen, like} = {Enum.map(near, &hd/1), Enum.map(near, &Enum.at(&1, 1))}
      train_rows = train_rows ++ like ++ if(x_test, do: [], else: seen)
      test_rows = test_rows ++ if(x_test, do: seen, else: [])

      %{
        status: "done",
        rows: r.rows,
        sampled: r.sampled,
        test_rows: r.test_rows,
        shape: Tuple.to_list(r.shape),
        type: type(r.type),
        image: r.image != nil,
        findings: r.findings,
        classes: r.classes,
        labels: r.labels,
        features:
          r.features
          |> drift_into(r.drift, :shift, :shift)
          |> drift_into(r.spread, :times, :spread),
        pixels: r.pixels,
        duplicates: Map.update!(r.duplicates, :merged, &(&1 && Map.delete(&1, :texts))),
        leakage:
          r.leakage &&
            Map.update!(r.leakage, :merged, &(&1 && Map.delete(&1, :texts))),
        near: r.near && Map.update!(r.near, :pairs, &Enum.take(&1, 30)),
        groups: r.groups,
        outliers: r.outliers,
        tokens: r.tokens,
        separations: Enum.take(r.separations, 10),
        target: r.target,
        answers: y != nil,
        means: means(r),
        train: rows_view(x, y, Enum.uniq(train_rows), r.image, names, opts[:text]),
        test:
          x_test &&
            rows_view(x_test, y_test, Enum.uniq(test_rows), r.image, names, opts[:test_text])
      }
    end

    defp type({kind, bits}), do: "#{kind}#{bits}"

    defp drift_into(features, nil, _, _), do: features

    defp drift_into(features, drift, of, key) do
      by_index = Map.new(drift, &{&1.index, &1})

      Enum.map(features, fn f ->
        case by_index[f.index] do
          nil -> f
          d -> Map.put(f, key, Map.fetch!(d, of))
        end
      end)
    end

    defp means(%{means: nil}), do: nil
    defp means(%{means: []}), do: nil

    defp means(%{means: means, shape: shape, image: layout}) do
      stacked =
        means
        |> Enum.map(& &1.mean)
        |> Nx.stack()
        |> Nx.reshape(List.to_tuple([length(means) | Tuple.to_list(shape)]))

      %{classes: Enum.map(means, & &1.class), images: Image.encode(stacked, layout)}
    end

    defp rows_view(_x, _y, [], _image, _names, _text), do: nil

    defp rows_view(x, y, rows, image, names, text) do
      picked = Nx.take(x, Nx.tensor(rows))
      labels = labels(y, rows, names)

      if image do
        %{rows: rows, labels: labels, images: Image.encode(picked, image)}
      else
        values =
          picked
          |> Nx.as_type(:f32)
          |> Nx.reshape({length(rows), :auto})
          |> Nx.backend_copy(Nx.BinaryBackend)
          |> Nx.to_list()
          |> Enum.map(fn row -> Enum.map(row, &finite/1) end)

        texts = if text, do: Enum.map(rows, &Tycho.Text.clip(elem(text, &1), 1000))
        %{rows: rows, labels: labels, values: values, texts: texts}
      end
    end

    defp finite(v) when is_float(v), do: v
    defp finite(_), do: nil

    defp labels(nil, _rows, _names), do: nil
    defp labels(_y, _rows, nil), do: nil

    defp labels(y, rows, {:several, names}) do
      y |> Nx.take(Nx.tensor(rows)) |> DataLabels.rows() |> Enum.map(&DataLabels.said(&1, names))
    end

    defp labels(y, rows, names) do
      # Only these rows: a NaN in another one, or in one of them, leaves the rest their names.
      {:classes, picked} =
        case Tycho.Embeddings.labels(Nx.take(y, Nx.tensor(rows)), true) do
          {:values, values} -> {:classes, values}
          classes -> classes
        end

      Enum.map(picked, fn
        c when is_number(c) -> Map.get(names, round(c), to_string(round(c)))
        c -> to_string(c)
      end)
    end
  end
end
