defmodule Tycho.Metric do
  @moduledoc false
  # Which way a metric is better. One place decides, for everything that says "best":
  #
  #   1. what the caller asks for (`modes:` of a widget, `mode:` of a search);
  #   2. what the run declares (`modes:` of `Tycho.Axon.attach/2`, `:modes` in the
  #      metadata of its events, so that recordings keep it);
  #   3. the metric's name, for the usual ones;
  #   4. higher is better, as an assumption: `known?/2` is false, and what shows it says
  #      "highest" rather than "best".

  # Found anywhere in the name: long enough not to be part of another word.
  @lower_parts ~w(loss error mse mae rmse mape perplexity regret divergence deviance
                  crossentropy cross_entropy)
  # Between two things (a prediction and the answer) it is an error. Alone it may be how far an
  # agent got, and then nothing says the direction.
  @distances ~w(edit levenshtein hamming wasserstein frechet hausdorff chamfer mahalanobis
                euclidean cosine manhattan)
  # Only as a whole word of the name ("wer" is not in "answer", nor "cost" in "costume").
  @lower_words ~w(nll bce wer cer ter mer fid kid ece brier cost costs mistakes penalty
                  violation violations fpr fnr eer)
  @higher_words ~w(accuracy acc precision recall sensitivity specificity f1 f2 fbeta auc
                   auroc auprc ap map r2 iou miou dice jaccard bleu rouge meteor ndcg mrr
                   score reward rewards return returns win wins winrate success hit hits
                   fitness likelihood correlation similarity psnr ssim mcc kappa tpr tnr
                   agreement)

  @doc "`:min` or `:max` for the metric `name`, given the declared `modes`."
  def mode(name, modes \\ %{}) do
    case resolve(name, modes) do
      {_, mode} -> mode
    end
  end

  @doc "Whether the direction of `name` is declared or said by its name."
  def known?(name, modes \\ %{}), do: elem(resolve(name, modes), 0) != :assumed

  @doc "Whether `modes` declares the direction of `name`."
  def declared?(name, modes), do: elem(resolve(name, modes), 0) == :declared

  @doc "Whether `a` is better than `b`."
  def better?(name, a, b, modes \\ %{}) do
    if mode(name, modes) == :min, do: a < b, else: a > b
  end

  @doc """
  The word for the best value of `name`: "best" when its direction is known, "highest"
  when it is only assumed (a wrong guess shows instead of passing for the truth).
  """
  def best_word(name, modes \\ %{}), do: if(known?(name, modes), do: "best", else: "highest")

  @doc """
  What an event says that could not be read (`meta.unread`, see `Tycho.Axon`): per metric,
  `%{under: limit}`, for what shows its last value.
  """
  def unread(%{unread: %{} = limits}),
    do: for({name, v} <- limits, is_number(v), into: %{}, do: {to_string(name), %{under: v}})

  def unread(_meta), do: %{}

  # `regret: :min` is also the direction of "validation_regret", and `validation_regret:
  # :min` the direction of "regret", unless that one is declared too.
  defp resolve(name, modes) do
    name = to_string(name)
    base = String.replace_prefix(name, "validation_", "")
    modes = modes || %{}

    case modes[name] || modes[base] || modes["validation_" <> base] do
      nil -> by_name(String.downcase(base))
      mode -> {:declared, mode}
    end
  end

  defp by_name(name) do
    words = String.split(name, ~r/[^a-z0-9]+/, trim: true)

    cond do
      # The likelihood is to raise, the negative likelihood to lower.
      "likelihood" in words and hd(words) in ~w(neg negative) -> {:name, :min}
      # A ratio of wins to losses.
      Enum.any?(words, &(&1 in ~w(win wins))) -> {:name, :max}
      "distance" in words and Enum.any?(words, &(&1 in @distances)) -> {:name, :min}
      Enum.any?(@lower_parts, &String.contains?(name, &1)) -> {:name, :min}
      Enum.any?(words, &(&1 in @lower_words)) -> {:name, :min}
      Enum.any?(words, &(&1 in @higher_words)) -> {:name, :max}
      true -> {:assumed, :max}
    end
  end

  @doc """
  The `modes:` option (a map or keyword list of metric => `:min` or `:max`) as
  `%{"metric" => mode}`. Raises on anything else, naming `where`.
  """
  def modes!(nil, _where), do: %{}

  def modes!(modes, where) when is_map(modes) or is_list(modes) do
    Map.new(modes, fn
      {name, mode} when mode in [:min, :max] and (is_atom(name) or is_binary(name)) ->
        {to_string(name), mode}

      other ->
        raise ArgumentError, "#{where}: #{expected()}, got: #{inspect(other)}"
    end)
  end

  def modes!(other, where),
    do: raise(ArgumentError, "#{where}: #{expected()}, got: #{inspect(other)}")

  defp expected,
    do: "modes: is a map or keyword list of metric: :min (lower is better) or :max"

  @doc "The `mode:` option of a function that compares one metric."
  def mode!(mode, _where) when mode in [nil, :min, :max], do: mode

  def mode!(other, where),
    do:
      raise(
        ArgumentError,
        "#{where}: mode: must be :min (lower is better) or :max, got: #{inspect(other)}"
      )

  @doc """
  The modes an event declares in its metadata (`:modes`), leniently: it may come from
  any code that emits events, or from Python.
  """
  def of_event(meta) do
    case Map.get(meta, :modes) do
      modes when is_map(modes) or is_list(modes) ->
        for {name, mode} <- modes, mode = to_mode(mode), into: %{}, do: {to_string(name), mode}

      _ ->
        %{}
    end
  end

  defp to_mode(mode) when mode in [:min, "min"], do: :min
  defp to_mode(mode) when mode in [:max, "max"], do: :max
  defp to_mode(_), do: nil

  @doc """
  The mode for a search or a comparison of one metric: the one asked for (`given`), or
  the one this event of a run declares, or `mode`, as it was.
  """
  def adopt(mode, given, name, meta) do
    modes = of_event(meta)

    cond do
      given != nil -> given
      name != :auto and declared?(name, modes) -> mode(name, modes)
      true -> mode
    end
  end

  @doc """
  For the browser: "min", "max", or "assumed" (the highest is taken for the best,
  because nothing says the direction).
  """
  def direction(name, modes \\ %{}),
    do: if(known?(name, modes), do: to_string(mode(name, modes)), else: "assumed")

  @doc """
  Logs a warning when something is about to be decided by `name` with nobody having said
  which way it is better: a wrong guess would keep the worst one in silence. `what`
  says what is decided.
  """
  def warn_assumed(name, modes, what) do
    unless known?(name, modes) do
      require Logger

      Logger.warning(
        "#{what} the highest #{name}, since nothing says which way it is better. Say it " <>
          "with modes: [#{key(name)}: :min] (or :max)."
      )
    end

    :ok
  end

  @doc "The name of a metric as a keyword's key: `regret`, `\"val regret\"`."
  def key(name) do
    name = name |> to_string() |> String.replace_prefix("validation_", "")
    if name =~ ~r/^[a-z_][A-Za-z0-9_]*$/, do: name, else: inspect(name)
  end

  @doc "Adds `modes` to an event's metadata, when there are any."
  def put(meta, modes) when modes in [nil, %{}], do: meta
  def put(meta, modes), do: Map.put(meta, :modes, modes)
end
