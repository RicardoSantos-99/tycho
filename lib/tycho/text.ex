defmodule Tycho.Text do
  @moduledoc false
  # What `text:` means everywhere: what each row of `x` says, when `x` holds the ids of its
  # words. One entry per row, a string or the list of its tokens, or a function of a row
  # (its values, as a list) that gives either.

  alias Tycho.Inputs
  require Inputs

  # Punctuation and other names of a token are no words, but a question is worth telling
  # from a statement. A Chinese or Japanese character counts as one word: there are no
  # spaces to cut by.
  @word ~r/[\p{Han}\p{Hiragana}\p{Katakana}]|[\p{L}\p{M}\p{N}]+(?:['’][\p{L}\p{M}]+)*|[?!]/u
  @ellipsis "…"

  @doc """
  The entries of the rows `indices` of the original data, `xs` being those rows and `n` how
  many the original has. `nil` without `text:`.
  """
  def rows!(nil, _xs, _indices, _n, _who), do: nil

  # Of the sample already, sent with the predictions.
  def rows!({:rows, texts}, _xs, _indices, _n, who), do: Enum.map(texts, &entry!(&1, who))

  # Of several inputs, the function takes the row of each by name, as the model does.
  def rows!(fun, xs, _indices, _n, who) when is_function(fun, 1) and Inputs.several(xs) do
    names = Map.keys(xs)

    xs
    |> Inputs.tensors()
    |> Enum.map(&(&1 |> Nx.reshape({Nx.axis_size(&1, 0), :auto}) |> Nx.to_list()))
    |> Enum.zip_with(&entry!(fun.(names |> Enum.zip(&1) |> Map.new()), who))
  end

  def rows!(fun, xs, _indices, _n, who) when is_function(fun, 1) do
    xs
    |> Nx.reshape({Nx.axis_size(xs, 0), :auto})
    |> Nx.to_list()
    |> Enum.map(&entry!(fun.(&1), who))
  end

  def rows!(text, _xs, indices, n, who) when is_list(text) do
    unless length(text) == n,
      do:
        raise(
          ArgumentError,
          "#{who}: text: has #{length(text)} entries, one per row of x is #{n}"
        )

    all = List.to_tuple(text)
    Enum.map(indices, &entry!(elem(all, &1), who))
  end

  def rows!(other, _, _, _, who), do: wrong!(other, who)

  defp entry!(nil, _who), do: ""
  defp entry!(s, _who) when is_binary(s), do: s

  defp entry!(tokens, who) when is_list(tokens) do
    if Enum.all?(tokens, &is_binary/1), do: tokens, else: wrong!(tokens, who)
  end

  defp entry!(other, who), do: wrong!(other, who)

  defp wrong!(other, who),
    do:
      raise(
        ArgumentError,
        "#{who}: text: expects what each row of x says, as a list with a string or a list of " <>
          "tokens per row, or a function of a row that gives one, got: " <>
          inspect(other, limit: 5, printable_limit: 60)
      )

  @doc "An entry as a sentence. The pieces of a word (\"##ing\", \"Ġthe\", \"▁the\") are put together."
  def sentence(tokens) when is_list(tokens) do
    if Enum.any?(tokens, &String.starts_with?(&1, ["▁", "Ġ"])),
      do: tokens |> Enum.join() |> String.replace(["▁", "Ġ", "Ċ"], " ") |> sentence(),
      else: tokens |> Enum.join(" ") |> String.replace(" ##", "") |> sentence()
  end

  def sentence(s), do: s |> String.split() |> Enum.join(" ")

  @doc "The first `max` characters of a sentence, without half a word at the end if possible."
  def clip(s, max) do
    if String.length(s) > max do
      cut = String.slice(s, 0, max - 1)

      whole =
        if String.at(s, max - 1) == " ", do: cut, else: String.replace(cut, ~r/\s\S{0,20}$/u, "")

      String.trim_trailing(whole) <> @ellipsis
    else
      s
    end
  end

  @doc """
  The sentences a widget sends to the browser: all of them, the long ones cut so that they
  stay within some two million characters.
  """
  def for_client(nil), do: nil

  def for_client(entries) do
    max = (2_000_000 / max(1, length(entries))) |> trunc() |> max(200) |> min(5000)
    Enum.map(entries, &(&1 |> sentence() |> clip(max)))
  end

  @doc "The words of an entry, in lower case. A list of tokens without pieces is taken as it is."
  def words(tokens) when is_list(tokens) do
    if Enum.any?(tokens, &String.starts_with?(&1, ["▁", "Ġ", "##"])),
      do: tokens |> sentence() |> words(),
      else: for(t <- tokens, t =~ @word, do: String.downcase(t))
  end

  def words(s), do: @word |> Regex.scan(s) |> Enum.map(fn [w] -> String.downcase(w) end)

  @doc "How many words, without the question and exclamation marks `words/1` keeps."
  def count(words), do: Enum.count(words, &(&1 not in ["?", "!"]))

  @doc """
  The token behind each id of a row, `nil` for the padding (the id `pad`, at either end), and
  the words of the text that did not fit in it: `{names, left_out}`. `nil` when the two do not
  match: a string cut at its spaces is not how every tokenizer cuts it.
  """
  def align(entry, ids, pad \\ 0) do
    tokens = tokens(entry)
    width = length(ids)
    count = length(tokens)
    empty = width - count
    full? = pad not in [hd(ids), List.last(ids)]

    cond do
      count == 0 -> nil
      empty == 0 -> if full? or is_list(entry), do: {tokens, []}
      # Cut to fit: a text longer than its row leaves no room for padding.
      empty < 0 -> if full?, do: Enum.split(tokens, width)
      padded?(ids, count, pad) -> {tokens ++ List.duplicate(nil, empty), []}
      padded?(Enum.reverse(ids), count, pad) -> {List.duplicate(nil, empty) ++ tokens, []}
      true -> nil
    end
  end

  # The words, and nothing but padding after them.
  defp padded?(ids, count, pad),
    do: Enum.at(ids, count - 1) != pad and ids |> Enum.drop(count) |> Enum.all?(&(&1 == pad))

  @doc """
  The id of the padding: the one repeated where the words of the texts end. 0 when none of
  them leaves two places or more.
  """
  def padding(entries, rows) do
    votes =
      for {entry, ids} <- Enum.zip(entries, rows),
          empty = length(ids) - length(tokens(entry)),
          empty >= 2,
          ids <- [ids, Enum.reverse(ids)],
          [pad] <- [ids |> Enum.take(empty) |> Enum.uniq()],
          do: pad

    case votes do
      [] -> 0
      votes -> votes |> Enum.frequencies() |> Enum.max_by(&elem(&1, 1)) |> elem(0)
    end
  end

  defp tokens(entry) when is_list(entry), do: entry
  defp tokens(entry), do: String.split(entry)
end
